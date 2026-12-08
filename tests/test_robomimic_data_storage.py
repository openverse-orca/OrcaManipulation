"""RobomimicDataStorage 单元测试。

覆盖：robomimic 文件契约、保存异步返回 + close 等待、限频复用上一帧、早于首帧对齐首帧、
primer 帧偏移、重复 simulate_index、失败集不落盘、续采与 schema 校验、job 失败保留目录、
非法 obs key、压缩往返、__writing 残留清理、文件锁。

FakeRecorderManager 用 PyAV ``libx264rgb``（crf=0，RGB 无损）把已渲染的帧编码成 MP4，
``save_streaming`` 在线程里异步完成（与真实 recorder 一致）。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import av
import h5py
import numpy as np
import pytest
from orca_gym.recorder.camera_recorder import RemuxResult

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dataStorage.robomimic_data_storage import RobomimicDataStorage  # noqa: E402
from dataStorage.robot_profile import RobotProfile  # noqa: E402

CAMERAS_CONF = {
    "camera_head": {"width": 8, "height": 6, "capture_rgb": True, "capture_depth": False},
    "camera_wrist_l": {"width": 8, "height": 6, "capture_rgb": True, "capture_depth": False},
    "camera_wrist_r": {"width": 8, "height": 6, "capture_rgb": False, "capture_depth": True},
}
RGB_CAMERAS = ("camera_head", "camera_wrist_l")
IMAGE_SHAPE = (6, 8, 3)
TASK = "pick and place"
# 每个相机一个像素值，便于校验 image key 与相机的对应关系
PIXEL_BY_CAMERA = {"camera_head": 10, "camera_wrist_l": 20, "camera_wrist_r": 30}

POS_KEY = "/action/end/target_position"
QUAT_KEY = "/action/end/target_orientation"


class _FakeProfile(RobotProfile):
    def obs_callback(self, env) -> dict:
        return {}

    def build_state(self, obs: dict) -> np.ndarray:
        return np.zeros(1, dtype=np.float32)

    @property
    def state_dim(self) -> int:
        return 1

    @property
    def state_names(self) -> list[str]:
        return ["a"]

    def build_action(self, obs: dict, command_targets: dict | None) -> np.ndarray:
        return np.zeros(1, dtype=np.float32)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def action_names(self) -> list[str]:
        return ["a"]


def _encode_mp4(path: str, frames: list[np.ndarray]) -> None:
    """RGB 无损编码（libx264rgb crf=0，默认含 B 帧，检验解码按显示顺序输出）。"""
    with av.open(path, "w") as out:
        stream = out.add_stream("libx264rgb", rate=30)
        stream.pix_fmt = "rgb24"
        stream.width = frames[0].shape[1]
        stream.height = frames[0].shape[0]
        stream.options = {"crf": "0"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


class _FakeRecorderManager:
    """模拟 ``save_streaming``：线程里把 ``[start, end]`` 内已渲染的帧编码成 MP4。"""

    def __init__(self, primer: dict[str, int] | None = None, fail_cameras: tuple[str, ...] = ()) -> None:
        self.frames: dict[str, dict[int, np.ndarray]] = {cam: {} for cam in CAMERAS_CONF}
        self.calls: list[dict] = []
        self.gate = threading.Event()  # 未 set 时 remux 不完成
        self.gate.set()
        self.primer = primer or {}
        self.fail_cameras = fail_cameras

    def render(self, simulate_index: int, frame_fn) -> None:
        for cam in self.frames:
            self.frames[cam][simulate_index] = frame_fn(cam, simulate_index)

    def get_latest_frame_simulate_index(self, camera_name: str, stream_kind: str = "color"):
        """与真实 VideoRecorderManager 同语义：最新已到达帧号，无帧返回 None。"""
        if not self.frames.get(camera_name):
            return None
        return max(self.frames[camera_name])

    def save_streaming(
        self, camera_name, file_path, start_simulate_index, end_simulate_index,
        stream_kind="color", truncate_to_keyframe=False,
    ) -> Future:
        self.calls.append({
            "camera": camera_name, "start": start_simulate_index, "end": end_simulate_index,
            "stream_kind": stream_kind, "truncate": truncate_to_keyframe,
        })
        future: Future = Future()

        def run() -> None:
            self.gate.wait()
            frames = self.frames.get(camera_name, {})
            indices = sorted(k for k in frames if start_simulate_index <= k <= end_simulate_index)
            if not indices or camera_name in self.fail_cameras:
                future.set_exception(ValueError("No frames in buffer for range"))
                return
            # 首帧非关键帧时 recorder 会在文件开头补一个 IDR primer（不计入 frame_indices）
            sequence = [frames[k] for k in indices]
            primer_idx = self.primer.get(camera_name)
            if primer_idx is not None and primer_idx in frames and primer_idx < indices[0]:
                sequence.insert(0, frames[primer_idx])
            _encode_mp4(file_path, sequence)
            future.set_result(RemuxResult(
                file_path=file_path, frame_count=len(sequence), frame_indices=indices,
            ))

        threading.Thread(target=run, daemon=True).start()
        return future


class _FakeEnv:
    def __init__(self, manager: _FakeRecorderManager) -> None:
        self._manager = manager

    def get_recorder_manager(self) -> _FakeRecorderManager:
        return self._manager


def _indexed_frame(camera: str, sim_idx: int) -> np.ndarray:
    """常量底色（按相机）+ 像素 [0,0,0] 记录帧号。"""
    frame = np.full(IMAGE_SHAPE, PIXEL_BY_CAMERA[camera], dtype=np.uint8)
    frame[0, 0, 0] = sim_idx
    return frame


def _obs(value: float) -> dict:
    return {
        "/action/joint/position": np.full(7, value, dtype=np.float32),
        "/action/effector/motor": np.array([value * 2], dtype=np.float32),
    }


def _commands(value: float) -> dict:
    return {
        POS_KEY: np.full((2, 3), value, dtype=np.float32),
        QUAT_KEY: np.full((2, 4), value + 100.0, dtype=np.float32),
    }


def _expected_action(value: float) -> np.ndarray:
    return np.concatenate([np.full(6, value), np.full(8, value + 100.0)]).astype(np.float32)


def _make_storage(
    tmp_path: Path,
    manager: _FakeRecorderManager | None = None,
    hdf5_path: str = "demo.hdf5",
    cameras_conf: dict = CAMERAS_CONF,
    **storage_kwargs,
):
    manager = manager or _FakeRecorderManager()
    env = _FakeEnv(manager)
    storage = RobomimicDataStorage(
        dataset_path=str(tmp_path / "out"),
        robot_profile=_FakeProfile(),
        hdf5_path=hdf5_path,
        **storage_kwargs,
    )
    storage.configure_robomimic(env=env, cameras_conf=cameras_conf)
    return storage, env, manager


def _record(storage, env, manager, steps, rendered=None, frame_fn=_indexed_frame, obs_fn=_obs) -> None:
    """模拟 manager：每步 collection_data(k) 之后 render(k)（未渲染的步跳过）。"""
    for k in steps:
        storage.collection_data(
            obs_fn(float(k)), env, simulate_index=k, command_targets=_commands(float(k))
        )
        if rendered is None or k in rendered:
            manager.render(k, frame_fn)


def _record_all(storage, env, manager, num_steps: int, start_sim_idx: int = 0, **kwargs) -> None:
    _record(storage, env, manager, list(range(start_sim_idx, start_sim_idx + num_steps)), **kwargs)


def _out_dir(storage) -> Path:
    return Path(storage.hdf5_absolute_path).parent


def _pending_dirs(storage) -> list[str]:
    return [p for p in os.listdir(_out_dir(storage)) if p.startswith(".robomimic_pending_")]


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame_ids(f: h5py.File, demo: str, camera: str = "camera_head") -> list[int]:
    images = f[f"data/{demo}/obs/{camera}_image"]
    return [int(images[k, 0, 0, 0]) for k in range(images.shape[0])]


# ---------------------------------------------------------------------------
# 文件契约
# ---------------------------------------------------------------------------


def test_structure_matches_robomimic_contract(tmp_path: Path) -> None:
    storage, env, manager = _make_storage(tmp_path)
    _record_all(storage, env, manager, 4, start_sim_idx=10)

    # 采集期间没有任何文件 IO：目录里只有文件锁，也没有提交过视频保存
    # 行契约：4 步只有 3 行（末行没有下一步命令）
    assert storage.get_collected_frame_count() == 3
    assert os.listdir(_out_dir(storage)) == ["demo.hdf5.lock"]
    assert manager.calls == []

    assert storage.save_data(env=env, task_description=TASK, task_info={"a": 1}) == "demo_0"
    # 保存立即返回：内存已清空，主文件由后台写
    assert storage.get_collected_frame_count() == 0
    assert storage.num_demos == 1
    storage.close()
    path = Path(storage.hdf5_absolute_path)

    # 每个 RGB 相机一次区间 remux：[首个步号, 末个步号]，保留非关键帧
    assert manager.calls == [
        {"camera": cam, "start": 10, "end": 12, "stream_kind": "color", "truncate": False}
        for cam in RGB_CAMERAS
    ]
    assert not os.path.exists(str(path) + ".lock")  # close 释放文件锁
    assert _pending_dirs(storage) == []

    with h5py.File(path, "r") as f:
        assert list(f["data"].keys()) == ["demo_0"]
        demo = f["data/demo_0"]
        assert demo.attrs["num_samples"] == 3
        assert demo.attrs["task_description"] == json.dumps(TASK, ensure_ascii=False)
        assert json.loads(demo.attrs["task_info"]) == {"a": 1}

        # actions：target_position + target_orientation 沿末维展平拼接。
        # actions[i] = command[i+1]（next-step 移位），obs 行仍是第 i 步的观测
        assert demo["actions"].shape == (3, 14)
        assert demo["actions"].dtype == np.float32
        for i in range(3):
            assert np.array_equal(demo["actions"][i], _expected_action(11.0 + i))

        # obs：key 原样写入，/ 换 _
        obs = demo["obs"]
        assert set(obs.keys()) == {
            "action_joint_position",
            "action_effector_motor",
            "action_end_target_position",
            "action_end_target_orientation",
            "camera_head_image",
            "camera_wrist_l_image",
        }
        assert obs["action_joint_position"].shape == (3, 7)
        assert obs["action_end_target_position"].shape == (3, 2, 3)
        assert obs["action_end_target_orientation"].shape == (3, 2, 4)
        assert obs["action_end_target_position"][2][0][1] == pytest.approx(12.0)

        # 图像：仅 capture_rgb=True 的相机，(T, H, W, 3) uint8，每步取自己步号的帧
        assert obs["camera_head_image"].shape == (3, *IMAGE_SHAPE)
        assert obs["camera_head_image"].dtype == np.uint8
        assert _frame_ids(f, "demo_0", "camera_head") == [10, 11, 12]
        assert _frame_ids(f, "demo_0", "camera_wrist_l") == [10, 11, 12]
        for key, cam in (("camera_head_image", "camera_head"), ("camera_wrist_l_image", "camera_wrist_l")):
            assert (obs[key][0, 1:, :, :] == PIXEL_BY_CAMERA[cam]).all()
        assert obs["camera_head_image"].compression == "gzip"
        assert obs["camera_head_image"].chunks == (1, *IMAGE_SHAPE)

        # env_args：JSON 字符串，含 env_name / type / env_kwargs
        env_args = json.loads(f["data"].attrs["env_args"])
        assert env_args == {"env_name": "DataCollection", "type": 4, "env_kwargs": {}}


def test_env_args_override(tmp_path: Path) -> None:
    custom = {"env_name": "Other", "type": 4, "env_kwargs": {"x": 1}}
    storage, env, manager = _make_storage(tmp_path, env_args=custom)
    _record_all(storage, env, manager, 2)  # 2 步成 1 行，单步会因 0 行被丢弃
    storage.save_data()
    storage.close()
    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert json.loads(f["data"].attrs["env_args"]) == custom


def test_robomimic_file_utils_smoke(tmp_path: Path) -> None:
    """用 robomimic 自带的加载工具读取产出文件（robomimic 不可导入时 skip）。"""
    pytest.importorskip("robomimic")
    from robomimic.utils import obs_utils as ObsUtils
    from robomimic.utils.file_utils import (
        get_env_metadata_from_dataset,
        get_shape_metadata_from_dataset,
    )

    storage, env, manager = _make_storage(tmp_path)
    _record_all(storage, env, manager, 3)
    storage.save_data()
    storage.close()
    path = storage.hdf5_absolute_path

    env_meta = get_env_metadata_from_dataset(path)
    assert env_meta["env_name"] == "DataCollection"
    assert env_meta["type"] == 4
    assert env_meta["env_kwargs"] == {}

    ObsUtils.initialize_obs_utils_with_obs_specs(
        {"obs": {"rgb": ["camera_head_image", "camera_wrist_l_image"], "low_dim": ["action_joint_position"]}}
    )
    obs_keys = ["action_joint_position", "camera_head_image", "camera_wrist_l_image"]
    shape_meta = get_shape_metadata_from_dataset(path, all_obs_keys=obs_keys)
    assert shape_meta["ac_dim"] == 14
    assert shape_meta["all_obs_keys"] == obs_keys
    assert shape_meta["use_images"]
    # robomimic 对 rgb 模态按 channel-first 报告形状
    assert tuple(shape_meta["all_shapes"]["camera_head_image"]) == (3, 6, 8)

    from robomimic.utils.dataset import SequenceDataset

    dataset = SequenceDataset(hdf5_path=path, obs_keys=obs_keys, dataset_keys=["actions"], frame_stack=1, seq_length=1)
    assert dataset.n_demos == 1
    assert dataset.get_dataset_for_ep("demo_0", "actions").shape == (2, 14)
    assert dataset.get_dataset_for_ep("demo_0", "obs/camera_head_image").shape == (2, *IMAGE_SHAPE)


# ---------------------------------------------------------------------------
# 异步保存
# ---------------------------------------------------------------------------


def test_save_returns_immediately_and_close_waits(tmp_path: Path) -> None:
    storage, env, manager = _make_storage(tmp_path)
    manager.gate.clear()  # 视频 remux 挂起，模拟慢 IO
    _record_all(storage, env, manager, 3)

    started = time.monotonic()
    assert storage.save_data(env=env) == "demo_0"
    assert time.monotonic() - started < 1.0

    # 后台尚未写入：主文件不存在，但内存已清空、可以继续采集下一集
    time.sleep(0.05)
    assert not os.path.exists(storage.hdf5_absolute_path)
    assert storage.saved_demos == []
    _record_all(storage, env, manager, 2, start_sim_idx=10)
    assert storage.save_data(env=env) == "demo_1"
    assert storage.num_demos == 2

    manager.gate.set()
    storage.close()
    assert storage.saved_demos == ["demo_0", "demo_1"]
    assert storage.num_demos == 2
    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert sorted(f["data"].keys()) == ["demo_0", "demo_1"]
        assert f["data/demo_0"].attrs["num_samples"] == 2
        assert f["data/demo_1"].attrs["num_samples"] == 1
        assert _frame_ids(f, "demo_1") == [10]
    assert _pending_dirs(storage) == []


def test_no_wait_when_nothing_queued(tmp_path: Path) -> None:
    storage, _env, _manager = _make_storage(tmp_path)
    storage.close()
    storage.close()  # 幂等
    assert not os.path.exists(str(storage.hdf5_absolute_path) + ".lock")


# ---------------------------------------------------------------------------
# 帧对齐
# ---------------------------------------------------------------------------


def test_render_throttle_reuses_previous_frame(tmp_path: Path) -> None:
    """模拟 env.render 按 fps 限频：每 3 步只渲染 1 步，未渲染的步复用上一帧。"""
    storage, env, manager = _make_storage(tmp_path)
    _record(storage, env, manager, list(range(7)), rendered={0, 3, 6})
    assert storage.get_collected_frame_count() == 6
    assert storage.save_data() == "demo_0"
    storage.close()

    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert _frame_ids(f, "demo_0") == [0, 0, 0, 3, 3, 3]
        assert f["data/demo_0"].attrs["num_samples"] == 6


def test_steps_before_first_frame_align_to_first_frame(tmp_path: Path) -> None:
    """本集开头几步没有帧：对齐到视频首帧，行不丢。"""
    storage, env, manager = _make_storage(tmp_path)
    _record(storage, env, manager, list(range(4)), rendered={2, 3})
    storage.save_data()
    storage.close()
    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert _frame_ids(f, "demo_0") == [2, 2, 2]


def test_primer_frame_is_offset_not_data(tmp_path: Path) -> None:
    """MP4 开头的 primer 帧不计入 frame_indices：行应对齐到 primer 之后的帧。"""
    manager = _FakeRecorderManager(primer={"camera_head": 0, "camera_wrist_l": 0})
    storage, env, _manager = _make_storage(tmp_path, manager)
    # 采集区间 [1, 4]，k=0 的帧作为 primer 写在 MP4 最前面（frame_count=5，frame_indices=[1..4]）
    manager.render(0, _indexed_frame)  # k=0 的帧来自区间之前，只会成为 primer
    _record(storage, env, manager, [1, 2, 3, 4])
    assert storage.save_data() == "demo_0"
    storage.close()
    # 若不按 primer_count 偏移，会错位成 [0, 1, 2]
    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert _frame_ids(f, "demo_0") == [1, 2, 3]


def test_duplicate_simulate_index_keeps_both_rows(tmp_path: Path) -> None:
    """物理步被跳过时 manager 以相同 k 重复调用：两行都保留，共用同一帧。"""
    storage, env, manager = _make_storage(tmp_path)
    _record(storage, env, manager, [3, 3, 4])
    assert storage.get_collected_frame_count() == 2
    storage.save_data()
    storage.close()
    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert _frame_ids(f, "demo_0") == [3, 3]
        assert f["data/demo_0/obs/action_joint_position"].shape[0] == 2


# ---------------------------------------------------------------------------
# 失败集 / 清理
# ---------------------------------------------------------------------------


def test_clear_data_keeps_main_file_and_does_no_io(tmp_path: Path) -> None:
    storage, env, manager = _make_storage(tmp_path)
    _record_all(storage, env, manager, 2)
    storage.save_data()
    storage.close()
    path = Path(storage.hdf5_absolute_path)
    digest = _file_digest(path)

    storage, env, manager = _make_storage(tmp_path)
    assert storage.num_demos == 1  # 续采：从主文件读出已有 demo 数
    _record_all(storage, env, manager, 3, start_sim_idx=10)
    storage.clear_data()
    assert storage.get_collected_frame_count() == 0
    storage.close()

    assert manager.calls == []  # 失败集不提交视频保存
    assert _file_digest(path) == digest
    assert _pending_dirs(storage) == []
    assert not os.path.exists(str(path) + ".lock")


def test_unrendered_last_step_uses_latest_frame_as_range_end(tmp_path: Path) -> None:
    """末步被渲染限频跳过：区间终点取最新帧号，任务能立即派发，末尾几行复用最后一帧。"""
    storage, env, manager = _make_storage(tmp_path)
    _record(storage, env, manager, list(range(7)), rendered={0, 3})
    assert storage.save_data() == "demo_0"
    assert all(call["end"] == 3 for call in manager.calls)  # 不是末步步号 6
    assert all(call["start"] == 0 for call in manager.calls)
    storage.close()  # 不依赖后续帧即可写完
    assert storage.saved_demos == ["demo_0"]
    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert _frame_ids(f, "demo_0") == [0, 0, 0, 3, 3, 3]


def test_remux_timeout_fails_job_without_hanging(tmp_path: Path) -> None:
    """视频 remux 迟迟不完成：按 job 失败处理并保留目录，close() 不会无限等。"""
    storage, env, manager = _make_storage(tmp_path)
    manager.gate.clear()  # remux 永远挂起
    storage._rb_remux_timeout = 0.2
    _record_all(storage, env, manager, 2)
    assert storage.save_data() == "demo_0"

    started = time.monotonic()
    storage.close()
    assert time.monotonic() - started < 5.0
    assert storage.saved_demos == []
    assert "demo_0" in storage.failed_demos[0][0]
    assert storage.num_demos == 0  # 序号回退
    assert len(_pending_dirs(storage)) == 1  # job 目录保留
    assert not os.path.exists(storage.hdf5_absolute_path)


def test_zero_rows_returns_none(tmp_path: Path) -> None:
    storage, env, manager = _make_storage(tmp_path)
    assert storage.save_data(env=env) is None
    storage.close()
    assert manager.calls == []
    assert not os.path.exists(storage.hdf5_absolute_path)


def test_video_without_frames_keeps_job_dir(tmp_path: Path) -> None:
    """某相机区间内无帧：该集失败，job 目录保留，主文件不创建。"""
    manager = _FakeRecorderManager(fail_cameras=("camera_wrist_l",))
    storage, env, _manager = _make_storage(tmp_path, manager)
    _record_all(storage, env, manager, 3)
    assert storage.save_data() == "demo_0"  # 提交阶段不知道会失败
    storage.close()

    assert storage.failed_demos and storage.failed_demos[0][0] == "demo_0"
    assert storage.saved_demos == []
    assert not os.path.exists(storage.hdf5_absolute_path)
    pending = _pending_dirs(storage)
    assert len(pending) == 1
    job_dir = _out_dir(storage) / pending[0] / "demo_0"
    assert sorted(os.listdir(job_dir)) == ["camera_head.mp4", "payload.npz"]
    assert storage.num_demos == 0  # 序号已回退，下一集仍用 demo_0


def test_save_streaming_immediate_error_returns_none(tmp_path: Path) -> None:
    """提交 remux 时同步抛错：丢弃本集、不留目录、不占 demo 序号。"""
    class _BrokenManager(_FakeRecorderManager):
        def save_streaming(self, *args, **kwargs):
            raise RuntimeError("录制器不存在")

    storage, env, manager = _make_storage(tmp_path, _BrokenManager())
    _record_all(storage, env, manager, 2)
    assert storage.save_data() is None
    assert storage.num_demos == 0
    storage.close()
    assert _pending_dirs(storage) == []
    assert not os.path.exists(storage.hdf5_absolute_path)


# ---------------------------------------------------------------------------
# 续采 / schema
# ---------------------------------------------------------------------------


def test_append_creates_demo_2(tmp_path: Path) -> None:
    storage, env, manager = _make_storage(tmp_path)
    for ep in range(3):
        _record_all(storage, env, manager, 2, start_sim_idx=10 * ep)
        assert storage.save_data(task_description=f"task {ep}") == f"demo_{ep}"
        assert storage.num_demos == ep + 1
    storage.close()

    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert sorted(f["data"].keys()) == ["demo_0", "demo_1", "demo_2"]
        assert f["data/demo_2/obs/action_joint_position"][0][0] == pytest.approx(20.0)
        assert json.loads(f["data/demo_2"].attrs["task_description"]) == "task 2"
        assert _frame_ids(f, "demo_2") == [20]


def test_schema_mismatch_fails_job_and_keeps_main_file(tmp_path: Path) -> None:
    storage, env, manager = _make_storage(tmp_path)
    _record_all(storage, env, manager, 2)
    storage.save_data()
    storage.close()
    path = Path(storage.hdf5_absolute_path)
    digest = _file_digest(path)

    def run_case(frame_fn=_indexed_frame, obs_fn=_obs, **storage_kwargs) -> None:
        storage, env, manager = _make_storage(tmp_path, **storage_kwargs)
        _record_all(storage, env, manager, 2, start_sim_idx=10, frame_fn=frame_fn, obs_fn=obs_fn)
        name = storage.save_data()
        storage.close()
        assert name == "demo_1"
        assert storage.saved_demos == []
        assert [failed for failed, _ in storage.failed_demos] == ["demo_1"]
        assert _file_digest(path) == digest  # 主文件完好
        assert storage.num_demos == 1  # 序号回退
        return storage

    # 相机分辨率不同（图像形状不一致）：job 目录保留（payload + MP4 + meta）供挽救
    def big_frame(camera: str, sim_idx: int) -> np.ndarray:
        frame = np.full((5, 8, 3), PIXEL_BY_CAMERA[camera], dtype=np.uint8)
        frame[0, 0, 0] = sim_idx
        return frame

    storage = run_case(frame_fn=big_frame)
    assert "obs/camera_head_image" in storage.failed_demos[0][1]
    job_dir = _out_dir(storage) / _pending_dirs(storage)[0] / "demo_1"
    assert sorted(os.listdir(job_dir)) == ["camera_head.mp4", "camera_wrist_l.mp4", "meta.json", "payload.npz"]

    # actions 维度不一致（action_keys 不同）同样拒绝
    storage = run_case(action_keys=(POS_KEY,))
    assert "actions 维度" in storage.failed_demos[0][1]

    # 缺少某个 obs key 同样拒绝
    def obs_with_tool(value: float) -> dict:
        return {**_obs(value), "/state/tool": np.zeros(2, dtype=np.float32)}

    storage = run_case(obs_fn=obs_with_tool)
    assert "obs key 集合" in storage.failed_demos[0][1]


def test_mid_episode_shape_change_aborts(tmp_path: Path) -> None:
    """同一集内字段形状变化：本集中止，不提交保存。"""
    storage, env, manager = _make_storage(tmp_path)
    _record_all(storage, env, manager, 2)
    storage.collection_data(
        {"/action/joint/position": np.zeros(7, dtype=np.float32)},
        env, simulate_index=2, command_targets=_commands(2.0),
    )
    assert storage.get_collected_frame_count() == 0
    assert storage.save_data(env=env) is None
    storage.close()
    assert manager.calls == []
    assert not os.path.exists(storage.hdf5_absolute_path)


def test_stale_writing_group_is_cleaned(tmp_path: Path) -> None:
    """上次异常退出留下的 ``demo_N__writing`` 在 configure 时清理，序号接续。"""
    storage, env, manager = _make_storage(tmp_path)
    _record_all(storage, env, manager, 2)
    storage.save_data()
    storage.close()
    with h5py.File(storage.hdf5_absolute_path, "a") as f:
        f["data"].create_group("demo_1__writing")  # 模拟写到一半时进程退出

    storage, env, manager = _make_storage(tmp_path)
    assert storage.num_demos == 1
    _record_all(storage, env, manager, 2, start_sim_idx=10)
    assert storage.save_data() == "demo_1"
    storage.close()
    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        assert sorted(f["data"].keys()) == ["demo_0", "demo_1"]


def test_lock_rejects_other_live_process(tmp_path: Path) -> None:
    lock_path = tmp_path / "out" / "demo.hdf5.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(str(os.getppid()))  # 父进程一定存活
    with pytest.raises(RuntimeError, match="只允许一个进程写"):
        _make_storage(tmp_path)
    # 残留锁（进程已不存在）自动接管
    lock_path.write_text("999999999")
    storage, _env, _manager = _make_storage(tmp_path)
    storage.close()
    assert not lock_path.exists()


# ---------------------------------------------------------------------------
# 行构造校验 / 往返
# ---------------------------------------------------------------------------


def test_missing_action_key_raises(tmp_path: Path) -> None:
    storage, env, _manager = _make_storage(tmp_path)
    with pytest.raises(ValueError, match="缺少 action key"):
        storage.collection_data(
            _obs(0.0), env, simulate_index=0, command_targets={POS_KEY: np.zeros((2, 3))}
        )
    storage.close()

    # 自定义 action_keys 可以只取位置
    storage, env, _manager = _make_storage(tmp_path, action_keys=(POS_KEY,))
    storage.collection_data(_obs(0.0), env, simulate_index=0, command_targets={POS_KEY: np.ones((2, 3))})
    # 首行 obs 只缓存不成行，等下一步命令
    assert storage.get_collected_frame_count() == 0
    storage.close()


def test_duplicate_flattened_key_raises(tmp_path: Path) -> None:
    storage, env, _manager = _make_storage(tmp_path)
    obs = {"a/b": np.zeros(1), "a_b": np.zeros(1)}
    with pytest.raises(ValueError, match="重名"):
        storage.collection_data(obs, env, simulate_index=0, command_targets=_commands(0.0))
    storage.close()


def test_reserved_key_conflict_raises(tmp_path: Path) -> None:
    storage, env, _manager = _make_storage(tmp_path)
    with pytest.raises(ValueError, match="冲突"):
        storage.collection_data(
            {"camera_head_image": np.zeros(1), **_obs(0.0)},
            env, simulate_index=0, command_targets=_commands(0.0),
        )
    storage.close()


def test_no_rgb_camera_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="capture_rgb"):
        _make_storage(tmp_path, cameras_conf={"camera_head": {"capture_rgb": False}})
    with pytest.raises(ValueError, match="image_compression"):
        RobomimicDataStorage(str(tmp_path / "x"), _FakeProfile(), image_compression="zstd")


@pytest.mark.parametrize("compression", ["gzip", "lzf", None])
def test_compression_round_trip(tmp_path: Path, compression) -> None:
    rng = np.random.default_rng(0)
    frames = {k: rng.integers(0, 256, size=IMAGE_SHAPE, dtype=np.uint8) for k in range(6)}

    def frame_fn(camera: str, sim_idx: int) -> np.ndarray:
        return frames[sim_idx]

    storage, env, manager = _make_storage(tmp_path, image_compression=compression)
    _record_all(storage, env, manager, 6, frame_fn=frame_fn)
    storage.save_data()
    storage.close()

    with h5py.File(storage.hdf5_absolute_path, "r") as f:
        for camera in RGB_CAMERAS:
            images = f[f"data/demo_0/obs/{camera}_image"]
            assert images.shape == (5, *IMAGE_SHAPE)
            assert images.compression == compression
            assert images.chunks == (1, *IMAGE_SHAPE)
            for k, frame in frames.items():
                if k < 5:  # 末步没有下一步命令，不成行
                    assert np.array_equal(images[k], frame)
