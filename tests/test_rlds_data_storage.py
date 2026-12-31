"""RldsDatasetWriter / RldsDataStorage 单元测试。

覆盖：多相机同步取帧 → 控制器命令 action 的 next-step 移位 → 后台 TFDS 构建 → tfds 读取回放校验，
以及重复创建、体积超限、非法参数、坏帧丢弃等边界场景。

不依赖真实 env：用同步执行回调的 FakeRecorderManager 模拟
``VideoRecorderManager.submit_task``。需要 orca 环境已安装 tensorflow-datasets。
"""
from __future__ import annotations

import sys
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import dataStorage.rlds_data_storage as rlds_module  # noqa: E402
from dataStorage.rlds_data_storage import RldsDataStorage, RldsDatasetWriter  # noqa: E402
from dataStorage.robot_profile import RobotProfile  # noqa: E402

CAMERAS_CONF = {
    "camera_head": {
        "width": 8,
        "height": 6,
        "capture_rgb": True,
        "capture_depth": True,
        "capture_normal": False,
        "capture_object_color": False,
    }
}
IMAGE_SHAPE = (6, 8, 3)
TASK = "pick and place"
# 不同流类型填不同像素值，便于校验 image key 与流的对应关系
PIXEL_BY_STREAM = {"color": 10, "depth": 20, "normal": 30, "object_color": 40}


class _FakeProfile(RobotProfile):
    """state 直接取 obs["state"]，便于构造可预测的序列。"""

    def obs_callback(self, env) -> dict:
        return {}

    def build_state(self, obs: dict) -> np.ndarray:
        return np.asarray(obs["state"], dtype=np.float32)

    @property
    def state_dim(self) -> int:
        return 4

    @property
    def state_names(self) -> list[str]:
        return ["a", "b", "c", "d"]

    def build_action(self, obs: dict, command_targets: dict | None) -> np.ndarray:
        """action 取命令快照，便于构造可预测的序列。"""
        return np.asarray(command_targets["/action/end/target_position"], dtype=np.float32).flatten()

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def action_names(self) -> list[str]:
        return ["x", "y", "z"]


class _FakeRecorderManager:
    """模拟 ``VideoRecorderManager.submit_task``：同步执行任务回调并返回 future。"""

    def __init__(self, image_shape: tuple[int, ...]) -> None:
        self._image_shape = image_shape
        self.submitted: list[tuple[str, int, str]] = []

    def submit_task(self, camera_name: str, task, stream_kind: str) -> Future:
        self.submitted.append((camera_name, task.simulate_index, stream_kind))
        frame = np.full(self._image_shape, PIXEL_BY_STREAM[stream_kind], dtype=np.uint8)
        future: Future = Future()
        try:
            task.on_frame(None, frame)
        except Exception as e:
            future.set_exception(e)
            return future
        future.set_result(frame)
        return future


class _FakeEnv:
    def __init__(self, manager: _FakeRecorderManager) -> None:
        self._manager = manager

    def get_recorder_manager(self) -> _FakeRecorderManager:
        return self._manager


def _state(value: float) -> np.ndarray:
    return np.full(4, value, dtype=np.float32)


def _command(value: float) -> dict[str, np.ndarray]:
    """第 ``value`` 步的控制器命令快照（末端目标位置 (1, 3)）。"""
    return {"/action/end/target_position": np.full((1, 3), value, dtype=np.float32)}


def _record_steps(storage: RldsDataStorage, env, start_sim_idx: int, num_steps: int, base: float) -> int:
    """提交 ``num_steps`` 步（state = base + i，command = 10 * (base + i)），返回下一个 simulate_index。"""
    sim_idx = start_sim_idx
    for i in range(num_steps):
        storage.collection_data(
            {"state": _state(base + i)}, env, simulate_index=sim_idx,
            command_targets=_command(10 * (base + i)),
        )
        sim_idx += 1
    return sim_idx


def _make_storage(tmp_path: Path, data_dir: Path, image_shape: tuple[int, ...] = IMAGE_SHAPE, **writer_kwargs):
    manager = _FakeRecorderManager(image_shape)
    env = _FakeEnv(manager)
    storage = RldsDataStorage(dataset_path=str(tmp_path / "scratch"), robot_profile=_FakeProfile())
    writer = RldsDatasetWriter.create(
        data_dir=str(data_dir),
        dataset_name="orca_rlds_test",
        cameras_conf=CAMERAS_CONF,
        state_dim=storage.state_dim,
        state_names=storage.state_names,
        action_dim=storage.action_dim,
        action_names=storage.action_names,
        **writer_kwargs,
    )
    storage.configure_rlds(env=env, cameras_conf=CAMERAS_CONF, writer=writer, task=TASK)
    return storage, env, writer, manager


def _load_episodes(data_dir: str) -> dict[int, dict]:
    """用 tfds 读回全部 episode：{episode_id: {字段: (T, ...) 数组}}。

    TFDS 4.9.10 的 ``as_dataset`` 默认返回 v2 的 ``_VariantDataset``（属性访问），
    统一经 ``tfds.as_numpy`` 转成逐步 dict 后再按步堆叠。
    """
    import tensorflow_datasets as tfds

    builder = tfds.builder_from_directory(data_dir)
    episodes = {}
    for example in tfds.as_numpy(builder.as_dataset(split="train")):
        steps = list(example["steps"])
        episode = {key: np.stack([step[key] for step in steps]) for key in steps[0]}
        episode["observation"] = {
            key: np.stack([step["observation"][key] for step in steps])
            for key in steps[0]["observation"]
        }
        ep_id = int(example["episode_metadata"]["episode_id"])
        episodes[ep_id] = episode
    return episodes


def test_record_build_and_reload(tmp_path: Path) -> None:
    data_dir = tmp_path / "rlds_out"
    storage, env, writer, manager = _make_storage(tmp_path, data_dir)
    writer.start()

    # 三集：第 1 集成功、第 2 集失败被丢弃、第 3 集成功
    sim_idx = _record_steps(storage, env, 0, 5, base=0.0)
    assert storage.get_collected_frame_count() == 4  # 5 帧含 1 帧 next-step 移位
    storage.save_data(env=env)

    sim_idx = _record_steps(storage, env, sim_idx, 4, base=100.0)
    storage.clear_data()

    _record_steps(storage, env, sim_idx, 3, base=200.0)
    storage.save_data(env=env)
    writer.close()

    # 被丢弃的第 2 集不消耗 episode 编号
    assert writer.num_flushed_episodes == 2
    assert writer.num_skipped_episodes == 0
    assert writer.num_written_episodes == 2

    # 元数据文件齐全
    assert (Path(writer.data_dir) / "dataset_info.json").exists()
    assert (Path(writer.data_dir) / "features.json").exists()

    episodes = _load_episodes(writer.data_dir)
    assert sorted(episodes) == [0, 1]
    assert len(episodes[0]["action"]) == 4
    assert len(episodes[1]["action"]) == 2

    ep0 = episodes[0]
    # action[i] == command[i+1]（next-step 移位；action 是控制器命令，不是 state）
    assert ep0["action"].shape == (4, 3)
    assert np.allclose(ep0["observation"]["state"], np.stack([_state(v) for v in range(4)]))
    assert np.allclose(
        ep0["action"],
        np.stack([_command(10 * v)["/action/end/target_position"][0] for v in range(1, 5)]),
    )
    assert ep0["is_first"].tolist() == [True, False, False, False]
    assert ep0["is_last"].tolist() == [False, False, False, True]
    assert ep0["is_terminal"].tolist() == [False, False, False, True]
    assert all(s.decode() == TASK for s in ep0["language_instruction"])
    # image key 与流类型一一对应
    assert set(ep0["observation"].keys()) == {"state", "camera_head", "camera_head_depth"}
    assert ep0["observation"]["camera_head"].shape == (4, *IMAGE_SHAPE)
    assert (ep0["observation"]["camera_head"] == PIXEL_BY_STREAM["color"]).all()
    assert (ep0["observation"]["camera_head_depth"] == PIXEL_BY_STREAM["depth"]).all()

    assert np.allclose(episodes[1]["observation"]["state"], np.stack([_state(200.0), _state(201.0)]))

    # 每帧为每个开启的相机流各提交一个 task（rgb + depth），共 4 + 3 + 2 = 9 帧
    assert len(manager.submitted) == 9 * 2
    # 帧配对：第 k 帧画面是 state_k，一步 = (state_i, 帧_i, action=command_{i+1})，
    # 所以第 1 集（sim_idx 0..4）取的是上一步的帧 0..3
    first_episode_idx = sorted({idx for _name, idx, _kind in manager.submitted[: 4 * 2]})
    assert first_episode_idx == [0, 1, 2, 3]
    assert all(entry[2] in PIXEL_BY_STREAM for entry in manager.submitted)

    # 未注册的 builder 也能通过 tfds.load(name, data_dir=...) 以只读方式加载
    import tensorflow_datasets as tfds

    loaded = tfds.load("orca_rlds_test", data_dir=str(data_dir), split="train")
    assert sum(1 for _ in loaded) == 2

    # TFDS 不支持追加：同一 data_dir 再次创建同名数据集必须报错
    with pytest.raises(FileExistsError):
        RldsDatasetWriter.create(
            data_dir=str(data_dir),
            dataset_name="orca_rlds_test",
            cameras_conf=CAMERAS_CONF,
            state_dim=4,
            state_names=["a", "b", "c", "d"], action_dim=3, action_names=["x", "y", "z"],
        )


def test_oversized_episode_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rlds_module, "_MAX_EPISODE_BYTES", 10)
    storage, env, writer, _manager = _make_storage(tmp_path, tmp_path / "rlds_out")
    writer.start()

    _record_steps(storage, env, 0, 3, base=0.0)
    storage.save_data(env=env)
    assert writer.num_skipped_episodes == 1

    # 没有 episode 入队时 TFDS 不会生成数据集：close 只告警不抛错
    writer.close()
    assert writer.num_written_episodes == 0


def test_bad_frame_shape_is_dropped(tmp_path: Path) -> None:
    storage, env, writer, _manager = _make_storage(
        tmp_path, tmp_path / "rlds_out", image_shape=(5, 8, 3)
    )
    writer.start()

    _record_steps(storage, env, 0, 4, base=0.0)
    assert storage.get_collected_frame_count() == 0
    storage.save_data(env=env)  # 帧数不足 → 丢弃，不抛错
    writer.close()  # 无 episode，只告警


def test_disabled_leading_camera_is_skipped(tmp_path: Path) -> None:
    """配置里排在前面但所有流都关闭的相机不能当主相机（它没有启动录制器）。"""
    cameras_conf = {
        "camera_wrist_l": {"width": 4, "height": 3, "capture_rgb": False, "capture_depth": False},
        "camera_head": {"width": 8, "height": 6, "capture_rgb": True, "capture_depth": False},
    }
    manager = _FakeRecorderManager(IMAGE_SHAPE)
    env = _FakeEnv(manager)
    storage = RldsDataStorage(dataset_path=str(tmp_path / "scratch"), robot_profile=_FakeProfile())
    writer = RldsDatasetWriter.create(
        data_dir=str(tmp_path / "rlds_out"),
        dataset_name="orca_rlds_skip_test",
        cameras_conf=cameras_conf,
        state_dim=storage.state_dim,
        state_names=storage.state_names,
        action_dim=storage.action_dim,
        action_names=storage.action_names,
    )
    assert writer.image_shape == (6, 8, 3)
    assert writer.image_keys == ["camera_head"]
    storage.configure_rlds(env=env, cameras_conf=cameras_conf, writer=writer, task=TASK)
    writer.start()

    _record_steps(storage, env, 0, 3, base=0.0)
    assert {name for name, _idx, _kind in manager.submitted} == {"camera_head"}
    storage.save_data(env=env)
    writer.close()
    assert writer.num_written_episodes == 1

    # 没有 RGB 相机时无法选主相机，直接报错
    with pytest.raises(ValueError):
        RldsDatasetWriter.create(
            data_dir=str(tmp_path / "rlds_out2"),
            dataset_name="orca_rlds_depth_only",
            cameras_conf={"camera_head": {"capture_rgb": False, "capture_depth": True}},
            state_dim=4,
            state_names=["a", "b", "c", "d"], action_dim=3, action_names=["x", "y", "z"],
        )
    # 分辨率不一致的相机配置：schema 只有一个 shape，必须在创建时拦截
    with pytest.raises(ValueError, match="分辨率不一致"):
        RldsDatasetWriter.create(
            data_dir=str(tmp_path / "rlds_out3"),
            dataset_name="orca_rlds_mixed_res",
            cameras_conf={
                "camera_head": {"width": 8, "height": 6, "capture_rgb": True},
                "camera_wrist": {"width": 4, "height": 3, "capture_rgb": True},
            },
            state_dim=4,
            state_names=["a", "b", "c", "d"], action_dim=3, action_names=["x", "y", "z"],
        )


def test_close_ignores_keyboard_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """收尾期间的 KeyboardInterrupt 必须被忽略，不能让整场数据丢失。"""
    _storage, _env, writer, _manager = _make_storage(tmp_path, tmp_path / "rlds_out")
    writer.start()
    _record_steps(_storage, _env, 0, 3, base=0.0)
    _storage.save_data(env=_env)

    calls: list[int] = []
    real_finish = writer._finish_build  # noqa: SLF001 - 注入一次中断以模拟 Ctrl+C
    def finish_with_interrupt() -> None:
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        real_finish()
    monkeypatch.setattr(writer, "_finish_build", finish_with_interrupt)  # noqa: SLF001

    writer.close()
    assert len(calls) == 2
    assert writer.num_written_episodes == 1


def test_invalid_arguments_rejected(tmp_path: Path) -> None:
    common = dict(cameras_conf=CAMERAS_CONF, state_dim=4, state_names=["a", "b", "c", "d"], action_dim=3, action_names=["x", "y", "z"])
    with pytest.raises(ValueError):
        RldsDatasetWriter.create(data_dir=str(tmp_path), dataset_name="Bad-Name", **common)
    # 以数字开头的名字 TFDS 能构建，但之后 tfds.load 解析失败
    with pytest.raises(ValueError):
        RldsDatasetWriter.create(data_dir=str(tmp_path), dataset_name="1abc", **common)
    with pytest.raises(ValueError):
        RldsDatasetWriter.create(
            data_dir=str(tmp_path), dataset_name="ok_name", image_encoding="webp", **common
        )
    with pytest.raises(ValueError):
        RldsDatasetWriter.create(data_dir="", dataset_name="ok_name", **common)
    with pytest.raises(ValueError):
        RldsDatasetWriter.create(
            data_dir=str(tmp_path), dataset_name="ok_name", max_pending_episodes=0, **common
        )
    with pytest.raises(ValueError):
        RldsDatasetWriter.create(
            data_dir=str(tmp_path),
            dataset_name="ok_name",
            cameras_conf={"camera_head": {"capture_rgb": False}},
            state_dim=4,
            state_names=["a", "b", "c", "d"], action_dim=3, action_names=["x", "y", "z"],
        )


def test_flush_before_start_raises(tmp_path: Path) -> None:
    _storage, _env, writer, _manager = _make_storage(tmp_path, tmp_path / "rlds_out")
    writer.add_step(state=_state(0.0), action=_state(1.0), images={"camera_head": np.zeros(IMAGE_SHAPE, np.uint8)})
    with pytest.raises(RuntimeError):
        writer.flush_episode(task=TASK)
