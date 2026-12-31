"""LerobotDataStorage 单元测试。

覆盖：一行 = (state_i, 帧_i, action=command_{i+1}) 的配对与 next-step 移位、首步只缓存不提交、
取帧用上一步的 simulate_index、缺失命令快照时报错，以及 episode 结束时 save_data / clear_data
对已提交行和末行缓存的处理。

不依赖真实 env 和真实 LeRobot 数据集：用 ``_FakeRecorderManager`` 模拟
``VideoRecorderManager.submit_task``，用 ``_FakeWriter`` 记录 ``add_frame`` /
``flush_episode`` / ``discard_episode`` 调用。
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

from dataStorage.lerobot_data_storage import LerobotDataStorage  # noqa: E402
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
PIXEL_BY_STREAM = {"color": 10, "depth": 20}
# obs 中与命令快照同名的诱饵值：action 必须取自 command_targets，不能取自 obs
_DECOY = -1.0


class _FakeProfile(RobotProfile):
    """state 直接取 obs["state"]，action 直接取命令快照，便于构造可预测的序列。"""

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
        """action 只读命令快照的 ``/action/end/target_position``，不读 obs。"""
        return np.asarray(command_targets["/action/end/target_position"], dtype=np.float32).flatten()

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def action_names(self) -> list[str]:
        return ["x", "y", "z"]


def _execute(task, frame: np.ndarray, future: Future) -> None:
    """执行任务回调并把结果写入 future（对应 ``SingleFrameTask.execute``）。"""
    try:
        future.set_result(task.on_frame(None, frame))
    except Exception as e:
        future.set_exception(e)


class _DeferredFrameFuture(Future):
    """``result()`` 首次被等待时才执行任务回调的 future。

    模拟回调在 save_worker 线程上尚未落地、存储层必须等待在途帧的情形。
    """

    def __init__(self, task, frame: np.ndarray) -> None:
        super().__init__()
        self._task = task
        self._frame = frame

    def result(self, timeout=None):
        if not self.done():
            _execute(self._task, self._frame, self)
        return super().result(timeout)


class _FakeRecorderManager:
    """模拟 ``VideoRecorderManager.submit_task``：执行任务回调并返回 future。

    生成的帧整体填充该流类型的像素值，``[0, 0, 0]`` 像素记录帧所属的 simulate_index，
    便于校验每行取到的是哪一步的画面。
    """

    def __init__(self, image_shape: tuple[int, ...], defer: bool = False) -> None:
        self._image_shape = image_shape
        self._defer = defer
        self.submitted: list[tuple[str, int, str]] = []

    def submit_task(self, camera_name: str, task, stream_kind: str) -> Future:
        self.submitted.append((camera_name, task.simulate_index, stream_kind))
        frame = np.full(self._image_shape, PIXEL_BY_STREAM[stream_kind], dtype=np.uint8)
        frame[0, 0, 0] = task.simulate_index % 256
        if self._defer:
            return _DeferredFrameFuture(task, frame)
        future: Future = Future()
        _execute(task, frame, future)
        return future


class _FakeEnv:
    def __init__(self, manager: _FakeRecorderManager) -> None:
        self._manager = manager

    def get_recorder_manager(self) -> _FakeRecorderManager:
        return self._manager


class _FakeWriter:
    """替代 ``LeRobotDatasetWriter``：只记录调用，不创建真实 LeRobot 数据集。

    ``add_frame`` / ``episode_frame_count`` / ``flush_episode`` / ``discard_episode``
    与真实 writer 的接口一致；flush 和 discard 之后 episode 缓存清空。
    """

    def __init__(self) -> None:
        self.frames: list[dict] = []  # 当前 episode 缓存
        self.flushed: list[list[dict]] = []  # 每次 flush_episode 保存的行
        self.discarded: list[list[dict]] = []  # 每次 discard_episode 丢弃的行

    def add_frame(self, state: np.ndarray, action: np.ndarray, images: dict, task: str) -> None:
        self.frames.append({
            "state": np.array(state, dtype=np.float32),
            "action": np.array(action, dtype=np.float32),
            "images": {key: np.array(img) for key, img in images.items()},
            "task": task,
        })

    @property
    def episode_frame_count(self) -> int:
        return len(self.frames)

    def flush_episode(self) -> int:
        ep_idx = len(self.flushed)
        self.flushed.append(self.frames)
        self.frames = []
        return ep_idx

    def discard_episode(self) -> None:
        self.discarded.append(self.frames)
        self.frames = []


def _state(value: float) -> np.ndarray:
    return np.full(4, value, dtype=np.float32)


def _command(value: float) -> dict[str, np.ndarray]:
    """第 ``value`` 步的控制器命令快照（末端目标位置 (1, 3)）。"""
    return {"/action/end/target_position": np.full((1, 3), value, dtype=np.float32)}


def _obs(value: float) -> dict:
    """第 ``value`` 步的观测：state 全分量为 ``value``，另带一个同名诱饵 ``/action/end/target_position``。"""
    return {"state": _state(value), "/action/end/target_position": np.full((1, 3), _DECOY, dtype=np.float32)}


def _record_steps(storage: LerobotDataStorage, env: _FakeEnv, start_sim_idx: int, num_steps: int, base: float) -> int:
    """按 manager 的调用时机提交 ``num_steps`` 步，返回下一个 simulate_index。

    第 i 步：state = base + i，command = 10 * (base + i)，simulate_index = start_sim_idx + i。
    """
    sim_idx = start_sim_idx
    for i in range(num_steps):
        storage.collection_data(
            _obs(base + i), env, simulate_index=sim_idx,
            command_targets=_command(10 * (base + i)),
        )
        sim_idx += 1
    return sim_idx


def _make_storage(tmp_path: Path, defer_frames: bool = False):
    manager = _FakeRecorderManager(IMAGE_SHAPE, defer=defer_frames)
    env = _FakeEnv(manager)
    storage = LerobotDataStorage(dataset_path=str(tmp_path / "scratch"), robot_profile=_FakeProfile())
    writer = _FakeWriter()
    storage.configure_lerobot(env=env, cameras_conf=CAMERAS_CONF, writer=writer, task=TASK)
    return storage, env, writer, manager


def test_rows_pair_state_with_next_step_command(tmp_path: Path) -> None:
    """一行 = (state_i, 帧_i, action=command_{i+1})：action 后移一步，且取自命令快照而非 obs。"""
    storage, env, writer, _manager = _make_storage(tmp_path)
    _record_steps(storage, env, 0, 5, base=0.0)

    rows = writer.frames
    assert len(rows) == 4  # 5 步：第一步只缓存
    for i, row in enumerate(rows):
        assert np.array_equal(row["state"], _state(i))
        # 第 i 行的 action 是 storage.build_action(obs_{i+1}, command_{i+1}) 的返回值
        action_next = storage.build_action(_obs(i + 1), _command(10 * (i + 1)))
        assert np.array_equal(row["action"], action_next)
        assert row["action"].tolist() == [10.0 * (i + 1)] * 3
        assert row["action"][0] != _DECOY  # 不取自 obs 里的同名诱饵
        assert row["task"] == TASK
        # image key 与流类型一一对应；[0, 0, 0] 是该帧的 simulate_index（行 i 取帧 i）
        assert set(row["images"]) == {"camera_head", "camera_head_depth"}
        color, depth = PIXEL_BY_STREAM["color"], PIXEL_BY_STREAM["depth"]
        assert row["images"]["camera_head"][0, 0].tolist() == [i, color, color]
        assert row["images"]["camera_head_depth"][0, 0].tolist() == [i, depth, depth]


def test_first_call_only_caches_without_submitting(tmp_path: Path) -> None:
    """第一步没有可配对的上一帧状态：只缓存，不提交取帧任务、不写行。"""
    storage, env, writer, manager = _make_storage(tmp_path)

    _record_steps(storage, env, 0, 1, base=0.0)
    assert manager.submitted == []
    assert writer.frames == []
    assert storage.get_collected_frame_count() == 0

    # 第二步才提交第一行：(state_0, 帧_0, command_1)；本步的 state_1 只缓存
    storage.collection_data(_obs(1.0), env, simulate_index=1, command_targets=_command(10.0))
    assert sorted(manager.submitted) == [("camera_head", 0, "color"), ("camera_head", 0, "depth")]
    assert len(writer.frames) == 1
    assert np.array_equal(writer.frames[0]["state"], _state(0.0))
    assert writer.frames[0]["action"].tolist() == [10.0] * 3


def test_frame_index_uses_previous_simulate_index(tmp_path: Path) -> None:
    """第 k 次调用取第 k-1 步的帧：每行图像与该行 state 同帧，而不是领先一帧。"""
    start = 100  # 非零起点，区分"上一步的 sim_idx"与行号
    storage, env, writer, manager = _make_storage(tmp_path)
    _record_steps(storage, env, start, 5, base=0.0)

    # 每行对每个开启的流各提交一个 task（color + depth），共 4 行
    assert len(manager.submitted) == 4 * 2
    color_idx = [idx for _name, idx, kind in manager.submitted if kind == "color"]
    assert color_idx == [start + i for i in range(4)]  # 行 i 取帧 start + i（state_i 那一步）
    assert color_idx != [start + 1 + i for i in range(4)]  # 不是提交时刻（当前步）的 sim_idx
    assert [idx for _name, idx, kind in manager.submitted if kind == "depth"] == color_idx

    # 行内图像确实是该 sim_idx 的帧
    for i, row in enumerate(writer.frames):
        assert row["images"]["camera_head"][0, 0, 0] == start + i
        assert row["images"]["camera_head_depth"][0, 0, 0] == start + i


def test_missing_command_targets_raises(tmp_path: Path) -> None:
    """没有控制器命令快照就无法组装 action：必须报错，不能静默用 obs 顶替。"""
    storage, env, writer, manager = _make_storage(tmp_path)

    with pytest.raises(ValueError, match="command_targets"):
        storage.build_action(_obs(0.0), None)
    # 采集路径上 command_targets 为 None 或缺省同样报错，且不会提交任何行
    for kwargs in ({"simulate_index": 0, "command_targets": None}, {"simulate_index": 0}):
        with pytest.raises(ValueError, match="command_targets"):
            storage.collection_data(_obs(0.0), env, **kwargs)
    assert manager.submitted == []
    assert writer.frames == []


def test_save_data_flushes_paired_rows_and_drops_last_cached_row(tmp_path: Path) -> None:
    """任务成功：save_data 等待在途帧落地后 flush 已配对的行；末行没有下一步命令，不提交。"""
    storage, env, writer, _manager = _make_storage(tmp_path, defer_frames=True)
    storage.start_episode_recording(env, episode_index=0, start_simulate_index=0)
    _record_steps(storage, env, 0, 5, base=0.0)
    storage.stop_episode_recording(env, end_simulate_index=4)
    assert len(writer.frames) == 0  # 帧仍在途，add_frame 尚未执行

    storage.save_data(env=env)
    # 5 步 → 4 行；末行（state_4）没有被补交，flush 的恰好是已配对的 4 行
    assert len(writer.flushed) == 1
    assert [row["state"][0] for row in writer.flushed[0]] == [0.0, 1.0, 2.0, 3.0]
    assert [row["action"][0] for row in writer.flushed[0]] == [10.0, 20.0, 30.0, 40.0]
    assert writer.discarded == []

    # flush 后状态重置：下一集第一步同样只缓存，上一集缓存的末行不会泄漏进来
    assert storage.get_collected_frame_count() == 0
    _record_steps(storage, env, 5, 3, base=100.0)
    storage.save_data(env=env)
    assert len(writer.flushed) == 2
    assert [row["state"][0] for row in writer.flushed[1]] == [100.0, 101.0]
    assert [row["action"][0] for row in writer.flushed[1]] == [1010.0, 1020.0]


def test_clear_data_discards_rows_and_resets(tmp_path: Path) -> None:
    """任务失败：已提交的行全部丢弃、不 flush，缓存的末行同样作废，状态重置。"""
    storage, env, writer, manager = _make_storage(tmp_path)
    _record_steps(storage, env, 0, 4, base=0.0)
    assert storage.get_collected_frame_count() == 3

    storage.clear_data()
    assert writer.flushed == []
    assert [len(rows) for rows in writer.discarded] == [3]
    assert storage.get_collected_frame_count() == 0

    # 重置后新 episode 的第一步只缓存：上一集缓存的 state_3 不会泄漏进来
    manager.submitted.clear()
    _record_steps(storage, env, 4, 2, base=100.0)
    assert [row["state"][0] for row in writer.frames] == [100.0]
    assert [row["action"][0] for row in writer.frames] == [1010.0]
    assert [idx for _name, idx, _kind in manager.submitted] == [4, 4]

    # 只录了一步的 episode 没有任何已配对的行：save_data 丢弃本集而不 flush
    storage.clear_data()
    _record_steps(storage, env, 6, 1, base=200.0)
    storage.save_data(env=env)
    assert writer.flushed == []
    assert [len(rows) for rows in writer.discarded] == [3, 1, 0]
