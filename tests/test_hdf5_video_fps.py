"""Hdf5DataStorage 视频保存的帧率传递单元测试。

覆盖：``video_fps`` 透传给 ``env.save_streaming``、默认 ``None``（按实际时间戳）、
``video_frame_index`` 不受 ``fps`` 影响。
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from orca_gym.recorder.camera_recorder import RemuxResult

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dataStorage.abstract_data_storage import Hdf5DataStorage  # noqa: E402

CAMERAS_CONF = {
    "camera_head": {"width": 8, "height": 6, "capture_rgb": True},
}


class _StubProfile:
    dataset_attrs = {}

    def obs_callback(self, env):
        return {"qpos": [0.0, 1.0]}


class _Storage(Hdf5DataStorage):
    pass


class _FakeEnv:
    """记录 ``save_streaming`` 调用参数的最小环境替身。"""

    def __init__(self, frame_indices):
        self.calls = []
        self.data = SimpleNamespace(time=0.0)
        self._frame_indices = frame_indices

    def start_streaming(self, camera_name, **props):
        pass

    def save_streaming(self, **kwargs):
        self.calls.append(kwargs)
        indices = self._frame_indices
        future = Future()
        future.set_result(
            RemuxResult(
                file_path=kwargs["file_path"],
                frame_count=len(indices),
                frame_indices=indices,
                timestamps_ns=[i * 33_000_000 for i in indices],
            )
        )
        return future


def _collect_and_save(tmp_path, video_fps, frame_indices=(0, 1, 2)):
    storage = _Storage(dataset_path=str(tmp_path), robot_profile=_StubProfile(), hdf5_path="record/stat.hdf5")
    storage.set_video_path("video")
    storage.video_fps = video_fps
    env = _FakeEnv(frame_indices)
    storage.setup_cameras(env, CAMERAS_CONF, show_viewer=False)
    storage.start_episode_recording(env, 0, 0)
    for sim_idx in (0, 1, 2):
        storage.collection_data({"qpos": [0.0, 1.0]}, env, simulate_index=sim_idx)
    storage.stop_episode_recording(env, 2)
    # save_data 之后会切到下一个 unit 路径，先记下本次 unit 的路径
    hdf5_path = storage.get_hdf5_absolute_path()
    video_dir = storage.get_video_absolute_path()
    storage.save_data(env=env)
    return env, hdf5_path, video_dir


@pytest.mark.parametrize("video_fps, expected_fps", [(30, 30), (None, None)])
def test_video_fps_passed_to_save_streaming(tmp_path, video_fps, expected_fps):
    env, _, video_dir = _collect_and_save(tmp_path, video_fps)
    assert len(env.calls) == 1
    assert env.calls[0]["fps"] == expected_fps
    assert env.calls[0]["camera_name"] == "camera_head"
    assert env.calls[0]["camera_type"] == "color"
    assert env.calls[0]["file_path"] == os.path.join(video_dir, "camera_head_color.mp4")


def test_default_video_fps_is_none(tmp_path):
    storage = _Storage(dataset_path=str(tmp_path), robot_profile=_StubProfile(), hdf5_path="record/stat.hdf5")
    assert storage.video_fps is None


def test_video_frame_index_unaffected_by_fps(tmp_path):
    _, hdf5_path, _ = _collect_and_save(tmp_path, 30)
    with h5py.File(hdf5_path, "r") as f:
        assert np.array_equal(f["video_frame_index/camera_head/color"][:], [0, 1, 2])
