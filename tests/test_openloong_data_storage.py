"""OpenLoongRobotProfile 与 HDF5 列名属性测试。

覆盖：30 维 state 布局、action 取控制器命令快照、HDF5 dataset attrs 落盘。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from conf import openloong_conf  # noqa: E402
from dataStorage.openloong_data_storage import (  # noqa: E402
    OpenLoongDataStorage,
    OpenLoongRobotProfile,
)


def _obs(joint_base: float = 0.0) -> dict:
    """构造一帧 obs：各字段按块填不同数值，便于校验拼接顺序。"""
    return {
        "state/joint/position": np.full(14, joint_base, dtype=np.float32) + np.arange(14),
        "/action/joint/position": np.zeros(14, dtype=np.float32),
        "/action/joint/motor": np.zeros(14, dtype=np.float32),
        "/action/effector/position": np.zeros(2, dtype=np.float32),
        "/action/end/position": np.stack([np.full(3, 1.0), np.full(3, 2.0)]).astype(np.float32),
        "/action/end/orientation": np.stack([np.full(4, 3.0), np.full(4, 4.0)]).astype(np.float32),
        "/action/effector/motor": np.array([25.5, 51.0], dtype=np.float32),
    }


def _targets() -> dict:
    return {
        "/action/end/target_position": np.stack([np.full(3, 5.0), np.full(3, 6.0)]).astype(np.float32),
        "/action/end/target_orientation": np.stack([np.full(4, 7.0), np.full(4, 8.0)]).astype(np.float32),
    }


def test_state_is_30d_joints_then_eef_then_gripper() -> None:
    profile = OpenLoongRobotProfile()
    state = profile.build_state(_obs(joint_base=0.5))

    assert profile.state_dim == state.shape[0] == 30
    assert np.allclose(state[:14], 0.5 + np.arange(14))  # 实测关节角在前
    assert np.allclose(state[14:17], 1.0) and np.allclose(state[17:21], 3.0)
    assert np.allclose(state[21:24], 2.0) and np.allclose(state[24:28], 4.0)
    # 夹爪按量程上限 255 归一化
    assert np.allclose(state[28:], [25.5 / 255, 51.0 / 255])
    assert len(profile.state_names) == 30
    assert profile.state_names[:14] == openloong_conf.l_arm["joint_names"] + openloong_conf.r_arm["joint_names"]
    assert profile.state_names[-2:] == ["l_gripper", "r_gripper"]


def test_action_is_controller_command() -> None:
    profile = OpenLoongRobotProfile()
    action = profile.build_action(_obs(), _targets())

    assert profile.action_dim == action.shape[0] == 16
    assert np.allclose(action[:3], 5.0) and np.allclose(action[3:7], 7.0)
    assert np.allclose(action[7:10], 6.0) and np.allclose(action[10:14], 8.0)
    assert np.allclose(action[14:], [25.5 / 255, 51.0 / 255])
    assert len(profile.action_names) == profile.action_dim
    assert profile.action_names[0] == "l_target_pos_x" and profile.action_names[-1] == "r_gripper"


def test_hdf5_datasets_carry_column_names(tmp_path: Path) -> None:
    storage = OpenLoongDataStorage(dataset_path=str(tmp_path), hdf5_path="record/stat.hdf5")
    env = SimpleNamespace(data=SimpleNamespace(time=0.0))
    storage.collection_data({**_obs(), **_targets()}, env=env)
    hdf5_path = storage.get_hdf5_absolute_path()  # save_data 之后会切到下一个 unit 目录
    storage.save_data()

    with h5py.File(hdf5_path, "r") as f:
        joint_names = openloong_conf.l_arm["joint_names"] + openloong_conf.r_arm["joint_names"]
        assert f["state/joint/position"].attrs["names"].tolist() == joint_names
        assert f["state/joint/position"].attrs["unit"] == "rad"
        assert f["/action/joint/motor"].attrs["names"].tolist() == (
            openloong_conf.l_arm["motors_names"] + openloong_conf.r_arm["motors_names"]
        )
        assert f["/action/joint/motor"].attrs["unit"] == "N"
        ee_names = [openloong_conf.l_arm["ee_site_name"], openloong_conf.r_arm["ee_site_name"]]
        assert f["/action/end/position"].attrs["names"].tolist() == ee_names
        assert f["/action/end/target_orientation"].attrs["quat_order"] == "xyzw"
        assert f["/action/end/target_orientation"].attrs["frame"] == openloong_conf.base_body


def test_hdf5_rows_pair_obs_with_next_command(tmp_path: Path) -> None:
    """HDF5 行契约：第 i 行 = (obs_i, command_{i+1})，与 LeRobot / RLDS 的移位一致。"""
    storage = OpenLoongDataStorage(dataset_path=str(tmp_path), hdf5_path="record/stat.hdf5")
    env = SimpleNamespace(data=SimpleNamespace(time=0.0))
    for i in range(3):
        targets = {"/action/end/target_position": np.full((2, 3), 10.0 + i, dtype=np.float32)}
        storage.collection_data(_obs(joint_base=float(i)), env, command_targets=targets, simulate_index=i)
    hdf5_path = storage.get_hdf5_absolute_path()
    storage.save_data()

    with h5py.File(hdf5_path, "r") as f:
        # 第 i 步关节角 = i + 列号；第 i 步命令 = 10 + i
        assert f["state/joint/position"][:, 0].tolist() == [0.0, 1.0]  # 末行丢弃
        assert f["/action/end/target_position"][:, 0, 0].tolist() == [11.0, 12.0]
        assert len(f["time_step"]) == 2


def test_state_requires_joint_position() -> None:
    """没有实测关节角的 obs 不能静默产出残缺 state。"""
    obs = _obs()
    del obs["state/joint/position"]
    with pytest.raises(KeyError):
        OpenLoongRobotProfile().build_state(obs)
