"""OpenLoong 机器人存储模块。

包含：
- ``OpenLoongRobotProfile``：OpenLoong 机器人型号 profile（格式无关），
  封装 ``obs_callback`` + ``build_state`` + ``build_action`` + ``state_dim`` /
  ``state_names`` / ``action_dim`` / ``action_names`` + ``dataset_attrs``
- ``OpenLoongDataStorage``：OpenLoong HDF5 数据存储叶子类，组合 profile
"""
from __future__ import annotations

import numpy as np

from conf import openloong_conf
from dataStorage.abstract_data_storage import Hdf5DataStorage
from dataStorage.robot_profile import TARGET_EE_NAMES, RobotProfile
from orca_gym.environment.orca_gym_local_env import OrcaGymLocalEnv


# ---------------------------------------------------------------------------
# state（30 维）/ action（16 维）列名
# ---------------------------------------------------------------------------

_ARM_JOINT_NAMES: list[str] = openloong_conf.l_arm["joint_names"] + openloong_conf.r_arm["joint_names"]

# 左右手末端：l_pos(3), l_quat_xyzw(4), r_pos(3), r_quat_xyzw(4)
_EE_NAMES: list[str] = [
    "l_pos_x", "l_pos_y", "l_pos_z",
    "l_quat_x", "l_quat_y", "l_quat_z", "l_quat_w",
    "r_pos_x", "r_pos_y", "r_pos_z",
    "r_quat_x", "r_quat_y", "r_quat_z", "r_quat_w",
]

# state：[l_arm_q(7), r_arm_q(7), l_pos(3), l_quat(4), r_pos(3), r_quat(4), l_gripper, r_gripper]
_OPENLOONG_STATE_NAMES: list[str] = _ARM_JOINT_NAMES + _EE_NAMES + ["l_gripper", "r_gripper"]

# action：控制器命令 [l_target_pos(3), l_target_quat(4), r_target_pos(3), r_target_quat(4),
#          l_gripper, r_gripper]
_OPENLOONG_ACTION_NAMES: list[str] = TARGET_EE_NAMES + ["l_gripper", "r_gripper"]

# HDF5 数据集属性（写入各 dataset 的 attrs）
_EE_SITE_NAMES: list[str] = [openloong_conf.l_arm["ee_site_name"], openloong_conf.r_arm["ee_site_name"]]
_GRIPPER_ACTUATOR_NAMES: list[str] = openloong_conf.gripper_l["actuator_names"] + openloong_conf.gripper_r["actuator_names"]
_OPENLOONG_DATASET_ATTRS: dict[str, dict] = {
    "state/joint/position": {
        "names": _ARM_JOINT_NAMES,
        "unit": "rad",
        "source": "qpos",
    },
    "/action/joint/position": {
        "names": openloong_conf.l_arm["positions_names"] + openloong_conf.r_arm["positions_names"],
        "unit": "rad",
        "source": "ctrl",
    },
    "/action/joint/motor": {
        "names": openloong_conf.l_arm["motors_names"] + openloong_conf.r_arm["motors_names"],
        "unit": "N",
        "source": "ctrl",
    },
    "/action/effector/position": {
        "names": openloong_conf.gripper_l["joint_names"] + openloong_conf.gripper_r["joint_names"],
        "source": "qpos",
    },
    "/action/effector/motor": {
        "names": _GRIPPER_ACTUATOR_NAMES,
        "source": "ctrl",
    },
    "/action/end/position": {
        "names": _EE_SITE_NAMES,
        "unit": "m",
        "frame": openloong_conf.base_body,
        "source": "site xpos",
    },
    "/action/end/orientation": {
        "names": _EE_SITE_NAMES,
        "quat_order": "xyzw",
        "frame": openloong_conf.base_body,
        "source": "site xquat",
    },
    "/action/end/target_position": {
        "names": _EE_SITE_NAMES,
        "unit": "m",
        "frame": openloong_conf.base_body,
        "source": "controller command",
    },
    "/action/end/target_orientation": {
        "names": _EE_SITE_NAMES,
        "quat_order": "xyzw",
        "frame": openloong_conf.base_body,
        "source": "controller command",
    },
}


class OpenLoongRobotProfile(RobotProfile):
    """OpenLoong 机器人型号 profile（格式无关）。

    obs_callback（HDF5 / LeRobot 共用）：
        采集关节位置、电机值、末端位姿等观测数据。

    build_state（仅 LeRobot / RLDS 调用）：
        组装 30 维 state 向量：
        [l_arm_q(7), r_arm_q(7), l_pos(3), l_quat_xyzw(4), r_pos(3), r_quat_xyzw(4),
         l_gripper_norm(1), r_gripper_norm(1)]
        关节角来自实测 ``state/joint/position``。
        夹爪归一化：按 ``openloong_conf.gripper_l/r.actuator_ranges[0]``
        的最大值归一化到 [0, 1]。

    build_action（仅 LeRobot / RLDS 调用）：
        组装 16 维 action 向量（控制器命令）：
        [l_target_pos(3), l_target_quat_xyzw(4), r_target_pos(3), r_target_quat_xyzw(4),
         l_gripper_norm(1), r_gripper_norm(1)]
        末端目标来自臂控制器命令快照 ``/action/end/target_position`` /
        ``/action/end/target_orientation``，夹爪命令为当前步夹爪 ``ctrl``（归一化同 state）。
    """

    def __init__(self):
        self._l_grip_max = float(openloong_conf.gripper_l["actuator_ranges"][0][1])
        self._r_grip_max = float(openloong_conf.gripper_r["actuator_ranges"][0][1])

    def obs_callback(self, env: OrcaGymLocalEnv) -> dict:
        """采集 OpenLoong 观测数据。

        返回 obs 字典，包含关节位置、电机值、末端位姿等。
        """
        obs = {}
        joint_names = openloong_conf.l_arm["joint_names"] + openloong_conf.r_arm["joint_names"]
        joint_names = [env.joint(joint_name) for joint_name in joint_names]

        gripper_names = openloong_conf.gripper_l["joint_names"] + openloong_conf.gripper_r["joint_names"]
        gripper_names = [env.joint(gripper_name) for gripper_name in gripper_names]

        gripper_motor_names = openloong_conf.gripper_l["actuator_names"] + openloong_conf.gripper_r["actuator_names"]
        gripper_motor_names = [env.actuator(gripper_motor_name) for gripper_motor_name in gripper_motor_names]
        gripper_motor_id = [env.model.actuator_name2id(gripper_motor_name) for gripper_motor_name in gripper_motor_names]

        ee_site_names = [openloong_conf.l_arm["ee_site_name"], openloong_conf.r_arm["ee_site_name"]]
        ee_site_names = [env.site(ee_site_name) for ee_site_name in ee_site_names]

        arm_motor_names = openloong_conf.l_arm["motors_names"] + openloong_conf.r_arm["motors_names"]
        arm_motor_names = [env.actuator(name) for name in arm_motor_names]
        arm_motor_id = [env.model.actuator_name2id(name) for name in arm_motor_names]

        arm_position_names = openloong_conf.l_arm["positions_names"] + openloong_conf.r_arm["positions_names"]
        arm_position_names = [env.joint(arm_position_name) for arm_position_name in arm_position_names]
        arm_position_id = [env.model.actuator_name2id(arm_position_name) for arm_position_name in arm_position_names]

        qpos = env.query_joint_qpos(joint_names)
        gripper_qpos = env.query_joint_qpos(gripper_names)
        ee_site_pos_quat = env.query_site_pos_and_quat_B(ee_site_names, [env.body(openloong_conf.base_body)])
        gripper_motor_values = [env.ctrl[id] for id in gripper_motor_id]
        arm_motor_values = [env.ctrl[id] for id in arm_motor_id]
        arm_position_values = [env.ctrl[id] for id in arm_position_id]

        obs["state/joint/position"] = np.array([qpos[joint_name] for joint_name in joint_names], dtype=np.float32).flatten()

        obs["/action/joint/position"] = np.array(arm_position_values, dtype=np.float32).flatten()
        obs["/action/joint/motor"] = np.array(arm_motor_values, dtype=np.float32).flatten()
        obs["/action/effector/position"] = np.array([gripper_qpos[gripper_name] for gripper_name in gripper_names], dtype=np.float32).flatten()
        obs["/action/effector/motor"] = np.array([gripper_motor_values], dtype=np.float32).flatten()
        obs["/action/end/position"] = np.array([ee_site_pos_quat[ee_site_name]["xpos"] for ee_site_name in ee_site_names], dtype=np.float32)
        obs["/action/end/orientation"] = np.array([ee_site_pos_quat[ee_site_name]["xquat"][[1, 2, 3, 0]] for ee_site_name in ee_site_names], dtype=np.float32)
        return obs

    @property
    def state_dim(self) -> int:
        return 30

    @property
    def state_names(self) -> list[str]:
        return _OPENLOONG_STATE_NAMES

    @property
    def action_dim(self) -> int:
        return 16

    @property
    def action_names(self) -> list[str]:
        return _OPENLOONG_ACTION_NAMES

    @property
    def dataset_attrs(self) -> dict[str, dict]:
        return _OPENLOONG_DATASET_ATTRS

    def _gripper_norm(self, obs: dict) -> np.ndarray:
        """夹爪 ctrl（``/action/effector/motor``）按各自量程归一化到 [0, 1]。"""
        motor = np.asarray(obs["/action/effector/motor"], dtype=np.float32).flatten()
        l_grip_norm = float(np.clip(motor[0], 0.0, self._l_grip_max)) / self._l_grip_max
        r_grip_norm = float(np.clip(motor[1], 0.0, self._r_grip_max)) / self._r_grip_max
        return np.array([l_grip_norm, r_grip_norm], dtype=np.float32)

    @staticmethod
    def _ee_vector(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """(2, 3) 位置 + (2, 4) xyzw 姿态 → [l_pos, l_quat, r_pos, r_quat]。"""
        return np.concatenate([pos[0], quat[0], pos[1], quat[1]])

    def build_state(self, obs: dict) -> np.ndarray:
        """从 obs 组装 30 维 state。

        Args:
            obs: ``obs_callback`` 返回的观测字典，需包含以下键：
                - "state/joint/position": (14,) 左右臂关节角（实测）
                - "/action/end/position": (2, 3) 左右手末端位置
                - "/action/end/orientation": (2, 4) 左右手末端姿态（xyzw 四元数）
                - "/action/effector/motor": (2,) 左右夹爪电机值

        Returns:
            float32 向量，形状 (30,)，夹爪已归一化。
        """
        arm_q = np.asarray(obs["state/joint/position"], dtype=np.float32).flatten()
        pos = np.asarray(obs["/action/end/position"], dtype=np.float32)   # (2, 3)
        quat = np.asarray(obs["/action/end/orientation"], dtype=np.float32)  # (2, 4)
        return np.concatenate([
            arm_q,
            self._ee_vector(pos, quat),
            self._gripper_norm(obs),
        ]).astype(np.float32)

    def build_action(self, obs: dict, command_targets: dict | None) -> np.ndarray:
        """从控制器命令快照组装 16 维 action。

        Args:
            obs: ``obs_callback`` 返回的观测字典，需包含 "/action/effector/motor"。
            command_targets: 臂控制器命令快照，需包含以下键：
                - "/action/end/target_position": (2, 3) 左右手末端目标位置
                - "/action/end/target_orientation": (2, 4) 左右手末端目标姿态（xyzw）

        Returns:
            float32 向量，形状 (16,)，夹爪已归一化。
        """
        pos = np.asarray(command_targets["/action/end/target_position"], dtype=np.float32)   # (2, 3)
        quat = np.asarray(command_targets["/action/end/target_orientation"], dtype=np.float32)  # (2, 4)
        return np.concatenate([
            self._ee_vector(pos, quat),
            self._gripper_norm(obs),
        ]).astype(np.float32)


class OpenLoongDataStorage(Hdf5DataStorage):
    """OpenLoong HDF5 数据存储叶子类。

    组合 ``OpenLoongRobotProfile`` + ``Hdf5DataStorage``。
    构造签名与原 ``AbstractDataStorage`` 子类一致（内部自动创建 profile），
    保证 HDF5 采集脚本（如 ``data_collection_tele.py``）无需改动。
    """

    def __init__(self, dataset_path: str, hdf5_path: str = None):
        super().__init__(
            dataset_path=dataset_path,
            robot_profile=OpenLoongRobotProfile(),
            hdf5_path=hdf5_path,
        )
