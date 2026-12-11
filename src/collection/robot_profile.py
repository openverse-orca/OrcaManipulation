"""通用机器人 Profile：按所选信号生成 obs / state / action / attrs。

取代各机器人的 ``XxxRobotProfile`` 子类：机器人差异全部来自 ``RobotConfig`` 数据，
选择哪些数据写入 state / action 由配置注入。
"""
from __future__ import annotations

import numpy as np
from typing_extensions import override

from collection.robot_config import (
    KIND_ACTUATOR_CTRL,
    KIND_JOINT_QPOS,
    KIND_SENSOR,
    KIND_SITE_POSE,
    RobotConfig,
    SignalSpec,
)
from dataStorage.robot_profile import RobotProfile


class ConfigurableRobotProfile(RobotProfile):
    """按 ``observation`` / ``action`` 中列出的信号 id 组装数据的通用 Profile。

    Args:
        robot: 机器人配置（提供信号目录）。
        observation: 写入 state 的信号 id，顺序即数据列顺序。
        action: 写入 action 的信号 id，顺序即数据列顺序。
    """

    def __init__(self, robot: RobotConfig, observation: list[str], action: list[str]):
        catalog = {s.id: s for s in robot.signals}
        unknown = [i for i in (*observation, *action) if i not in catalog]
        if unknown:
            raise KeyError(f"机器人 {robot.id} 的信号目录中没有: {unknown}")
        self._robot = robot
        self._state_specs = tuple(catalog[i] for i in observation)
        self._action_specs = tuple(catalog[i] for i in action)
        selected = set(observation) | set(action)
        # obs 字典记录的信号：所选信号 + 始终记录的信号（按目录顺序）
        self._record_specs = tuple(
            s for s in robot.signals if not s.is_command and (s.always_record or s.id in selected)
        )

    @property
    def obs_keys(self) -> list[str]:
        return [s.key for s in self._record_specs]

    @property
    def command_observation_keys(self) -> list[str]:
        """被选为观测的控制器命令的落盘键；这些值由运行器从命令快照并入观测字典。"""
        return [s.key for s in self._state_specs if s.is_command]

    def placeholder_obs(self) -> dict[str, np.ndarray]:
        """机器人尚未 spawn（``env.model.nu == 0``）阶段的占位零向量。"""
        return {s.key: np.zeros(s.dim, dtype=np.float32) for s in self._record_specs}

    @staticmethod
    def _read(env, spec: SignalSpec) -> np.ndarray:
        names = spec.names
        if spec.kind == KIND_JOINT_QPOS:
            names = [env.joint(n) for n in names]
            values = env.query_joint_qpos(names)
            return np.array([values[n] for n in names], dtype=np.float32).flatten()
        if spec.kind == KIND_ACTUATOR_CTRL:
            ids = [env.model.actuator_name2id(env.actuator(n)) for n in names]
            return np.array([env.ctrl[i] for i in ids], dtype=np.float32).flatten()
        if spec.kind == KIND_SITE_POSE:
            names = [env.site(n) for n in names]
            poses = env.query_site_pos_and_quat_B(names, [env.body(spec.frame)])
            if spec.pose_part == "quat":
                return np.array([poses[n]["xquat"][[1, 2, 3, 0]] for n in names], dtype=np.float32)
            return np.array([poses[n]["xpos"] for n in names], dtype=np.float32)
        if spec.kind == KIND_SENSOR:
            objects = [env.sensor(n) for n in names]
            values = env.query_sensor_data(objects)
            return np.array([np.asarray(values[o], dtype=np.float32).flatten()[0] for o in objects])
        raise KeyError(f"信号 {spec.id} 的来源类型 {spec.kind} 不能从环境读取")

    @override
    def obs_callback(self, env) -> dict:
        return {s.key: self._read(env, s) for s in self._record_specs}

    @staticmethod
    def _block(spec: SignalSpec, value) -> np.ndarray:
        data = np.asarray(value, dtype=np.float32).reshape(len(spec.names), len(spec.components))
        if spec.range_max:
            upper = np.asarray(spec.range_max, dtype=np.float32).reshape(-1, 1)
            data = np.clip(data, 0.0, upper) / upper
        return data

    @staticmethod
    def _groups(specs: tuple[SignalSpec, ...]) -> list[tuple[SignalSpec, ...]]:
        """把相邻且 ``names`` 相同的信号归为一组。"""
        groups: list[tuple[SignalSpec, ...]] = []
        for spec in specs:
            if groups and groups[-1][-1].names == spec.names:
                groups[-1] = (*groups[-1], spec)
            else:
                groups.append((spec,))
        return groups

    @classmethod
    def _grouped(cls, specs: tuple[SignalSpec, ...], read) -> list[np.ndarray]:
        """把信号展开成逐实体的行。

        同组信号（位置与姿态）按实体交错：输出顺序为 ``l_pos, l_quat, r_pos, r_quat``，
        与既有数据集的列顺序一致。
        """
        rows: list[np.ndarray] = []
        for group in cls._groups(specs):
            blocks = [cls._block(s, read(s)) for s in group]
            if len(group) == 1:
                rows.extend(b.reshape(-1) for b in blocks)
            else:
                rows.extend(
                    np.concatenate([b[k] for b in blocks]) for k in range(len(group[0].names))
                )
        return rows

    @classmethod
    def _columns(cls, specs: tuple[SignalSpec, ...]) -> list[str]:
        columns: list[str] = []
        for group in cls._groups(specs):
            parts = [np.asarray(s.columns).reshape(len(s.names), len(s.components)) for s in group]
            if len(group) == 1:
                columns.extend(parts[0].reshape(-1).tolist())
            else:
                stacked = np.concatenate(parts, axis=1)
                columns.extend(stacked.reshape(-1).tolist())
        return columns

    @override
    def build_state(self, obs: dict) -> np.ndarray:
        rows = self._grouped(self._state_specs, lambda s: obs[s.key])
        return np.concatenate(rows).astype(np.float32) if rows else np.zeros(0, dtype=np.float32)

    @override
    def build_action(self, obs: dict, command_targets: dict | None) -> np.ndarray:
        def read(s: SignalSpec):
            if s.is_command:
                return command_targets[s.key]
            return obs[s.key]

        rows = self._grouped(self._action_specs, read)
        return np.concatenate(rows).astype(np.float32) if rows else np.zeros(0, dtype=np.float32)

    @property
    @override
    def state_dim(self) -> int:
        return sum(s.dim for s in self._state_specs)

    @property
    @override
    def state_names(self) -> list[str]:
        return self._columns(self._state_specs)

    @property
    @override
    def action_dim(self) -> int:
        return sum(s.dim for s in self._action_specs)

    @property
    @override
    def action_names(self) -> list[str]:
        return self._columns(self._action_specs)

    @property
    @override
    def dataset_attrs(self) -> dict[str, dict]:
        attrs: dict[str, dict] = {}
        for spec in self._robot.signals:
            entry = {k: v for k, v in (
                ("names", spec.names), ("unit", spec.unit), ("frame", spec.frame),
                ("source", spec.source), ("quat_order", spec.quat_order),
            ) if v is not None}
            attrs[spec.key] = entry
        return attrs
