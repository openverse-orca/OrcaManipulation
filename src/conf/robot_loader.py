"""机器人定义文件加载。

每个机器人一份 ``conf/robots/<id>.yaml``：机械臂 / 夹爪参数、执行器分组、参考系、相机配置，
以及采集界面使用的标题和遥操作按键。``conf/<id>_conf.py`` 与采集界面的 ``RobotRegistry``
都从同一份文件加载，避免两处各写一遍。
"""
from __future__ import annotations

import os

import yaml

ROBOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robots")


def robot_definition_path(robot_id: str) -> str:
    return os.path.join(ROBOT_DIR, f"{robot_id}.yaml")


def load_robot_definition(robot_id: str) -> dict:
    """读取机器人定义；文件缺失或内容不是映射时抛出 ``FileNotFoundError`` / ``ValueError``。"""
    path = robot_definition_path(robot_id)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"未找到机器人定义文件: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"机器人定义文件内容不是映射: {path}")
    return data
