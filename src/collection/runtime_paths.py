"""子进程运行时的导入路径处理。

``orca_gym`` 在部分环境中会被 site-packages 下的同名空目录遮蔽，既有采集脚本
通过把 OrcaGym 仓库根目录加入 ``sys.path`` 规避；本模块沿用同一做法。
"""
from __future__ import annotations

import os
import sys

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(SRC_DIR)


def orca_gym_root() -> str | None:
    """定位 OrcaGym 仓库根目录：优先环境变量 ``ORCA_GYM_ROOT``，否则取本项目的同级目录。"""
    candidates = [os.environ.get("ORCA_GYM_ROOT", ""), os.path.join(os.path.dirname(PROJECT_ROOT), "OrcaGym")]
    for root in candidates:
        if root and os.path.isfile(os.path.join(root, "orca_gym", "__init__.py")):
            return root
    return None


def ensure_runtime_paths() -> None:
    """把本项目的 ``src`` 与 OrcaGym 仓库加入导入路径（已存在时不重复添加）。"""
    for path in (SRC_DIR, orca_gym_root()):
        if path and path not in sys.path:
            sys.path.append(path)
