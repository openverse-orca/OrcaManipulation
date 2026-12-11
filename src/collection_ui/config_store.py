"""配置文件的存放位置：``<项目根>/config/collection/<name>.yaml``。"""
from __future__ import annotations

import os

from collection.config import CollectionConfig, load_config, save_config
from collection.registry import PROJECT_SRC_DIR

CONFIG_DIR = os.path.join(os.path.dirname(PROJECT_SRC_DIR), "config", "collection")


def config_dir() -> str:
    return CONFIG_DIR


def config_path(name: str) -> str:
    return os.path.join(CONFIG_DIR, f"{name}.yaml")


def list_configs() -> list[str]:
    """按名称排序返回全部配置名称；目录不存在时视为空。"""
    if not os.path.isdir(CONFIG_DIR):
        return []
    return sorted(
        os.path.splitext(file_name)[0]
        for file_name in os.listdir(CONFIG_DIR)
        if file_name.lower().endswith(".yaml")
    )


def load(name_or_path: str) -> CollectionConfig:
    """按名称或完整路径读取配置。"""
    path = name_or_path if os.path.isabs(name_or_path) else config_path(name_or_path)
    return load_config(path)


def save(config: CollectionConfig) -> str:
    path = config_path(config.name)
    save_config(config, path)
    return path


def delete(name: str) -> None:
    os.remove(config_path(name))
