"""数据平台连接设置，保存在 ``<项目>/config/collection/platform.json``。

设置里含有设备凭证，因此文件权限设为仅当前用户可读写（0600），并且 ``PlatformSettings`` 的
``repr`` 不输出凭证，避免被日志打印。
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from collection.config import DEFAULT_BATCH_SIZE

SETTINGS_VERSION = 1


class PlatformSettingsError(ValueError):
    """平台设置文件无法读取或内容不合法。"""


@dataclass(repr=False)
class PlatformSettings:
    """平台工单采集所需的全部连接参数。``format`` 是本地存储格式 id。"""

    base_url: str = ""                   # 数据平台地址，如 http://10.0.0.5:8080
    credential: str = ""                # 设备凭证（服务端 X-Device-Credential）
    scene_config: str = ""              # 场景配置 id（SceneRegistry 中的场景 YAML）
    scene_task: str = ""                # 场景任务
    mode: str = "teleop"                # 采集模式 id
    orcagym_addr: str = "localhost:50051"
    pico_port: int = 8001
    output_root: str = ""               # 输出根目录；每次采集在它下面新建一个子目录
    batch_size: int = DEFAULT_BATCH_SIZE
    format: str = "hdf5"                # 首选存储格式（本地格式 id）

    def __repr__(self) -> str:
        shown = "已填写" if self.credential else "未填写"
        return f"PlatformSettings(base_url={self.base_url!r}, credential={shown}, format={self.format!r})"


def settings_path() -> Path:
    """平台设置文件路径：``<项目>/config/collection/platform.json``。"""
    return Path(__file__).resolve().parents[2] / "config" / "collection" / "platform.json"


def load_settings(path=None) -> PlatformSettings:
    """读取设置；文件不存在时返回默认值。内容不合法时抛出 ``PlatformSettingsError``。"""
    file = Path(path) if path is not None else settings_path()
    if not file.is_file():
        return PlatformSettings()
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PlatformSettingsError(f"平台设置无法读取（{file.name}）：{type(e).__name__}") from e
    if not isinstance(data, dict):
        raise PlatformSettingsError("平台设置文件顶层应为 JSON 对象")
    values = {}
    for spec in fields(PlatformSettings):
        if spec.name not in data:
            continue
        value = data[spec.name]
        expected = type(getattr(PlatformSettings(), spec.name))
        if isinstance(value, bool) or not isinstance(value, expected):
            raise PlatformSettingsError(f"平台设置中的 {spec.name} 应为 {expected.__name__}")
        values[spec.name] = value
    return PlatformSettings(**values)


def save_settings(settings: PlatformSettings, path=None) -> Path:
    """原子写入设置并收紧文件权限，返回文件路径。"""
    file = Path(path) if path is not None else settings_path()
    file.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(settings)
    data["version"] = SETTINGS_VERSION
    fd, tmp_name = tempfile.mkstemp(prefix=".platform-", suffix=".json.tmp", dir=file.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, file)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    os.chmod(file, 0o600)
    return file
