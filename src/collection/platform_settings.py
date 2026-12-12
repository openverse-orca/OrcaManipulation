"""数据平台的本地设置，保存在 ``<项目>/config/collection/`` 下的三个文件中：

- ``platform.json``：服务器地址；
- ``credentials.json``：设备凭证列表（含凭证，文件权限设为仅当前用户可读写 0600）；
- ``work_orders.json``：每个「设备凭证 + 平台工单」各一份的运行参数。

含凭证的类的 ``repr`` 不输出凭证，避免被日志打印。
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from collection.config import DEFAULT_BATCH_SIZE

SETTINGS_VERSION = 2
CREDENTIALS_VERSION = 1
ORDERS_VERSION = 1


class PlatformSettingsError(ValueError):
    """平台设置文件无法读取或内容不合法。"""


@dataclass(repr=False)
class PlatformSettings:
    """数据平台的服务器地址，如 http://10.0.0.5:8080。"""

    base_url: str = ""


@dataclass(repr=False)
class Credential:
    """一份设备凭证（服务端 X-Device-Credential）。``id`` 用来关联使用它的工单运行参数；
    ``name`` 是该设备在平台上的名称，由心跳响应下发后保存，采集端不自行设置。"""

    id: str
    name: str = ""
    credential: str = ""

    def __repr__(self) -> str:
        shown = "已填写" if self.credential else "未填写"
        return f"Credential(id={self.id!r}, name={self.name!r}, credential={shown})"


@dataclass
class OrderSettings:
    """一个平台工单的运行参数。``format`` 是本地存储格式 id。"""

    scene_config: str = ""              # 场景配置 id（SceneRegistry 中的场景 YAML）
    scene_task: str = ""                # 场景任务
    mode: str = "teleop"                # 采集模式 id
    orcagym_addr: str = "localhost:50051"
    pico_port: int = 8001
    output_root: str = ""              # 输出根目录；每次采集在它下面新建一个子目录
    batch_size: int = DEFAULT_BATCH_SIZE
    format: str = "hdf5"


def settings_path() -> Path:
    """服务器地址文件路径：``<项目>/config/collection/platform.json``。"""
    return Path(__file__).resolve().parents[2] / "config" / "collection" / "platform.json"


def credentials_path() -> Path:
    """设备凭证文件路径，与 ``settings_path()`` 在同一目录。"""
    return settings_path().parent / "credentials.json"


def orders_path() -> Path:
    """工单运行参数文件路径，与 ``settings_path()`` 在同一目录。"""
    return settings_path().parent / "work_orders.json"


def credential_label(item: Credential) -> str:
    """设备凭证在界面上的显示文字：平台上的设备名称；尚未从平台取到名称时用编号代替。"""
    return item.name or f"设备 {item.id}"


def new_credential_id(credentials: list[Credential]) -> str:
    """生成一个尚未使用的设备凭证 id。"""
    used = {item.id for item in credentials}
    number = len(used) + 1
    while f"dev{number}" in used:
        number += 1
    return f"dev{number}"


def load_settings(path=None) -> PlatformSettings:
    """读取服务器地址；文件不存在时返回默认值。旧格式的设置在这里迁移，见模块说明下方。"""
    file = Path(path) if path is not None else settings_path()
    data = _read_json(file, "平台设置")
    if data is None:
        return PlatformSettings()
    if "credential" in data:
        data = _migrate_legacy_settings(data)
    return _build(PlatformSettings, data, "平台设置")


def save_settings(settings: PlatformSettings, path=None) -> Path:
    """原子写入服务器地址，返回文件路径。"""
    file = Path(path) if path is not None else settings_path()
    _write_json(file, {**asdict(settings), "version": SETTINGS_VERSION}, private=False)
    return file


def load_credentials(path=None) -> list[Credential]:
    """读取设备凭证列表；文件不存在时返回空列表。"""
    file = Path(path) if path is not None else credentials_path()
    data = _read_json(file, "设备凭证")
    if data is None:
        return []
    raw = data.get("credentials", [])
    if not isinstance(raw, list):
        raise PlatformSettingsError("设备凭证文件中的 credentials 应为列表")
    return [_build(Credential, item, "设备凭证") for item in raw]


def save_credentials(credentials: list[Credential], path=None) -> Path:
    """原子写入设备凭证列表并收紧文件权限，返回文件路径。"""
    file = Path(path) if path is not None else credentials_path()
    data = {"version": CREDENTIALS_VERSION, "credentials": [asdict(item) for item in credentials]}
    _write_json(file, data, private=True)
    return file


def load_orders(path=None) -> dict[str, dict[str, OrderSettings]]:
    """读取工单运行参数：``{凭证 id: {工单 ID: OrderSettings}}``；文件不存在时返回空字典。

    同一凭证下的工单按最近保存的顺序排列。
    """
    file = Path(path) if path is not None else orders_path()
    data = _read_json(file, "工单运行参数")
    if data is None:
        return {}
    raw = data.get("orders", {})
    if not isinstance(raw, dict):
        raise PlatformSettingsError("工单运行参数文件中的 orders 应为映射")
    orders: dict[str, dict[str, OrderSettings]] = {}
    for credential_id, items in raw.items():
        if not isinstance(items, dict):
            raise PlatformSettingsError("工单运行参数文件中每个凭证下的内容应为映射")
        orders[credential_id] = {task_id: _build(OrderSettings, item, "工单运行参数")
                                for task_id, item in items.items()}
    return orders


def save_orders(orders: dict[str, dict[str, OrderSettings]], path=None) -> Path:
    """原子写入工单运行参数，返回文件路径。"""
    file = Path(path) if path is not None else orders_path()
    data = {"version": ORDERS_VERSION,
            "orders": {credential_id: {task_id: asdict(item) for task_id, item in items.items()}
                       for credential_id, items in orders.items()}}
    _write_json(file, data, private=False)
    return file


# ---------- 内部 ----------


def _migrate_legacy_settings(data: dict) -> dict:
    """旧版 ``platform.json`` 里同时存着设备凭证和运行参数：凭证迁入 ``credentials.json``
    （仅当该文件尚不存在且旧凭证非空，避免重复迁移），运行参数没有对应的工单，不保留。"""
    file = credentials_path()
    legacy = data["credential"]
    if isinstance(legacy, str) and legacy and not file.exists():
        save_credentials([Credential(id="dev1", credential=legacy)], file)
    data = {"base_url": data.get("base_url", "")}
    save_settings(PlatformSettings(**data))
    return data


def _read_json(file: Path, what: str) -> dict | None:
    if not file.is_file():
        return None
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PlatformSettingsError(f"{what}无法读取（{file.name}）：{type(e).__name__}") from e
    if not isinstance(data, dict):
        raise PlatformSettingsError(f"{what}文件顶层应为 JSON 对象")
    return data


# 本模块的 dataclass 字段只用这两种类型
_FIELD_TYPES = {"str": str, "int": int}


def _build(cls, data: object, what: str):
    """按 dataclass 的字段类型检查 JSON 内容；文件里没有的字段取默认值。"""
    if not isinstance(data, dict):
        raise PlatformSettingsError(f"{what}文件中的条目应为 JSON 对象")
    values = {}
    for spec in fields(cls):
        if spec.name not in data:
            continue
        value = data[spec.name]
        expected = _FIELD_TYPES[spec.type]
        if isinstance(value, bool) or not isinstance(value, expected):
            raise PlatformSettingsError(f"{what}中的 {spec.name} 应为 {expected.__name__}")
        values[spec.name] = value
    try:
        return cls(**values)
    except TypeError as e:                       # 缺少必填字段（如凭证条目没有 id）
        raise PlatformSettingsError(f"{what}不完整：{e}") from e


def _write_json(file: Path, data: dict, private: bool) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".platform-", suffix=".json.tmp", dir=file.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        if private:
            os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, file)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    if private:
        os.chmod(file, 0o600)
