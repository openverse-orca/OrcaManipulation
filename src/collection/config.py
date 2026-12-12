"""采集配置模型、YAML 读写与校验。一个配置 = 一个 YAML 文件。"""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from collection.registry import FormatRegistry, ModeRegistry, RobotRegistry, SceneRegistry

CONFIG_VERSION = 1
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")
DEFAULT_BATCH_SIZE = 20
# 本地存储格式 → 数据平台的数据格式名（工单 upload.formats 中使用的名字）
SERVER_FORMATS = {"hdf5": "HDF5", "robomimic": "HDF5", "lerobot": "LEROBOT", "rlds": "RLDS"}


def is_valid_name(name: str) -> bool:
    """配置名称即文件名：字母、数字、下划线、连字符，且以字母或数字开头。"""
    return bool(_NAME_PATTERN.fullmatch(name or ""))


class ConfigError(ValueError):
    """配置文件缺失或结构不合法。"""


@dataclass
class ValidationError:
    field: str
    message: str
    hint: str = ""


@dataclass
class SignalSelection:
    observation: list[str] = field(default_factory=list)
    action: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)


@dataclass
class StorageConfig:
    format: str = "hdf5"
    output_dir: str = ""
    options: dict = field(default_factory=dict)


@dataclass
class EpisodeConfig:
    target_success: int = 50


@dataclass
class SceneConfig:
    config: str = ""                  # SceneRegistry 中的场景 id（YAML 文件名）
    task: str = "collect_only"        # 该场景支持的任务类型


@dataclass
class PlatformConfig:
    """绑定到数据平台工单的配置：采集时把数据分批上传到平台。"""
    task_id: int                      # 平台工单的采集任务 ID
    format: str                       # 服务端数据格式名，见 ``SERVER_FORMATS``
    batch_size: int = DEFAULT_BATCH_SIZE   # 每批包含的集数
    credential_id: str = ""                # 采集端保存的设备凭证 id，运行时按它读取服务器地址与凭证


@dataclass
class CollectionConfig:
    name: str
    robot: str = "openloong"
    mode: str = "teleop"
    signals: SignalSelection = field(default_factory=SignalSelection)
    storage: StorageConfig = field(default_factory=StorageConfig)
    episodes: EpisodeConfig = field(default_factory=EpisodeConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    frame_skip: int = 20
    time_step: float = 0.001
    orcagym_addr: str = "localhost:50051"
    pico_port: int = 8001
    mjc_agent_prefix: str | None = None
    created_at: str = ""
    updated_at: str = ""
    version: int = CONFIG_VERSION
    # 绑定平台工单时存在；不带 platform 的 YAML 行为与之前完全一致
    platform: PlatformConfig | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["mjc_agent_prefix"] = self.mjc_agent_prefix or ""
        if self.platform is None:
            # 未绑定平台工单时不输出 platform 键，保持既有 YAML 内容不变
            data.pop("platform")
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "CollectionConfig":
        def section(key: str, ctor) -> object:
            raw = data.get(key, {})
            if not isinstance(raw, dict):
                raise ConfigError(f"{key} 应为映射，实际为 {type(raw).__name__}")
            return ctor(**raw)

        known = set(cls.__dataclass_fields__)
        unknown = [k for k in data if k not in known]
        if unknown:
            raise ConfigError(f"配置中有无法识别的字段: {unknown}")
        raw_platform = data.get("platform")
        if raw_platform is not None and not isinstance(raw_platform, dict):
            raise ConfigError(f"platform 应为映射，实际为 {type(raw_platform).__name__}")
        try:
            return cls(
                name=data["name"],
                robot=data.get("robot", "openloong"),
                mode=data.get("mode", "teleop"),
                signals=section("signals", SignalSelection),
                storage=section("storage", StorageConfig),
                episodes=section("episodes", EpisodeConfig),
                scene=section("scene", SceneConfig),
                frame_skip=data.get("frame_skip", 20),
                time_step=data.get("time_step", 0.001),
                orcagym_addr=data.get("orcagym_addr", "localhost:50051"),
                pico_port=data.get("pico_port", 8001),
                mjc_agent_prefix=data.get("mjc_agent_prefix") or None,
                created_at=data.get("created_at", ""),
                updated_at=data.get("updated_at", ""),
                platform=section("platform", PlatformConfig) if raw_platform is not None else None,
            )
        except KeyError as e:
            raise ConfigError(f"配置缺少必需字段 {e}") from e
        except TypeError as e:
            raise ConfigError(f"配置字段无法解析: {e}") from e


def dump_config(config: CollectionConfig) -> str:
    """把配置导出为 YAML 文本（不写入文件）。"""
    return yaml.safe_dump(config.to_dict(), allow_unicode=True, sort_keys=False)


def parse_config(text: str) -> CollectionConfig:
    """从 YAML 文本解析配置，用于不落盘、只在内存中传递的配置。"""
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"配置无法解析: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError("配置顶层应为映射")
    return CollectionConfig.from_dict(data)


def load_config(path: str) -> CollectionConfig:
    if not os.path.isfile(path):
        raise ConfigError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        return parse_config(text)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from e


def save_config(config: CollectionConfig, path: str) -> None:
    """原子写入：先写同目录临时文件，再替换目标文件。"""
    now = datetime.now().isoformat(timespec="seconds")
    config.updated_at = now
    if not config.created_at:
        config.created_at = now
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".collection-", suffix=".yaml.tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(dump_config(config))
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _validate_fields(config, robots, modes, formats, scenes) -> list[ValidationError]:
    errors: list[ValidationError] = []
    if not is_valid_name(config.name):
        errors.append(ValidationError("name", "配置名称不能为空，且只能包含字母、数字、下划线和连字符"))
    if config.robot not in robots.ids():
        errors.append(ValidationError("robot", f"未登记的机器人: {config.robot}",
                                      f"可选: {', '.join(robots.ids())}"))
    else:
        catalog = {s.id: s for s in robots.signals(config.robot)}
        for role, ids in (("observation", config.signals.observation), ("action", config.signals.action)):
            for i, sid in enumerate(ids):
                spec = catalog.get(sid)
                if spec is None:
                    errors.append(ValidationError(f"signals.{role}[{i}]", f"机器人没有信号: {sid}"))
                elif role not in spec.roles:
                    errors.append(ValidationError(f"signals.{role}[{i}]", f"信号 {sid} 不能用于 {role}"))
                elif ids.index(sid) != i:
                    errors.append(ValidationError(f"signals.{role}[{i}]", f"信号 {sid} 重复"))
            if not ids:
                errors.append(ValidationError(f"signals.{role}", f"至少选择一路{role}信号"))
        cameras = {c.short for c in robots.cameras(config.robot)}
        unknown = [c for c in config.signals.cameras if c not in cameras]
        if unknown:
            errors.append(ValidationError("signals.cameras", f"机器人没有相机: {unknown}"))
        if not config.signals.cameras:
            errors.append(ValidationError("signals.cameras", "至少选择一路相机"))

    if config.mode not in [m.id for m in modes.specs()]:
        errors.append(ValidationError("mode", f"未登记的采集模式: {config.mode}"))
    if config.storage.format not in [f.id for f in formats.specs()]:
        errors.append(ValidationError("storage.format", f"未登记的存储格式: {config.storage.format}"))
    else:
        spec = formats.get(config.storage.format)
        for key, message in spec.option_errors(config.storage.options).items():
            errors.append(ValidationError(f"storage.options.{key}", message))
        # 平台工单运行时 LeRobot 每批写入全新的子目录，不会清空输出目录本身
        if spec.clears_output_dir and config.platform is None \
                and isinstance(config.storage.output_dir, str) \
                and _is_foreign_dir(config.storage.output_dir):
            errors.append(ValidationError(
                "storage.output_dir",
                f"目录 {config.storage.output_dir} 不是 {spec.title} 数据集且不为空，运行时会清空其中的内容",
                "换一个空目录或新建目录；要接着已有数据集采集，请选择带 meta/info.json 的数据集目录"))

    if not isinstance(config.storage.output_dir, str) or not config.storage.output_dir:
        errors.append(ValidationError("storage.output_dir", "请选择输出目录"))
    elif config.platform is not None and not os.path.isabs(os.path.expanduser(config.storage.output_dir)):
        # 平台工单的运行参数里输出根目录可以留空：相对路径会把数据写进采集进程的工作目录
        errors.append(ValidationError("storage.output_dir", "输出目录请填写完整路径，例如 /data/collect 或 D:\\data\\collect"))

    target = config.episodes.target_success
    if not _is_count(target):
        errors.append(ValidationError("episodes.target_success", "采集数量应为 0 或正整数", "0 表示手动停止"))
    if config.scene.config not in [s.id for s in scenes.scenes()]:
        errors.append(ValidationError("scene.config", f"未登记的场景: {config.scene.config}"))
    elif config.scene.task not in scenes.tasks(config.scene.config):
        errors.append(ValidationError("scene.task", f"场景 {config.scene.config} 不支持任务 {config.scene.task}",
                                      f"可选: {', '.join(scenes.tasks(config.scene.config))}"))
    if not _is_count(config.frame_skip):
        errors.append(ValidationError("frame_skip", "必须为正整数"))
    if isinstance(config.time_step, bool) or not isinstance(config.time_step, (int, float)) \
            or config.time_step <= 0:
        errors.append(ValidationError("time_step", "必须为正数"))
    if not _is_count(config.pico_port) or config.pico_port >= 65536:
        errors.append(ValidationError("pico_port", "端口必须是 1–65535 之间的整数"))
    platform = config.platform
    if platform is not None:
        if not _is_positive(platform.task_id):
            errors.append(ValidationError("platform.task_id", "平台工单 ID 必须是正整数"))
        if not _is_positive(platform.batch_size):
            errors.append(ValidationError("platform.batch_size", "批次大小必须是正整数"))
        expected = SERVER_FORMATS.get(config.storage.format)
        if platform.format != expected:
            errors.append(ValidationError(
                "platform.format",
                f"存储格式 {config.storage.format} 对应的服务端格式应为 {expected}，实际为 {platform.format}"))
        if not platform.credential_id:
            errors.append(ValidationError("platform.credential_id", "未指定设备凭证"))
    return errors


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_foreign_dir(path: str) -> bool:
    """目录存在、不为空，且不是数据集目录（没有 ``meta/info.json``）。"""
    expanded = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(expanded) or os.path.isfile(os.path.join(expanded, "meta", "info.json")):
        return False
    return any(os.scandir(expanded))


def validate(config: CollectionConfig,
             robots: "RobotRegistry", modes: "ModeRegistry",
             formats: "FormatRegistry", scenes: "SceneRegistry") -> list[ValidationError]:
    """返回全部校验错误；空列表表示通过。"""
    try:
        return _validate_fields(config, robots, modes, formats, scenes)
    except (AttributeError, TypeError) as e:
        return [ValidationError("", f"配置结构不完整: {e}")]
