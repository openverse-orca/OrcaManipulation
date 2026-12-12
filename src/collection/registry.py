"""机器人 / 模式 / 格式 / 场景四个注册表。

本模块的导入开销很轻：``dataStorage``、``controllers``、``orca_gym`` 都只在
对应工厂函数内部按需导入，因此界面进程可以安全导入本模块。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import yaml

from collection.robot_config import ArmConfig, GripperConfig, RobotConfig, SignalSpec, build_signal_catalog

if TYPE_CHECKING:
    from dataStorage.abstract_data_storage import AbstractDataStorage
    from dataStorage.robot_profile import RobotProfile

PROJECT_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SCENE_DIR = os.path.join(PROJECT_SRC_DIR, "examples", "dataCollection")
# 与 scene.scene_config_util.COLLECT_ONLY_TYPES 一致（此处不导入该模块，避免引入仿真依赖）
_COLLECT_ONLY_TYPES = frozenset({"collect_only", "collection", "manual_record"})
TASK_PICK_AND_PLACE = "pick_and_place"
TASK_COLLECT_ONLY = "collect_only"


# ---------------------------------------------------------------------------
# 描述项
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptionField:
    key: str
    title: str
    type: str                                   # "int" | "str" | "bool" | "choice"
    default: object
    hint: str = ""
    choices: tuple[str, ...] | None = None
    min_value: int | None = None            # 仅 int：合法的最小值（含）
    pattern: str | None = None              # 仅 str：取值必须整串匹配的正则


@dataclass(frozen=True)
class ModeSpec:
    id: str
    title: str
    description: str
    requires_pico: bool
    create_device: Callable[[int], object]         # 端口 → 设备
    setup: Callable[["ModeContext"], None]         # 装配控制器


@dataclass(frozen=True)
class FormatSpec:
    id: str
    title: str
    description: str
    options: tuple[OptionField, ...]
    supports_resume: bool
    show_viewer: bool                            # 是否弹出相机预览窗口
    clears_output_dir: bool                  # 新建数据集前会清空输出目录
    fps_option: str | None                    # 渲染帧率取自哪个选项
    build_storage: Callable[..., "AbstractDataStorage"]
    prepare: Callable[["FormatContext", "AbstractDataStorage"], Callable[[], None] | None]
    """装配格式专有依赖，返回收尾函数（在 ``env.close()`` 之前调用）。"""

    def fill_options(self, options: dict) -> dict:
        merged = {o.key: o.default for o in self.options}
        merged.update(options or {})
        return merged

    def render_fps(self, options: dict) -> int:
        return int(options[self.fps_option]) if self.fps_option else 30

    def option_errors(self, options: dict) -> dict[str, str]:
        """按字段定义检查已填写的选项，返回 ``选项名 → 错误说明``。"""
        fields = {o.key: o for o in self.options}
        errors = {}
        for key, opt in fields.items():
            if key not in options:
                continue
            value = options[key]
            if opt.type == "int":
                valid = isinstance(value, int) and not isinstance(value, bool)
                if valid and opt.min_value is not None:
                    valid = value >= opt.min_value
                expect = f"应为不小于 {opt.min_value} 的整数" if opt.min_value is not None else "应为整数"
            elif opt.type == "bool":
                valid, expect = isinstance(value, bool), "应为 true / false"
            elif opt.type == "choice":
                valid, expect = value in (opt.choices or []), f"应为 {' / '.join(opt.choices or ())}"
            else:
                valid = isinstance(value, str) and value != ""
                expect = "不能为空"
                if valid and opt.pattern:
                    valid, expect = re.fullmatch(opt.pattern, value) is not None, f"需匹配 {opt.pattern}"
            if not valid:
                errors[key] = f"取值 {value!r} 不合法，{expect}"
        for key in options:
            if key not in fields:
                errors[key] = "该格式没有此选项"
        return errors


@dataclass
class SceneInfo:
    id: str
    title: str
    path: str
    task_types: list[str]


@dataclass
class ModeContext:
    """模式装配时可用的对象。"""

    robot: RobotConfig
    manager: object
    env: object


@dataclass
class FormatContext:
    """格式装配时可用的对象。"""

    env: object
    robot_id: str
    cameras_conf: dict
    options: dict


def make_close_callback(close: Callable[[], None]):
    """把收尾函数包装成只实现 ``on_run_end`` 的 episode 回调。"""

    class _Callback:
        def on_run_end(self) -> None:
            close()

    return _Callback()


# ---------------------------------------------------------------------------
# 机器人
# ---------------------------------------------------------------------------


def _robot_from_definition(robot_id: str) -> RobotConfig:
    """从 ``conf/robots/<id>.yaml`` 构造机器人配置（与 ``conf/<id>_conf.py`` 共用同一份数据）。"""
    from conf.robot_loader import load_robot_definition

    d = load_robot_definition(robot_id)
    arms = tuple(
        ArmConfig(side, meta["title"], d[f"{side}_arm"], meta["teleop_key"])
        for side, meta in d["arms"].items()
    )
    grippers = tuple(
        GripperConfig(side, meta["title"], d[f"gripper_{side}"], tuple(meta["teleop_keys"]))
        for side, meta in d["grippers"].items()
    )
    return RobotConfig(
        id=d["id"], title=d["title"], description=d["description"],
        arms=arms, grippers=grippers,
        base_body=d["base_body"], positions_group=d["positions_group"],
        cameras=d["cameras_conf"],
        signals=build_signal_catalog(arms, grippers, d["base_body"], d.get("sensors", ())),
    )


# 平台机器人型号名 → 本地机器人 id。平台按型号名下发工单，与本地登记名不一致的在这里对应
PLATFORM_ROBOT_ALIASES = {
    "openloong_2f85_fix_base": "openloong",
    "openloong_fix_base": "openloong",
}


class RobotRegistry:
    def __init__(self):
        self._factories: dict[str, Callable[[], RobotConfig]] = {
            "openloong": lambda: _robot_from_definition("openloong")}
        self._cache: dict[str, RobotConfig] = {}

    def register(self, factory: Callable[[], RobotConfig]) -> None:
        robot = factory()
        self._cache[robot.id] = robot
        self._factories.pop(robot.id, None)

    def ids(self) -> list[str]:
        return list(self._factories) + [k for k in self._cache if k not in self._factories]

    @staticmethod
    def resolve(robot_id: str) -> str:
        """平台机器人型号名 → 本地机器人 id；没有对应的别名时原样返回。"""
        return PLATFORM_ROBOT_ALIASES.get(robot_id, robot_id)

    def get(self, robot_id: str) -> RobotConfig:
        robot_id = self.resolve(robot_id)
        if robot_id in self._cache:
            return self._cache[robot_id]
        if robot_id not in self._factories:
            raise KeyError(f"未登记的机器人: {robot_id}")
        self._cache[robot_id] = self._factories[robot_id]()
        return self._cache[robot_id]

    def signals(self, robot_id: str) -> list[SignalSpec]:
        return list(self.get(robot_id).signals)

    def cameras(self, robot_id: str):
        return self.get(robot_id).camera_infos


# ---------------------------------------------------------------------------
# 模式
# ---------------------------------------------------------------------------


def _create_pico_device(port: int):
    from orca_gym.devices.pico_joytsick import PicoJoystick

    from devices.abstract_device import PicoJoystickDevice

    return PicoJoystickDevice(PicoJoystick(port=port))


def _setup_pico_teleop(ctx: ModeContext) -> None:
    from orca_gym.devices.pico_joytsick import PicoJoystickKey

    from controllers import controllers

    device = ctx.manager.device
    for g in ctx.robot.grippers:
        controllers.add_gripper_2f85_pico_controller(
            ctx.manager, ctx.env, g.params, ctx.robot.base_body, device, [PicoJoystickKey[k] for k in g.teleop_keys]
        )
    for a in ctx.robot.arms:
        controllers.add_arm_osc_pico_controller(
            ctx.manager, ctx.env, a.params, ctx.robot.base_body, device, PicoJoystickKey[a.teleop_key]
        )
    controllers.add_task_status_pico_controller(ctx.manager, ctx.env, device, ctx.robot.base_body)


class ModeRegistry:
    def __init__(self):
        self._modes: dict[str, ModeSpec] = {}
        self.register(ModeSpec(
            id="teleop", title="Pico 遥操作", description="通过 Pico 头显遥控机器人完成操作",
            requires_pico=True,
            create_device=_create_pico_device, setup=_setup_pico_teleop,
        ))

    def register(self, spec: ModeSpec) -> None:
        self._modes[spec.id] = spec

    def specs(self) -> list[ModeSpec]:
        return list(self._modes.values())

    def get(self, mode_id: str) -> ModeSpec:
        if mode_id not in self._modes:
            raise KeyError(f"未登记的采集模式: {mode_id}")
        return self._modes[mode_id]


# ---------------------------------------------------------------------------
# 存储格式
# ---------------------------------------------------------------------------


def _build_hdf5(profile, output_dir: str, options: dict) -> "AbstractDataStorage":
    from dataStorage.abstract_data_storage import Hdf5DataStorage

    storage = Hdf5DataStorage(
        dataset_path=output_dir, robot_profile=profile, hdf5_path="record/proprio_stats.hdf5"
    )
    storage.set_video_path("video")
    storage.video_fps = options["video_fps"]
    return storage


def _build_lerobot(profile, output_dir: str, options: dict) -> "AbstractDataStorage":
    from dataStorage.lerobot_data_storage import LerobotDataStorage

    return LerobotDataStorage(dataset_path=output_dir, robot_profile=profile)


def _build_robomimic(profile, output_dir: str, options: dict) -> "AbstractDataStorage":
    from dataStorage.robomimic_data_storage import RobomimicDataStorage

    compression = options["image_compression"]
    return RobomimicDataStorage(
        dataset_path=output_dir, robot_profile=profile, hdf5_path=options["hdf5_name"],
        image_compression=None if compression == "none" else compression,
    )


def _build_rlds(profile, output_dir: str, options: dict) -> "AbstractDataStorage":
    from dataStorage.rlds_data_storage import RldsDataStorage

    return RldsDataStorage(dataset_path=output_dir, robot_profile=profile)


def _prepare_robomimic(ctx: FormatContext, storage) -> Callable[[], None]:
    storage.configure_robomimic(env=ctx.env, cameras_conf=ctx.cameras_conf)
    return storage.close


def _prepare_rlds(ctx: FormatContext, storage) -> Callable[[], None]:
    from dataStorage.rlds_data_storage import RldsDatasetWriter

    writer = RldsDatasetWriter.create(
        data_dir=storage.dataset_path,
        dataset_name=ctx.options["dataset_name"],
        cameras_conf=ctx.cameras_conf,
        state_dim=storage.state_dim,
        state_names=storage.state_names,
        action_dim=storage.action_dim,
        action_names=storage.action_names,
        max_pending_episodes=ctx.options["max_pending_episodes"],
        image_encoding=ctx.options["image_encoding"],
    )
    storage.configure_rlds(env=ctx.env, cameras_conf=ctx.cameras_conf, writer=writer, task=ctx.options["task"])
    writer.start()
    return writer.close


def open_lerobot_batch(ctx: FormatContext, storage, root: str):
    """在 ``root`` 处新建（或恢复）一个 LeRobot 数据集、注入存储层，返回数据集 writer。

    平台工单运行时每批数据写到一个全新的数据集目录，用它轮换到下一个目录。
    """
    from dataStorage.lerobot_data_storage import LeRobotDatasetWriter

    writer = LeRobotDatasetWriter.create(
        repo_id=ctx.options["repo_id"],
        root=root,
        fps=ctx.options["fps"],
        cameras_conf=ctx.cameras_conf,
        state_dim=storage.state_dim,
        state_names=storage.state_names,
        action_dim=storage.action_dim,
        action_names=storage.action_names,
        resume=ctx.options["resume"],
        robot_type=ctx.robot_id,
    )
    storage.configure_lerobot(env=ctx.env, cameras_conf=ctx.cameras_conf, writer=writer, task=ctx.options["task"])
    writer.__enter__()
    return writer


def _prepare_lerobot(ctx: FormatContext, storage) -> Callable[[], None]:
    writer = open_lerobot_batch(ctx, storage, storage.dataset_path)
    return lambda: writer.__exit__(None, None, None)


def _no_prepare(ctx: FormatContext, storage) -> None:
    return None


class FormatRegistry:
    def __init__(self):
        self._formats: dict[str, FormatSpec] = {}
        specs = (
            FormatSpec(
                id="hdf5", title="HDF5", description="每集一个目录（数值 + 视频），可用 h5py 直接读取",
                options=(OptionField("video_fps", "采集帧率", "int", 30, "视频按该帧率采集并写入", None, 1),),
                supports_resume=True, show_viewer=True, fps_option="video_fps",
                clears_output_dir=False,
                build_storage=_build_hdf5, prepare=_no_prepare,
            ),
            FormatSpec(
                id="lerobot", title="LeRobot", description="LeRobot v3.0 数据集（parquet + 视频）",
                options=(
                    OptionField("repo_id", "数据集标识", "str", "local/manipulation",
                                None, None, None, r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*"),
                    OptionField("fps", "采集帧率", "int", 30, "每秒采集的帧数", None, 1),
                    OptionField("task", "任务描述", "str", "robot arm manipulation"),
                    OptionField("resume", "追加到已有数据集", "bool", False),
                ),
                supports_resume=True, show_viewer=False, fps_option="fps",
                clears_output_dir=True,
                build_storage=_build_lerobot, prepare=_prepare_lerobot,
            ),
            FormatSpec(
                id="robomimic", title="Robomimic", description="单个 HDF5 文件，每集一个 demo 组",
                options=(
                    OptionField("hdf5_name", "主文件名", "str", "demo.hdf5"),
                    OptionField("fps", "采集帧率", "int", 50, "每秒采集的帧数", None, 1),
                    OptionField("image_compression", "图像压缩", "choice", "gzip", None, ("gzip", "lzf", "none")),
                ),
                supports_resume=True, show_viewer=False, fps_option="fps", clears_output_dir=False,
                build_storage=_build_robomimic, prepare=_prepare_robomimic,
            ),
            FormatSpec(
                id="rlds", title="RLDS", description="TensorFlow Datasets 格式；仅在正常结束采集后数据才完整",
                options=(
                    OptionField("dataset_name", "数据集名称", "str", "orca_manipulation", None, None, None,
                                r"[a-z][a-z0-9_]*"),
                    OptionField("fps", "采集帧率", "int", 30, "每秒采集的帧数", None, 1),
                    OptionField("task", "任务描述", "str", "robot arm manipulation"),
                    OptionField("max_pending_episodes", "待写集上限", "int", 1, None, None, 1),
                    OptionField("image_encoding", "图像编码", "choice", "png", None, ("png", "jpeg")),
                ),
                supports_resume=False, show_viewer=False, fps_option="fps", clears_output_dir=False,
                build_storage=_build_rlds, prepare=_prepare_rlds,
            ),
        )
        for spec in specs:
            self._formats[spec.id] = spec

    def register(self, spec: FormatSpec) -> None:
        self._formats[spec.id] = spec

    def specs(self) -> list[FormatSpec]:
        return list(self._formats.values())

    def get(self, format_id: str) -> FormatSpec:
        if format_id not in self._formats:
            raise KeyError(f"未登记的存储格式: {format_id}")
        return self._formats[format_id]

    def build(self, format_id: str, profile: "RobotProfile", output_dir: str, options: dict) -> "AbstractDataStorage":
        spec = self.get(format_id)
        return spec.build_storage(profile, output_dir, spec.fill_options(options))


# ---------------------------------------------------------------------------
# 场景
# ---------------------------------------------------------------------------


class SceneRegistry:
    def __init__(self, scene_dir: str = DEFAULT_SCENE_DIR):
        self._scene_dir = scene_dir

    def _path(self, scene_id: str) -> str:
        path = os.path.normpath(os.path.join(self._scene_dir, scene_id))
        if os.path.commonpath([path, os.path.abspath(self._scene_dir)]) != os.path.abspath(self._scene_dir):
            raise KeyError(f"场景不在场景目录内: {scene_id}")
        return path

    def scenes(self) -> list[SceneInfo]:
        infos: list[SceneInfo] = []
        if not os.path.isdir(self._scene_dir):
            return infos
        for file_name in sorted(os.listdir(self._scene_dir)):
            if not file_name.lower().endswith((".yaml", ".yml")):
                continue
            try:
                data = self.load(file_name)
            except (OSError, yaml.YAMLError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            infos.append(SceneInfo(
                id=file_name, title=str(data.get("level_name") or os.path.splitext(file_name)[0]),
                path=self._path(file_name), task_types=self._task_types(data),
            ))
        return infos

    @staticmethod
    def _task_types(data: dict) -> list[str]:
        if not data.get("task") or data.get("type") in _COLLECT_ONLY_TYPES:
            return [TASK_COLLECT_ONLY]
        return [TASK_PICK_AND_PLACE, TASK_COLLECT_ONLY]

    def tasks(self, scene_id: str) -> list[str]:
        return self._task_types(self.load(scene_id))

    def load(self, scene_id: str) -> dict:
        with open(self._path(scene_id), "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}


def default_registries(scene_dir: str | None = None):
    """返回（机器人、模式、格式、场景）四个注册表的默认实例。"""
    return RobotRegistry(), ModeRegistry(), FormatRegistry(), SceneRegistry(scene_dir or DEFAULT_SCENE_DIR)
