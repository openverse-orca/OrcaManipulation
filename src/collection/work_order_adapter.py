"""平台工单 → 本地采集配置（YAML）的适配。

工单只描述平台侧的要求（机器人型号、要采集的信号与相机、数量、允许上传的格式）；
运行参数（场景、OrcaGym 地址、Pico 端口、输出根目录、批次大小、首选存储格式）取自该工单
自己的运行参数（``OrderSettings``），设备凭证以 id 记入配置。适配结果是一份普通的 ``CollectionConfig``，之后的校验、启动前检查、运行流程
与手动创建的配置完全相同。

平台按部件名（关节、执行器、site、传感器）列出要采集的信号，按名字归入本地信号
（见 ``resolve_signals``）；相机名对应本地相机短名。本地不认识的名字原样保留在配置里，
由 ``validate`` 作为校验错误报出来，不会被悄悄丢掉。
"""
from __future__ import annotations

import os
from datetime import datetime

from collection.config import (
    SERVER_FORMATS,
    CollectionConfig,
    EpisodeConfig,
    PlatformConfig,
    SceneConfig,
    SignalSelection,
    StorageConfig,
)
from collection.device_api import WorkOrder
from collection.platform_settings import OrderSettings
from collection.robot_config import camera_short_name


class WorkOrderError(ValueError):
    """工单无法转换成本地采集配置（型号未登记、格式不允许等）。"""


def _names(section: dict, key: str) -> list[str]:
    values = section.get(key) or []
    return [v for v in values if isinstance(v, str) and v] if isinstance(values, list) else []


def observation_names(order: WorkOrder) -> list[str]:
    """观测信号：``state.jointNames`` + ``state.siteNames`` + ``sensor.sensorNames``，按顺序去重。"""
    config = order.data_config
    state = config.get("state") if isinstance(config.get("state"), dict) else {}
    sensor = config.get("sensor") if isinstance(config.get("sensor"), dict) else {}
    names: list[str] = []
    for group in (_names(state, "jointNames"), _names(state, "siteNames"), _names(sensor, "sensorNames")):
        for name in group:
            if name not in names:
                names.append(name)
    return names


def action_names(order: WorkOrder) -> list[str]:
    """动作信号：``dataConfig.action.actuatorNames``。"""
    config = order.data_config
    action = config.get("action") if isinstance(config.get("action"), dict) else {}
    return _names(action, "actuatorNames")


def resolve_signals(robots, robot_id: str, role: str, names: list[str]) -> list[str]:
    """平台型号里的部件名 → 本地信号 id。

    平台按部件（关节、执行器、site、传感器）逐个列出要采集的项；本地信号是通道级
    （如 ``arm_joint_qpos`` 一路信号包含全部臂关节），所以按部件名找到所属信号，
    再排成与既有数据集一致的列顺序。控制器命令信号（末端目标位姿）不是部件的采集项，不参与映射。
    本地任何信号都不包含的部件名，以及所属信号不具备该角色的部件名，都原样保留在列表里，
    由 ``validate`` 作为校验错误报出来，不会被悄悄丢掉。
    """
    specs = [spec for spec in robots.signals(robot_id) if not spec.is_command]
    ids = [spec.id for spec in specs if role in spec.roles and any(n in spec.names for n in names)]
    # 只把「属于具备该角色的信号」的部件名当作已识别；角色不符的部件（如列在动作项下的关节名）
    # 同样进入 unknown，由 validate 报出来
    known = {n for spec in specs if role in spec.roles for n in spec.names}
    unknown = [n for n in names if n not in known]
    return robots.get(robot_id).ordered(role, ids) + unknown


def camera_names(order: WorkOrder) -> list[str]:
    """相机：``camera.cameraNames`` 转成本地相机短名（去掉 ``camera_`` 前缀）。"""
    return [camera_short_name(name) for name in order.camera_names if name]


def remaining_count(order: WorkOrder) -> int:
    """还需采集的集数：``max(0, trajectoryCount - trajectoryReadyCount)``。

    平台没有设置采集数量（``trajectoryCount`` 为空）时返回 0，即手动停止。
    """
    if order.trajectory_count is None:
        return 0
    return max(0, order.trajectory_count - order.trajectory_ready_count)


def allowed_formats(order: WorkOrder) -> list[str]:
    return [str(f) for f in order.upload.get("formats") or []]


# 每种服务端格式对应的默认本地格式（按优先级）
DEFAULT_LOCAL_FORMATS = ("hdf5", "lerobot", "rlds")


def resolve_format(order: WorkOrder, preferred: str) -> str:
    """与工单允许上传的格式保持一致的本地存储格式 id。

    工单的首选格式仍在工单允许范围内时沿用；否则换成允许格式对应的默认本地格式
    （任务指定了数据格式时，工单只允许这一种格式，采集端随之与任务保持一致）。
    """
    allowed = allowed_formats(order)
    if SERVER_FORMATS.get(preferred) in allowed:
        return preferred
    for local_format in DEFAULT_LOCAL_FORMATS:
        if SERVER_FORMATS[local_format] in allowed:
            return local_format
    raise WorkOrderError(f"工单允许上传的格式（{', '.join(allowed) or '无'}）本机均不支持，无法开始采集")


def platform_hints(order: WorkOrder) -> tuple[str, str]:
    """平台填写的场景名与任务类型：仅作为提示，采集端手动选择对应的场景与任务配置。"""
    config = order.data_config if isinstance(order.data_config, dict) else {}
    return (str(config.get("scene") or ""), str(config.get("taskType") or ""))


def suggest_scene(order: WorkOrder, scenes) -> tuple[str, str]:
    """按平台填写的场景名和任务类型预选本地场景：场景 id 或标题与平台场景名一致时选中该场景，
    该场景下有与平台任务类型同名的任务时一并选中；对不上时对应项为空串，由采集端手动选择。
    """
    scene_hint, task_hint = platform_hints(order)
    for scene in scenes.scenes():
        if scene_hint and scene_hint in (scene.id, scene.title):
            tasks = [task for task in scenes.tasks(scene.id) if task == task_hint]
            return scene.id, tasks[0] if tasks else ""
    return "", ""


def build_config(order: WorkOrder, credential_id: str, run: OrderSettings, robots,
                 now: datetime | None = None) -> CollectionConfig:
    """把工单、设备凭证和该工单的运行参数转换成本地采集配置。

    ``credential_id`` 是采集端保存的设备凭证 id；采集子进程运行时按它读取服务器地址与凭证。

    Raises:
        WorkOrderError: 工单指定的机器人型号本地未登记，或工单允许上传的格式本机均不支持。
    """
    model_name = str(order.robot_model.get("name") or "") if order.robot_model else ""
    robot_id = robots.resolve(model_name)     # 平台型号名（如 openloong_2f85_fix_base）→ 本地机器人 id
    if robot_id not in robots.ids():
        raise WorkOrderError(f"工单指定的机器人型号“{robot_id or '未指定'}”在本机未登记")
    storage_format = resolve_format(order, run.format)
    server_format = SERVER_FORMATS[storage_format]

    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    name = f"wo_{order.task_id}_{stamp}"
    return CollectionConfig(
        name=name,
        robot=robot_id,
        mode=run.mode,
        signals=SignalSelection(
            observation=resolve_signals(robots, robot_id, "observation", observation_names(order)),
            action=resolve_signals(robots, robot_id, "action", action_names(order)),
            cameras=camera_names(order),
        ),
        storage=StorageConfig(format=storage_format, output_dir=os.path.join(run.output_root, name)),
        episodes=EpisodeConfig(target_success=remaining_count(order)),
        scene=SceneConfig(config=run.scene_config, task=run.scene_task),
        orcagym_addr=run.orcagym_addr,
        pico_port=run.pico_port,
        platform=PlatformConfig(task_id=order.task_id, format=server_format, batch_size=run.batch_size,
                                credential_id=credential_id),
    )
