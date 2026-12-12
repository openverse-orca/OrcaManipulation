"""机器人配置数据模型与信号目录。

机器人由纯数据描述（``RobotConfig``），不再每个型号一个 Profile 子类。
``SignalSpec`` 描述一路可采集的数据；内置机器人的默认信号选择与既有布局一致
（OpenLoong：state 30 维 / action 16 维，列名相同）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

# SignalSpec.kind 取值
KIND_JOINT_QPOS = "joint_qpos"
KIND_ACTUATOR_CTRL = "actuator_ctrl"
KIND_SITE_POSE = "site_pose"
KIND_SENSOR = "sensor"
KIND_CONTROLLER_COMMAND = "controller_command"

ROLE_OBSERVATION = "observation"
ROLE_ACTION = "action"

# 默认选择的列顺序：与既有 OpenLoong 数据集的 state / action 顺序一致
_DEFAULT_OBSERVATION = ("arm_joint_qpos", "ee_position", "ee_orientation", "gripper_ctrl")
_DEFAULT_ACTION = ("ee_target_position", "ee_target_orientation", "gripper_ctrl")


@dataclass(frozen=True)
class SignalSpec:
    """一路可采集的数据。

    Attributes:
        id: 配置中引用的短名（如 ``arm_joint_qpos``）。
        title: 界面显示名称。
        key: 落盘键，沿用既有键名以保证与已有数据集兼容。
        kind: 数据来源类型，见模块顶部的 ``KIND_*`` 常量。
        names: 关节 / 执行器 / site / 传感器名列表。
        components: 每个实体的分量名（如 ``["x", "y", "z"]``）。
        columns: 展平后的列名，长度 = ``len(names) * len(components)``。
        unit: 写入 HDF5 attrs 的单位。
        frame: 写入 HDF5 attrs 的参考系。
        source: 写入 HDF5 attrs 的来源说明。
        quat_order: 姿态四元数的分量顺序。
        pose_part: ``site_pose`` 专有，``"pos"`` 或 ``"quat"``。
        range_max: 非 None 时按量程上限把数值归一化到 [0, 1]。
        roles: 可以被选入的角色（``observation`` / ``action``）。控制器命令作为观测时，取的是
            与该观测同一步采集到的最新命令快照（见 ``CollectionRunner``）。
        default_roles: 新建配置时默认选入的角色。
        always_record: 为 True 时始终写入 obs 字典（HDF5 原始键），不受勾选影响，
            但不参与 state / action 向量。
    """

    id: str
    title: str
    key: str
    kind: str
    names: list[str]
    components: list[str]
    columns: list[str]
    unit: str | None = None
    frame: str | None = None
    source: str | None = None
    quat_order: str | None = None
    pose_part: str = ""
    range_max: list[float] | None = None
    roles: tuple[str, ...] = (ROLE_OBSERVATION,)
    default_roles: tuple[str, ...] = ()
    always_record: bool = False

    @property
    def dim(self) -> int:
        return len(self.columns)

    @property
    def is_command(self) -> bool:
        """是否来自控制器命令快照（不在 obs 字典中，读取需要仿真环境）。"""
        return self.kind == KIND_CONTROLLER_COMMAND


@dataclass(frozen=True)
class ArmConfig:
    """一条机械臂。``params`` 是 ``conf/*_conf.py`` 中该臂的配置字典。"""

    side: str
    title: str
    params: dict
    teleop_key: str


@dataclass(frozen=True)
class GripperConfig:
    """一个夹爪。``params`` 是 ``conf/*_conf.py`` 中该夹爪的配置字典。"""

    side: str
    title: str
    params: dict
    teleop_keys: tuple[str, ...]


@dataclass(frozen=True)
class CameraInfo:
    """一路相机。``name`` 是环境中的相机名（如 ``camera_head``）。"""

    name: str
    short: str
    width: int
    height: int


def camera_short_name(name: str) -> str:
    """相机短名：去掉 ``camera_`` 前缀（没有前缀时就是原名）。"""
    return name[len("camera_"):] if name.startswith("camera_") else name


@dataclass(frozen=True)
class RobotConfig:
    """机器人配置（纯数据）。"""
    """机器人配置（纯数据）。"""

    id: str
    title: str
    description: str
    arms: tuple[ArmConfig, ...]
    grippers: tuple[GripperConfig, ...]
    base_body: str
    positions_group: int
    cameras: dict[str, dict] = field(default_factory=dict)
    signals: tuple[SignalSpec, ...] = ()

    @property
    def default_observation(self) -> list[str]:
        return self._defaults(ROLE_OBSERVATION)

    @property
    def default_action(self) -> list[str]:
        return self._defaults(ROLE_ACTION)

    def ordered(self, role: str, ids: list[str]) -> list[str]:
        """把所选信号排成与既有数据集一致的列顺序（关节角 → 末端位姿 → 夹爪）。"""
        preferred = _DEFAULT_OBSERVATION if role == ROLE_OBSERVATION else _DEFAULT_ACTION
        return [i for i in preferred if i in ids] + [i for i in ids if i not in preferred]

    def _defaults(self, role: str) -> list[str]:
        selected = [s.id for s in self.signals if role in s.default_roles and not s.always_record]
        return self.ordered(role, selected)

    def signal(self, signal_id: str) -> SignalSpec:
        """按 id 取信号；未登记抛 KeyError。"""
        for spec in self.signals:
            if spec.id == signal_id:
                return spec
        raise KeyError(f"机器人 {self.id} 没有信号: {signal_id}")

    def filter_cameras(self, short_names: list[str]) -> dict[str, dict]:
        """按相机短名筛选相机配置，保持 ``cameras`` 中的原始顺序。"""
        return {name: props for name, props in self.cameras.items()
                if camera_short_name(name) in short_names}

    @property
    def camera_infos(self) -> list[CameraInfo]:
        infos = []
        for name, props in self.cameras.items():
            infos.append(CameraInfo(name, camera_short_name(name),
                                    int(props.get("width", 0)), int(props.get("height", 0))))
        return infos


def build_signal_catalog(
    arms: tuple[ArmConfig, ...],
    grippers: tuple[GripperConfig, ...],
    base_body: str,
    sensors: tuple[dict, ...] = (),
) -> tuple[SignalSpec, ...]:
    """按同构的机械臂 / 夹爪配置生成信号目录。

    目录顺序即默认数据列顺序。各机械臂 / 夹爪需提供与 ``conf/openloong_conf.py``
    相同结构的 ``params``（关节名、电机名、位置执行器名、末端 site、量程）。
    ``sensors`` 是机器人定义里的传感器列表（``id`` / ``title`` / ``names``），
    每路传感器生成一路只读观测信号，取该传感器的第一个读数。
    """
    joint_names = [n for a in arms for n in a.params["joint_names"]]
    position_names = [n for a in arms for n in a.params["positions_names"]]
    motor_names = [n for a in arms for n in a.params["motors_names"]]
    ee_sites = [a.params["ee_site_name"] for a in arms]
    ee_sides = [a.side for a in arms]
    # 夹爪关节 = 驱动关节（joint_names）+ 连杆随动关节（passive_joint_names，可选）
    gripper_joints = [n for g in grippers
                      for n in [*g.params["joint_names"], *g.params.get("passive_joint_names", [])]]
    gripper_actuators = [n for g in grippers for n in g.params["actuator_names"]]
    gripper_sides = [g.side for g in grippers]
    gripper_max = [float(r[1]) for g in grippers for r in g.params["actuator_ranges"]]

    xyz, wxyz = ["x", "y", "z"], ["x", "y", "z", "w"]

    def pose(part: str, comps: list[str]) -> tuple[list[str], list[str]]:
        names = [f"{side}_pos_{c}" if part == "pos" else f"{side}_quat_{c}" for side in ee_sides for c in comps]
        targets = [f"{side}_target_{part}_{c}" for side in ee_sides for c in comps]
        return names, targets

    pos_cols, target_pos_cols = pose("pos", xyz)
    quat_cols, target_quat_cols = pose("quat", wxyz)

    sensor_specs = tuple(
        SignalSpec(
            f"sensor_{s['id']}", s.get("title") or s["id"], f"sensor/{s['id']}", KIND_SENSOR,
            list(s["names"]), ["value"], list(s["names"]), source="sensor",
            roles=(ROLE_OBSERVATION,),
        )
        for s in sensors
    )

    return (
        SignalSpec(
            "arm_joint_qpos", "关节角", "state/joint/position", KIND_JOINT_QPOS,
            joint_names, ["q"], list(joint_names), unit="rad", source="qpos",
            roles=(ROLE_OBSERVATION,), default_roles=(ROLE_OBSERVATION,),
        ),
        SignalSpec(
            "arm_position_ctrl", "臂位置执行器指令", "/action/joint/position", KIND_ACTUATOR_CTRL,
            position_names, ["q"], list(position_names), unit="rad", source="ctrl",
            roles=(ROLE_OBSERVATION, ROLE_ACTION), always_record=True,
        ),
        SignalSpec(
            "arm_motor_ctrl", "臂电机指令", "/action/joint/motor", KIND_ACTUATOR_CTRL,
            motor_names, ["q"], list(motor_names), unit="N", source="ctrl",
            roles=(ROLE_OBSERVATION, ROLE_ACTION), always_record=True,
        ),
        SignalSpec(
            "gripper_joint_qpos", "夹爪关节角", "/action/effector/position", KIND_JOINT_QPOS,
            gripper_joints, ["q"], list(gripper_joints), source="qpos",
            roles=(ROLE_OBSERVATION,), always_record=True,
        ),
        SignalSpec(
            "gripper_ctrl", "夹爪开合", "/action/effector/motor", KIND_ACTUATOR_CTRL,
            gripper_actuators, ["q"], [f"{s}_gripper" for s in gripper_sides], source="ctrl",
            range_max=gripper_max,
            roles=(ROLE_OBSERVATION, ROLE_ACTION),
            default_roles=(ROLE_OBSERVATION, ROLE_ACTION),
        ),
        SignalSpec(
            "ee_position", "末端位置", "/action/end/position", KIND_SITE_POSE,
            ee_sites, xyz, pos_cols, unit="m", frame=base_body, source="site xpos", pose_part="pos",
            roles=(ROLE_OBSERVATION,), default_roles=(ROLE_OBSERVATION,),
        ),
        SignalSpec(
            "ee_orientation", "末端姿态", "/action/end/orientation", KIND_SITE_POSE,
            ee_sites, wxyz, quat_cols, frame=base_body, source="site xquat", quat_order="xyzw",
            pose_part="quat", roles=(ROLE_OBSERVATION,), default_roles=(ROLE_OBSERVATION,),
        ),
        SignalSpec(
            "ee_target_position", "末端目标位置", "/action/end/target_position", KIND_CONTROLLER_COMMAND,
            ee_sites, xyz, target_pos_cols, unit="m", frame=base_body, source="controller command",
            roles=(ROLE_OBSERVATION, ROLE_ACTION), default_roles=(ROLE_ACTION,),
        ),
        SignalSpec(
            "ee_target_orientation", "末端目标姿态", "/action/end/target_orientation",
            KIND_CONTROLLER_COMMAND,
            ee_sites, wxyz, target_quat_cols, frame=base_body, source="controller command",
            quat_order="xyzw", roles=(ROLE_OBSERVATION, ROLE_ACTION), default_roles=(ROLE_ACTION,),
        ),
    ) + sensor_specs
