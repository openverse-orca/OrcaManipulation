"""创建采集配置的六步：机器人 → 采集数据 → 存储格式与目录 → 数量 → 模式 → 场景与任务。"""
from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QLineEdit, QSpinBox, QVBoxLayout, QWidget

from collection.config import ValidationError
from collection.registry import FormatRegistry, ModeRegistry, RobotRegistry, SceneRegistry
from collection_ui.pages.wizard.wizard_frame import WizardStep, step_page
from collection_ui.widgets.displays import SignalCheckTree
from collection_ui.widgets.pickers import CardItem, CardPicker, PathPicker


def build_option_form(fields: list, on_change=None) -> tuple[QWidget, object, dict]:
    """按格式声明的选项字段生成表单，返回（表单控件, 取值函数, 各字段的设置函数）。

    ``OptionField.type`` 支持 int / str / bool / choice；任一字段变化时调用 ``on_change``。
    """
    form = QFormLayout()
    form.setContentsMargins(0, 0, 0, 0)
    form.setSpacing(8)
    getters: dict = {}
    setters: dict = {}

    for field in fields:
        if field.type == "int":
            widget = QSpinBox()
            widget.setRange(1, 100000)
            widget.setValue(int(field.default))
            signal, getter, setter = (widget.valueChanged, lambda w=widget: w.value(),
                                      lambda value, w=widget: w.setValue(int(value)))
        elif field.type == "bool":
            widget = QComboBox()
            widget.addItem("否", False)
            widget.addItem("是", True)
            widget.setCurrentIndex(1 if field.default else 0)
            signal, getter, setter = (widget.currentIndexChanged, lambda w=widget: w.currentData(),
                                      lambda value, w=widget: w.setCurrentIndex(1 if value else 0))
        elif field.type == "choice":
            widget = QComboBox()
            widget.addItems(list(field.choices or ()))
            widget.setCurrentText(str(field.default))
            signal, getter, setter = (widget.currentIndexChanged, lambda w=widget: w.currentText(),
                                      lambda value, w=widget: w.setCurrentText(str(value)))
        else:
            widget = QLineEdit(str(field.default))
            signal, getter, setter = (widget.textChanged, lambda w=widget: w.text().strip(),
                                      lambda value, w=widget: w.setText(str(value)))
        if field.type != "str":
            widget.setMaximumWidth(280)       # 数值 / 下拉框保持自然宽度，不被表单拉伸到整行
        form.addRow(field.title, widget)
        if field.hint:
            hint = QLabel(field.hint)
            hint.setObjectName("Hint")
            form.addRow("", hint)
        if on_change:
            signal.connect(on_change)
        getters[field.key] = getter
        setters[field.key] = setter

    host = QWidget()
    host.setLayout(form)
    return host, (lambda: {key: getter() for key, getter in getters.items()}), setters


def _host(layout) -> QWidget:
    host = QWidget()
    host.setLayout(layout)
    return host


class WizardState:
    """向导各步共享的选择结果。"""

    def __init__(self):
        self.robot = ""
        self.signals: dict = {}
        self.format = ""
        self.output_dir = ""
        self.options: dict = {}
        self.target_success = 50
        self.mode = ""
        self.scene = ""
        self.task = ""


class RobotStep(WizardStep):
    def __init__(self, state: WizardState, robots: RobotRegistry):
        super().__init__()
        self.state, self.robots = state, robots
        self._picker = CardPicker(columns=3)
        self._widget = step_page("选择机器人", "第一版只适配 OpenLoong；其他型号接入后出现在这里。", self._picker)
        self._picker.set_items([
            CardItem(robot_id, self.robots.get(robot_id).title, self.robots.get(robot_id).description)
            for robot_id in self.robots.ids()
        ])
        self._picker.selection_changed.connect(self._picked)

    def title(self) -> str:
        return "选择机器人"

    def widget(self) -> QWidget:
        return self._widget

    def on_enter(self) -> None:
        if self._picker.selected() != self.state.robot:
            self._picker.set_selected(self.state.robot)

    def _picked(self, robot_id: str) -> None:
        self.state.robot = robot_id
        self.changed.emit()

    def validate(self) -> list:
        return [] if self.state.robot else [ValidationError("robot", "请选择一个机器人")]


class SignalsStep(WizardStep):
    def __init__(self, state: WizardState, robots: RobotRegistry):
        super().__init__()
        self.state, self.robots = state, robots
        self._catalog_robot = ""
        self._tree = SignalCheckTree()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self._tree)
        hint = QLabel("观测数据写入 state，动作数据写入 action；标为“固定”的行始终写入原始数据。")
        hint.setObjectName("Hint")
        layout.addWidget(hint)
        self._widget = step_page("选择采集的数据", "数据来自机器人的 actuator、joint、site、sensor。", _host(layout))
        self._tree.selection_changed.connect(self._changed)

    def title(self) -> str:
        return "选择采集的数据"

    def widget(self) -> QWidget:
        return self._widget

    def on_enter(self) -> None:
        robot_id = self.state.robot
        if not robot_id:
            return
        robot = self.robots.get(robot_id)
        wanted = dict(self.state.signals)
        cameras = self.robots.cameras(robot_id)
        defaults = {
            "observation": robot.default_observation,
            "action": robot.default_action,
            "cameras": [camera.short for camera in cameras],
        }
        if self._catalog_robot != robot_id:
            self._tree.set_catalog(robot.signals, cameras, defaults)
            self._catalog_robot = robot_id
        # 选择不完整（新建配置或切换了机器人）时沿用默认选择
        complete = all(wanted.get(role) for role in ("observation", "action", "cameras"))
        self._tree.set_selection(wanted if complete else defaults)

    def _changed(self, selection: dict) -> None:
        self.state.signals = dict(selection)
        self.changed.emit()

    def validate(self) -> list:
        selected = self.state.signals
        errors = []
        if not selected.get("observation"):
            errors.append(ValidationError("signals.observation", "请至少勾选一路观测数据"))
        if not selected.get("action"):
            errors.append(ValidationError("signals.action", "请至少勾选一路动作数据"))
        if not selected.get("cameras"):
            errors.append(ValidationError("signals.cameras", "请至少勾选一路相机"))
        return errors


class StorageStep(WizardStep):
    def __init__(self, state: WizardState, formats: FormatRegistry):
        super().__init__()
        self.state, self.formats = state, formats
        self._picker = CardPicker(columns=2)
        self._path = PathPicker("dir")
        self._form_host = QWidget()
        self._form_layout = QVBoxLayout()
        self._form_layout.setContentsMargins(0, 0, 0, 0)
        self._form_host.setLayout(self._form_layout)
        self._values = lambda: {}
        self._populating = False                   # 回填选项表单期间，不把尚未填完的表单写回 state
        options_title = QLabel("格式选项")
        options_title.setObjectName("SectionTitle")
        output_title = QLabel("输出目录")
        output_title.setObjectName("SectionTitle")
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(self._picker)
        layout.addWidget(output_title)
        layout.addWidget(self._path)
        layout.addWidget(options_title)
        layout.addWidget(self._form_host)
        layout.addStretch(1)
        self._widget = step_page("选择存储格式与输出目录", "每种格式的专属选项由格式自身声明。", _host(layout))
        self._picker.set_items([
            CardItem(spec.id, spec.title, spec.description) for spec in self.formats.specs()
        ])
        self._picker.selection_changed.connect(self._picked)
        self._path.path_changed.connect(self._path_changed)

    def title(self) -> str:
        return "存储格式与输出目录"

    def widget(self) -> QWidget:
        return self._widget

    def on_enter(self) -> None:
        if self._picker.selected() != self.state.format:
            self._picker.set_selected(self.state.format)    # 触发 _picked，按新格式重建选项表单
        else:
            self._populate_form()                            # 格式未变也重建：清掉上一次编辑留下的取值
        if self._path.path() != self.state.output_dir:
            self._path.set_path(self.state.output_dir)

    def _picked(self, format_id: str) -> None:
        self.state.format = format_id
        self._populate_form()

    def _populate_form(self) -> None:
        """按 ``state.format`` 重建选项表单，用 ``state.options`` 的快照回填，再写回完整的取值。

        每次进入该步都重建：否则上一次编辑的配置留在表单里的取值会覆盖当前配置。
        """
        saved = dict(self.state.options)
        while self._form_layout.count():
            old = self._form_layout.takeAt(0).widget()
            if old:
                old.deleteLater()
        if self.state.format:
            spec = self.formats.get(self.state.format)
            widget, self._values, setters = build_option_form(spec.options, self._options_changed)
            self._form_layout.addWidget(widget)
            self._populating = True
            try:
                for key, setter in setters.items():
                    if key in saved:
                        setter(saved[key])
            finally:
                self._populating = False
            self.state.options = self._values()
        self.changed.emit()

    def _options_changed(self) -> None:
        if self._populating:
            return
        self.state.options = self._values()
        self.changed.emit()

    def _path_changed(self, path: str) -> None:
        self.state.output_dir = path
        self.changed.emit()

    def validate(self) -> list:
        errors = []
        if not self.state.format:
            errors.append(ValidationError("storage.format", "请选择一种存储格式"))
        if not self.state.output_dir:
            errors.append(ValidationError("storage.output_dir", "请选择输出目录"))
        return errors


class EpisodesStep(WizardStep):
    def __init__(self, state: WizardState):
        super().__init__()
        self.state = state
        self._spin = QSpinBox()
        self._spin.setRange(0, 1_000_000)
        self._spin.setValue(state.target_success)
        self._spin.setSpecialValueText("手动停止")
        self._spin.setMinimumWidth(240)
        self._spin.setMaximumWidth(280)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("任务成功的集数达到", self._spin)
        hint = QLabel("只统计任务成功的集数，达到后自动停止；设为 0 表示手动停止。")
        hint.setObjectName("Hint")
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addStretch(1)
        self._widget = step_page("设置采集数量", "失败的集会被丢弃，不计入数量。", _host(layout))
        self._spin.valueChanged.connect(self._changed)

    def title(self) -> str:
        return "设置采集数量"

    def widget(self) -> QWidget:
        return self._widget

    def on_enter(self) -> None:
        self._spin.setValue(self.state.target_success)

    def _changed(self, value: int) -> None:
        self.state.target_success = value
        self.changed.emit()


class ModeStep(WizardStep):
    def __init__(self, state: WizardState, modes: ModeRegistry):
        super().__init__()
        self.state, self.modes = state, modes
        self._picker = CardPicker(columns=2)
        self._widget = step_page("选择模式", "第一版只支持 Pico 遥操作；启动前会检查头显连接。", self._picker)
        self._picker.set_items([CardItem(spec.id, spec.title, spec.description) for spec in self.modes.specs()])
        self._picker.selection_changed.connect(self._picked)

    def title(self) -> str:
        return "选择模式"

    def widget(self) -> QWidget:
        return self._widget

    def on_enter(self) -> None:
        if self._picker.selected() != self.state.mode:
            self._picker.set_selected(self.state.mode)

    def _picked(self, mode_id: str) -> None:
        self.state.mode = mode_id
        self.changed.emit()

    def validate(self) -> list:
        return [] if self.state.mode else [ValidationError("mode", "请选择一种采集模式")]


class SceneStep(WizardStep):
    def __init__(self, state: WizardState, scenes: SceneRegistry):
        super().__init__()
        self.state, self.scenes = state, scenes
        self._scene = QComboBox()
        self._task = QComboBox()
        self._task_scene = ""                      # 任务列表当前对应的场景
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("场景", self._scene)
        form.addRow("任务", self._task)
        hint = QLabel("任务列表来自所选场景的配置文件；任务决定一集是否算作成功。")
        hint.setObjectName("Hint")
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addStretch(1)
        self._widget = step_page("选择场景与任务", "场景文件位于 src/examples/dataCollection。", _host(layout))
        self._scene.currentIndexChanged.connect(self._scene_changed)
        self._task.currentIndexChanged.connect(self._task_changed)
        for info in self.scenes.scenes():
            self._scene.addItem(info.title, info.id)

    def title(self) -> str:
        return "场景与任务"

    def widget(self) -> QWidget:
        return self._widget

    def on_enter(self) -> None:
        wanted_task = self.state.task                 # 切换场景会刷新任务下拉框并改写 state.task
        index = self._scene.findData(self.state.scene)
        if index < 0 and self._scene.count():
            index = 0
        if index < 0:
            return
        scene_id = self._scene.itemData(index)
        self._scene.setCurrentIndex(index)
        self.state.scene = scene_id
        if self._task_scene != scene_id:           # 首次进入或换了场景：刷新任务列表
            self._scene_changed(index)
        task_index = self._task.findText(wanted_task)
        self._task.setCurrentIndex(0 if task_index < 0 else task_index)
        self.state.task = self._task.currentText()

    def _scene_changed(self, index: int) -> None:
        scene_id = self._scene.itemData(index)
        if not scene_id:
            return
        self._task_scene = scene_id
        self.state.scene = scene_id
        self._task.blockSignals(True)
        self._task.clear()
        self._task.addItems(self.scenes.tasks(scene_id))
        self._task.setCurrentIndex(0)              # 屏蔽信号期间 clear/addItems 不保证选中项有效
        self._task.blockSignals(False)
        self.state.task = self._task.currentText()
        self.changed.emit()

    def _task_changed(self, index: int) -> None:
        if index >= 0:
            self.state.task = self._task.currentText()
            self.changed.emit()

    def validate(self) -> list:
        return [] if self.state.scene and self.state.task else [ValidationError("scene.config", "请选择场景与任务")]
