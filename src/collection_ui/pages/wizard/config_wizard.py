"""配置向导：名称 + 六步向导 → ``CollectionConfig``。"""
from __future__ import annotations

import os

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFormLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

from collection.config import (
    CollectionConfig,
    EpisodeConfig,
    SceneConfig,
    SignalSelection,
    StorageConfig,
    is_valid_name,
)
from collection.registry import FormatRegistry, ModeRegistry, RobotRegistry, SceneRegistry
from collection_ui.pages.wizard.steps import (
    EpisodesStep,
    ModeStep,
    RobotStep,
    SceneStep,
    SignalsStep,
    StorageStep,
    WizardState,
)
from collection_ui.pages.wizard.wizard_frame import WizardFrame
from collection_ui.widgets.pickers import Divider


class ConfigWizard(QWidget):
    """创建或编辑一份采集配置。``committed`` 在最后一步点击"完成"后发出配置对象。"""

    committed = Signal(object)
    cancelled = Signal()

    def __init__(self, robots: RobotRegistry, modes: ModeRegistry, formats: FormatRegistry,
                 scenes: SceneRegistry, parent=None):
        super().__init__(parent)
        self.robots, self.modes, self.formats, self.scenes = robots, modes, formats, scenes
        self.original_name = ""          # 编辑来源配置的名称；新建时为空
        self._state = WizardState()
        self._editing_name = ""
        self._existing_names: list[str] = []
        self._name = QLineEdit()
        self._name.setPlaceholderText("配置名称（即文件名，可使用字母、数字、下划线、连字符）")
        self._name_error = QLabel("")
        self._name_error.setObjectName("Error")
        name_form = QFormLayout()
        name_form.setContentsMargins(0, 0, 0, 0)
        name_form.addRow("配置名称", self._name)
        heading = QLabel("新建采集配置")
        heading.setObjectName("PageTitle")
        self._steps = [
            RobotStep(self._state, robots), SignalsStep(self._state, robots), StorageStep(self._state, formats),
            EpisodesStep(self._state), ModeStep(self._state, modes), SceneStep(self._state, scenes),
        ]
        self._frame = WizardFrame(self._steps)
        self._frame.committed.connect(self._finish)
        self._frame.cancelled.connect(self.cancelled)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)
        layout.addWidget(heading)
        layout.addLayout(name_form)
        layout.addWidget(self._name_error)
        layout.addWidget(Divider())
        layout.addWidget(self._frame, 1)

    def new_config(self, existing_names: list[str]) -> None:
        """回到第一步并填入默认值；``existing_names`` 用于检查名称是否重复。"""
        self._existing_names = list(existing_names)
        self._editing_name = ""
        self.original_name = ""
        self._name.clear()
        self._name_error.clear()
        state = self._state
        state.robot, state.mode, state.format = "openloong", "teleop", "hdf5"
        state.signals = {}
        state.options = {}
        state.output_dir = os.path.join(os.path.expanduser("~"), "orca_data", "openloong")
        state.target_success = EpisodeConfig().target_success
        state.scene = next((s.id for s in self.scenes.scenes()), "")
        state.task = ""
        self._frame.go_to(0)

    def load_config(self, config: CollectionConfig, existing_names: list[str]) -> None:
        """用已有配置填充向导各步（编辑已有配置）；``existing_names`` 用于检查改名后的名称是否重复。"""
        state = self._state
        state.robot = config.robot
        state.signals = {
            "observation": list(config.signals.observation),
            "action": list(config.signals.action),
            "cameras": list(config.signals.cameras),
        }
        state.format = config.storage.format
        state.output_dir = config.storage.output_dir
        state.options = dict(config.storage.options)
        state.target_success = config.episodes.target_success
        state.mode = config.mode
        state.scene, state.task = config.scene.config, config.scene.task
        self._editing_name = config.name
        self.original_name = config.name
        self._existing_names = list(existing_names)
        self._name.setText(config.name)
        self._name_error.clear()
        self._frame.go_to(0)

    def build_config(self, base: CollectionConfig | None = None) -> CollectionConfig:
        """把各步选择组装成配置；编辑时沿用 ``base`` 中向导未覆盖的连接参数。"""
        state = self._state
        robot = self.robots.get(state.robot)
        base = base or CollectionConfig(name=self._name.text().strip())
        return CollectionConfig(
            name=base.name,
            robot=state.robot,
            mode=state.mode,
            signals=SignalSelection(
                observation=robot.ordered("observation", list(state.signals["observation"])),
                action=robot.ordered("action", list(state.signals["action"])),
                cameras=list(state.signals["cameras"]),
            ),
            storage=StorageConfig(format=state.format, output_dir=state.output_dir, options=dict(state.options)),
            episodes=EpisodeConfig(target_success=state.target_success),
            scene=SceneConfig(config=state.scene, task=state.task),
            frame_skip=base.frame_skip,
            time_step=base.time_step,
            orcagym_addr=base.orcagym_addr,
            pico_port=base.pico_port,
            mjc_agent_prefix=base.mjc_agent_prefix,
            created_at=base.created_at,
            platform=base.platform,
        )

    def _finish(self) -> None:
        name = self._name.text().strip()
        duplicate = name in self._existing_names and name != self._editing_name
        if not is_valid_name(name):
            self._name_error.setText("配置名称不能为空，且只能包含字母、数字、下划线和连字符")
        elif duplicate:
            self._name_error.setText(f"已存在同名配置：{name}")
        else:
            self._name_error.clear()
            base = None
            if self._editing_name:
                from collection_ui import config_store

                base = config_store.load(self._editing_name)
            config = self.build_config(base)
            config.name = name
            self.committed.emit(config)
