"""数据平台设置对话框：连接参数与平台工单采集使用的运行参数。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
)

from collection.config import SERVER_FORMATS
from collection.device_api import normalize_base_url
from collection.platform_settings import PlatformSettings
from collection_ui.widgets.pickers import ActionButtons, Banner, Divider, PathPicker


class PlatformSettingsDialog(QDialog):
    """编辑平台设置；``settings()`` 返回界面上的内容。"""

    def __init__(self, settings: PlatformSettings, scenes, modes, formats, parent=None):
        super().__init__(parent)
        self.setWindowTitle("平台设置")
        self.setMinimumWidth(600)
        self._scenes = scenes
        self._formats = formats

        self._base_url = QLineEdit(settings.base_url)
        self._base_url.setPlaceholderText("http://10.0.0.5:8080")
        self._credential = QLineEdit(settings.credential)
        self._credential.setEchoMode(QLineEdit.EchoMode.Password)
        self._credential.setPlaceholderText("平台为采集设备颁发的凭证")
        self._scene = QComboBox()
        for scene in scenes.scenes():
            self._scene.addItem(f"{scene.title}（{scene.id}）", scene.id)
        self._task = QComboBox()
        self._mode = QComboBox()
        for mode in modes.specs():
            self._mode.addItem(mode.title, mode.id)
        self._orcagym = QLineEdit(settings.orcagym_addr)
        self._pico_port = QSpinBox()
        self._pico_port.setRange(1, 65535)
        self._pico_port.setValue(settings.pico_port)
        self._output_root = PathPicker("dir")
        self._output_root.set_path(settings.output_root)
        self._batch_size = QSpinBox()
        self._batch_size.setRange(1, 100000)
        self._batch_size.setValue(settings.batch_size)
        self._format = QComboBox()
        for fmt in formats.specs():
            if fmt.id in SERVER_FORMATS:
                self._format.addItem(fmt.title, fmt.id)

        heading = QLabel("数据平台连接")
        heading.setObjectName("SectionTitle")
        form = QFormLayout()
        form.setSpacing(10)
        form.addRow("服务器地址", self._base_url)
        form.addRow("设备凭证", self._credential)
        running = QLabel("平台工单采集的运行参数")
        running.setObjectName("SectionTitle")
        run_form = QFormLayout()
        run_form.setSpacing(10)
        run_form.addRow("场景", self._scene)
        run_form.addRow("场景任务", self._task)
        run_form.addRow("采集模式", self._mode)
        run_form.addRow("OrcaGym 地址", self._orcagym)
        run_form.addRow("Pico 端口", self._pico_port)
        run_form.addRow("输出根目录", self._output_root)
        run_form.addRow("每批集数", self._batch_size)
        run_form.addRow("首选存储格式", self._format)
        self._banner = Banner("")
        self._buttons = ActionButtons([("取消", "ghost", "cancel"), ("保存", "primary", "save")])
        self._buttons.button("cancel").clicked.connect(self.reject)
        self._buttons.button("save").clicked.connect(self.accept)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 0)
        layout.setSpacing(16)
        layout.addWidget(heading)
        layout.addLayout(form)
        layout.addWidget(Divider())
        layout.addWidget(running)
        layout.addLayout(run_form)
        layout.addWidget(self._banner)
        layout.addWidget(self._buttons)

        self._scene.currentIndexChanged.connect(self._fill_tasks)
        self._select(self._scene, settings.scene_config)
        self._select(self._mode, settings.mode)
        self._select(self._format, settings.format)
        self._fill_tasks()
        self._select(self._task, settings.scene_task)

    def settings(self) -> PlatformSettings:
        """界面上的设置；未选择的项目保持为空，交给启动前校验报错。"""
        return PlatformSettings(
            base_url=normalize_base_url(self._base_url.text()),
            credential=self._credential.text().strip(),
            scene_config=self._scene.currentData() or "",
            scene_task=self._task.currentData() or "",
            mode=self._mode.currentData() or "",
            orcagym_addr=self._orcagym.text().strip(),
            pico_port=self._pico_port.value(),
            output_root=self._output_root.path(),
            batch_size=self._batch_size.value(),
            format=self._format.currentData() or "",
        )

    def accept(self) -> None:  # noqa: N802
        missing = []
        if not self._base_url.text().strip().startswith(("http://", "https://")):
            missing.append("服务器地址应以 http:// 或 https:// 开头")
        if not self._credential.text().strip():
            missing.append("请填写设备凭证")
        if not self._output_root.path():
            missing.append("请选择输出根目录")
        if self._scene.currentData() is None:
            missing.append("请选择场景")
        if self._format.currentData() is None:
            missing.append("请选择首选存储格式")
        self._banner.set_message("\n".join(missing), "danger" if missing else "info")
        if not missing:
            super().accept()

    # ---------- 内部 ----------
    @staticmethod
    def _select(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(max(0, index))

    def _fill_tasks(self) -> None:
        scene_id = self._scene.currentData()
        self._task.blockSignals(True)
        self._task.clear()
        if scene_id:
            for task in self._scenes.tasks(scene_id):
                self._task.addItem(task, task)
        self._task.blockSignals(False)
