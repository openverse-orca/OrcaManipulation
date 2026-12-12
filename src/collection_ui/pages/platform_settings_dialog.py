"""数据平台设置对话框：只编辑服务器地址。设备凭证在“平台工单”页的凭证管理中维护。"""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QFormLayout, QLabel, QLineEdit, QMessageBox, QVBoxLayout

from collection.device_api import normalize_base_url
from collection.platform_settings import PlatformSettings
from collection_ui.widgets.pickers import ActionButtons


class PlatformSettingsDialog(QDialog):
    """编辑服务器地址；``settings()`` 返回界面上的内容。"""

    def __init__(self, settings: PlatformSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("平台设置")
        self.setMinimumWidth(480)

        self._base_url = QLineEdit(settings.base_url)
        self._base_url.setPlaceholderText("http://10.0.0.5:8080")
        self._buttons = ActionButtons([("取消", "ghost", "cancel"), ("保存", "primary", "save")])
        self._buttons.button("cancel").clicked.connect(self.reject)
        self._buttons.button("save").setDefault(True)      # 在地址栏按回车即保存，而不是触发排在前面的“取消”
        self._buttons.button("save").clicked.connect(self.accept)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 0)
        layout.setSpacing(16)
        heading = QLabel("数据平台连接")
        heading.setObjectName("SectionTitle")
        form = QFormLayout()
        form.setSpacing(10)
        form.addRow("服务器地址", self._base_url)
        layout.addWidget(heading)
        layout.addLayout(form)
        layout.addWidget(QLabel("设备凭证在“平台工单”页点击“管理凭证”添加和修改。"))
        layout.addStretch(1)
        layout.addWidget(self._buttons)

    def settings(self) -> PlatformSettings:
        return PlatformSettings(base_url=normalize_base_url(self._base_url.text()))

    def accept(self) -> None:  # noqa: N802
        if not self._base_url.text().strip().startswith(("http://", "https://")):
            QMessageBox.warning(self, "服务器地址不完整", "服务器地址应以 http:// 或 https:// 开头")
            return
        super().accept()
