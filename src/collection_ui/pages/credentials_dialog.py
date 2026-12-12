"""设备凭证管理对话框：添加、更新和删除采集端保存的设备凭证。

设备凭证的名称是设备在平台上的名称，由心跳响应下发后保存，这里不设置名称。
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from collection.platform_settings import Credential, credential_label, new_credential_id
from collection_ui.widgets.pickers import ActionButtons


class CredentialsDialog(QDialog):
    """编辑设备凭证列表；``credentials()`` 返回界面上的列表。被删除的凭证 id 不再出现在返回值中。"""

    def __init__(self, credentials: list[Credential], parent=None):
        super().__init__(parent)
        self.setWindowTitle("管理设备凭证")
        self.setMinimumWidth(640)
        self._items: dict[str, Credential] = {item.id: Credential(item.id, item.name, item.credential)
                                              for item in credentials}

        self._list = QListWidget()
        self._list.setObjectName("ConfigList")
        self._credential = QLineEdit()
        self._credential.setEchoMode(QLineEdit.EchoMode.Password)
        self._credential.setPlaceholderText("平台为采集设备颁发的凭证")
        form = QFormLayout()
        form.setSpacing(10)
        form.addRow("设备凭证", self._credential)
        self._buttons = ActionButtons([("添加", "", "add"), ("删除", "danger", "delete"),
                                       ("完成", "primary", "done")], align="left")
        self._buttons.button("add").clicked.connect(self._add)
        self._buttons.button("delete").clicked.connect(self._delete)
        self._buttons.button("done").clicked.connect(self.accept)
        self._buttons.button("done").setDefault(True)      # 在凭证栏按回车即完成，而不是触发“添加”
        editor = QVBoxLayout()
        editor.setContentsMargins(0, 0, 0, 0)
        editor.setSpacing(16)
        editor.addLayout(form)
        editor.addStretch(1)
        editor.addWidget(self._buttons)
        editor_widget = QWidget()
        editor_widget.setLayout(editor)
        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self._list, 1)
        body.addWidget(editor_widget, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 0)
        layout.setSpacing(16)
        layout.addWidget(QLabel("每个设备凭证对应平台上的一台采集设备，各有一份自己的工单列表；"
                               "名称取自平台上的设备名称。"))
        layout.addLayout(body)

        self._list.currentItemChanged.connect(self._show_item)
        self._credential.textChanged.connect(self._update_credential)   # 打开对话框时回填的是同一个值，不受影响
        for item in self._items.values():
            self._append(item)
        if self._items:
            self._list.setCurrentRow(0)
        self._buttons.button("delete").setEnabled(bool(self._items))

    def credentials(self) -> list[Credential]:
        return [self._items[self._list.item(row).data(Qt.ItemDataRole.UserRole)]
                for row in range(self._list.count())]

    def accept(self) -> None:  # noqa: N802
        missing = []
        for item in self.credentials():
            if not item.credential.strip():
                missing.append(f"{credential_label(item)} 的设备凭证不能为空")
        if missing:
            QMessageBox.warning(self, "设备凭证不完整", "\n".join(missing))
            return
        super().accept()

    # ---------- 内部 ----------
    def _append(self, item: Credential) -> None:
        entry = QListWidgetItem(credential_label(item))
        entry.setData(Qt.ItemDataRole.UserRole, item.id)
        entry.setToolTip(f"设备凭证 {item.id}")
        self._list.addItem(entry)

    def _current_id(self) -> str | None:
        item = self._list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _add(self) -> None:
        item = Credential(id=new_credential_id(list(self._items.values())))
        self._items[item.id] = item
        self._append(item)
        self._list.setCurrentRow(self._list.count() - 1)
        self._credential.setFocus()
        self._buttons.button("delete").setEnabled(True)

    def _delete(self) -> None:
        item_id = self._current_id()
        if item_id is None:
            return
        self._items.pop(item_id)
        self._list.takeItem(self._list.currentRow())
        self._buttons.button("delete").setEnabled(bool(self._items))
        if not self._items:
            self._credential.setText("")

    def _show_item(self, current: QListWidgetItem, _previous=None) -> None:
        if current is not None:
            self._credential.setText(self._items[current.data(Qt.ItemDataRole.UserRole)].credential)

    def _update_credential(self, text: str) -> None:
        item_id = self._current_id()
        if item_id is not None:
            self._items[item_id].credential = text.strip()
