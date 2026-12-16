"""卡片选择器、路径选择器等通用控件。"""
from __future__ import annotations

import os
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class ComboBox(QComboBox):
    """滚轮仅在已获得焦点时切换选项。

    QComboBox 默认的 WheelFocus 让鼠标仅悬浮时滚轮就会抢焦点并改值，用户本意往往只是滚动页面。
    这里改为点击 / Tab 才聚焦；未聚焦时滚轮事件交给父级（如页面的 QScrollArea）处理。
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


@dataclass(frozen=True)
class CardItem:
    id: str
    title: str
    subtitle: str = ""
    description: str = ""


class _Card(QFrame):
    clicked = Signal(str)

    def __init__(self, item: CardItem):
        super().__init__()
        self.item_id = item.id
        self.setObjectName("Card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("selected", "false")
        self.setMinimumWidth(220)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(4)
        title = QLabel(item.title)
        title.setObjectName("ItemTitle")
        subtitle = QLabel(item.subtitle)
        subtitle.setObjectName("ItemSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        if item.description:
            description = QLabel(item.description)
            description.setObjectName("Caption")
            description.setWordWrap(True)
            layout.addWidget(description)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.clicked.emit(self.item_id)
        super().mousePressEvent(event)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)


class CardPicker(QWidget):
    """从少量选项中单选，每项一张卡片。"""

    selection_changed = Signal(str)        # 选中项 id；空串表示未选

    def __init__(self, columns: int = 2, parent=None):
        super().__init__(parent)
        self._cards: dict[str, _Card] = {}
        self._selected = ""
        self._columns = columns
        self._grid = QGridLayout()
        self._grid.setSpacing(16)
        self._grid.setContentsMargins(0, 0, 0, 0)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self._grid)
        outer.addStretch(1)

    def set_items(self, items: list[CardItem]) -> None:
        for card in self._cards.values():
            self._grid.removeWidget(card)
            card.deleteLater()
        self._cards.clear()
        self._selected = ""
        for index, item in enumerate(items):
            card = _Card(item)
            card.clicked.connect(self.set_selected)
            self._grid.addWidget(card, index // self._columns, index % self._columns)
            self._grid.setColumnStretch(index % self._columns, 1)
            self._cards[item.id] = card
        self.selection_changed.emit("")

    def set_selected(self, item_id: str) -> None:
        """设置选中项；``item_id`` 必须在当前项中或为空串。"""
        if item_id and item_id not in self._cards:
            raise ValueError(f"CardPicker 中没有选项: {item_id}")
        self._selected = item_id
        for key, card in self._cards.items():
            card.set_selected(key == item_id)
        self.selection_changed.emit(item_id)

    def selected(self) -> str:
        return self._selected


class PathPicker(QWidget):
    """一行路径输入 + 选择目录 / 文件的按钮。"""

    path_changed = Signal(str)

    def __init__(self, mode: str = "dir", parent=None):
        """``mode`` 取 ``"dir"`` 或 ``"file"``。"""
        super().__init__(parent)
        if mode not in ("dir", "file"):
            raise ValueError(f"PathPicker 不支持的模式: {mode}")
        self._mode = mode
        self._edit = QLineEdit()
        self._edit.setPlaceholderText("选择或输入输出目录" if mode == "dir" else "选择或输入文件路径")
        self._browse = QToolButton()
        self._browse.setText("浏览…")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self._edit, 1)
        layout.addWidget(self._browse)
        self._edit.textChanged.connect(self.path_changed)
        self._browse.clicked.connect(self._choose)

    def path(self) -> str:
        return self._edit.text().strip()

    def set_path(self, path: str) -> None:
        self._edit.setText(path)

    def _choose(self) -> None:
        start = self.path() or os.path.expanduser("~")
        if self._mode == "dir":
            path = QFileDialog.getExistingDirectory(self, "选择输出目录", start)
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择文件", start)
        if path:
            self._edit.setText(path)


class Banner(QFrame):
    """一条带状态色左边线的提示条。"""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("Banner")
        self._label = QLabel(text)
        self._label.setWordWrap(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.addWidget(self._label)
        self.set_message(text, "info")

    def set_message(self, text: str, kind: str = "info") -> None:
        """``kind`` 取 ``info`` / ``success`` / ``warning`` / ``danger``。"""
        from collection_ui.theme import COLORS

        color = COLORS["text"] if kind == "info" else COLORS[kind]
        self._label.setText(text)
        self._label.setVisible(bool(text))
        self.setStyleSheet(f"QFrame#Banner {{ border-left: 3px solid {color}; }} QLabel {{ color: {color}; }}")


class ActionButtons(QWidget):
    """一行操作按钮，按加入顺序从左到右排列。"""

    def __init__(self, buttons: list[tuple[str, str, str]], parent=None, align: str = "right"):
        """``buttons`` 每项为（文字, kind, objectName）；kind 见样式表中的 ``QPushButton[kind]``。
        ``align`` 取 ``right``（默认，按钮靠右）或 ``left``（按钮靠左）。"""
        super().__init__(parent)
        self._buttons: dict[str, QPushButton] = {}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(8)
        if align == "left":
            layout.addStretch(1)
        for text, kind, object_name in buttons:
            button = QPushButton(text)
            button.setProperty("kind", kind)
            button.setObjectName(object_name)
            layout.addWidget(button)
            self._buttons[object_name] = button
        if align != "left":
            layout.addStretch(1)

    def button(self, object_name: str) -> QPushButton:
        return self._buttons[object_name]


class Divider(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(1)
        from collection_ui.theme import COLORS

        self.setStyleSheet(f"background: {COLORS['border']};")
