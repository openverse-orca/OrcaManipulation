"""信号勾选树、步骤条、状态点、数值卡片、日志控制台。"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

COL_SIGNAL, COL_DIM, COL_OBSERVATION, COL_ACTION = 0, 1, 2, 3
_MAX_LOG_LINES = 5000


class SignalCheckTree(QWidget):
    """按信号目录生成勾选表：每行一路信号，可分别勾选"观测"与"动作"。

    始终写入原始数据的信号不带勾选框，以"固定"标注。
    """

    selection_changed = Signal(object)      # {"observation": [...], "action": [...], "cameras": [...]}

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["采集项", "维度", "观测", "动作"])
        self._tree.setColumnWidth(COL_SIGNAL, 260)
        self._tree.setRootIsDecorated(False)
        self._tree.setAlternatingRowColors(True)
        self._tree.itemChanged.connect(self._emit)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._tree)
        self._camera_shorts: dict[str, str] = {}

    def set_catalog(self, signals, cameras, defaults: dict[str, list[str]]) -> None:
        """``signals`` 为信号目录，``cameras`` 为相机短名列表，``defaults`` 为默认选择。"""
        self._tree.blockSignals(True)
        self._tree.clear()
        self._camera_shorts = {c.short: c.name for c in cameras}

        data_group = QTreeWidgetItem(["数据（来自机器人 actuator / joint / site / sensor）", "", "", ""])
        self._tree.addTopLevelItem(data_group)
        for spec in signals:
            fixed = spec.always_record
            item = QTreeWidgetItem([spec.title, str(spec.dim), "", ""])
            item.setData(COL_SIGNAL, Qt.ItemDataRole.UserRole, spec.id)
            item.setTextAlignment(COL_DIM, Qt.AlignmentFlag.AlignCenter)
            item.setToolTip(COL_SIGNAL, f"{spec.id}    {spec.key}")
            if fixed:
                item.setText(COL_OBSERVATION, "固定")
                for column in (COL_OBSERVATION, COL_ACTION):
                    item.setTextAlignment(column, Qt.AlignmentFlag.AlignCenter)
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            else:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                for column, role in ((COL_OBSERVATION, "observation"), (COL_ACTION, "action")):
                    if role in spec.roles:
                        item.setCheckState(column, Qt.CheckState.Unchecked)
                    else:
                        item.setText(column, "—")
                        item.setTextAlignment(column, Qt.AlignmentFlag.AlignCenter)
            data_group.addChild(item)

        camera_group = QTreeWidgetItem(["相机", "", "", ""])
        self._tree.addTopLevelItem(camera_group)
        for short in self._camera_shorts:
            item = QTreeWidgetItem([short, "", "", ""])
            item.setData(COL_SIGNAL, Qt.ItemDataRole.UserRole, f"camera:{short}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(COL_OBSERVATION, Qt.CheckState.Unchecked)
            camera_group.addChild(item)
        self._tree.expandAll()
        self._tree.blockSignals(False)
        self.set_selection(defaults)

    def set_selection(self, selection: dict) -> None:
        self._tree.blockSignals(True)
        state = {True: Qt.CheckState.Checked, False: Qt.CheckState.Unchecked}
        wanted_obs = set(selection.get("observation", []))
        wanted_action = set(selection.get("action", []))
        wanted_cameras = set(selection.get("cameras", []))
        for group_index in range(self._tree.topLevelItemCount()):
            group = self._tree.topLevelItem(group_index)
            for row in range(group.childCount()):
                item = group.child(row)
                key = item.data(COL_SIGNAL, Qt.ItemDataRole.UserRole)
                if key.startswith("camera:"):
                    checked = key[len("camera:"):] in wanted_cameras
                    item.setCheckState(COL_OBSERVATION, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                    continue
                if item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                    for column, wanted in ((COL_OBSERVATION, wanted_obs), (COL_ACTION, wanted_action)):
                        # 只处理该信号允许的角色列；给不允许的列设置勾选状态会凭空生成勾选框
                        if self._column_enabled(item, column):
                            item.setCheckState(column, state[key in wanted])
        self._tree.blockSignals(False)
        self._emit()

    @staticmethod
    def _column_enabled(item, column: int) -> bool:
        return item.data(column, Qt.ItemDataRole.CheckStateRole) is not None

    def selection(self) -> dict:
        observation, action, cameras = [], [], []
        data_group = self._tree.topLevelItem(0)
        for row in range(data_group.childCount()):
            item = data_group.child(row)
            signal_id = item.data(COL_SIGNAL, Qt.ItemDataRole.UserRole)
            if item.checkState(COL_OBSERVATION) == Qt.CheckState.Checked:
                observation.append(signal_id)
            if self._column_enabled(item, COL_ACTION) and item.checkState(COL_ACTION) == Qt.CheckState.Checked:
                action.append(signal_id)
        camera_group = self._tree.topLevelItem(1)
        for row in range(camera_group.childCount()):
            item = camera_group.child(row)
            if item.checkState(COL_OBSERVATION) == Qt.CheckState.Checked:
                cameras.append(item.data(COL_SIGNAL, Qt.ItemDataRole.UserRole)[len("camera:"):])
        return {"observation": observation, "action": action, "cameras": cameras}

    def _emit(self, *_args) -> None:
        self.selection_changed.emit(self.selection())


class StepRail(QWidget):
    """向导步骤条：编号 01–06 对应真实的先后顺序。"""

    def __init__(self, titles: list[str], parent=None):
        super().__init__(parent)
        self.setObjectName("StepRail")
        self._rows: list[tuple[QLabel, QLabel]] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 16, 0)
        layout.setSpacing(0)
        for index, title in enumerate(titles):
            number = QLabel(f"{index + 1:02d}")
            number.setObjectName("StepNumber")
            name = QLabel(title)
            row = QHBoxLayout()
            row.addWidget(number)
            row.addWidget(name)
            row.addStretch(1)
            layout.addLayout(row)
            self._rows.append((number, name))
        layout.addStretch(1)
        self.set_current(0)

    def set_current(self, index: int) -> None:
        for row_index, (number, name) in enumerate(self._rows):
            state = "StepCurrent" if row_index == index else ("StepDone" if row_index < index else "StepTodo")
            number.setObjectName(state)
            name.setObjectName(state)
            for label in (number, name):
                label.style().unpolish(label)
                label.style().polish(label)


class StatusDot(QWidget):
    """圆形状态指示点。"""

    COLORS = {"idle": "#6B7483", "running": "#46B5AD", "success": "#6CC070", "warning": "#E2B04A", "danger": "#E0655B"}

    def __init__(self, state: str = "idle", parent=None):
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self.set_state(state)

    def set_state(self, state: str) -> None:
        self.setStyleSheet(f"background: {self.COLORS[state]}; border-radius: 5px;")


class StatTile(QWidget):
    """一个数值 + 一行说明。数值用等宽字体，便于纵向对齐。"""

    def __init__(self, label: str, value: str = "0", hint: str = "", parent=None):
        super().__init__(parent)
        self._value = QLabel(value)
        self._value.setObjectName("Mono")
        self._value.setStyleSheet("font-size: 24px; font-weight: 600;")
        self._hint = QLabel(hint)
        self._hint.setObjectName("Hint")
        title = QLabel(label)
        title.setObjectName("Caption")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(title)
        layout.addWidget(self._value)
        layout.addWidget(self._hint)
        self._hint.setVisible(bool(hint))

    def set_value(self, value: str, hint: str = "") -> None:
        self._value.setText(value)
        self._hint.setText(hint)
        self._hint.setVisible(bool(hint))


class LogConsole(QPlainTextEdit):
    """只读日志控制台：自动滚动，超过上限丢弃旧行。"""

    def __init__(self, max_lines: int = _MAX_LOG_LINES, parent=None):
        super().__init__(parent)
        self.setObjectName("LogConsole")
        self.setReadOnly(True)
        self.setMaximumBlockCount(max_lines)
        self.setFont(QFont("DejaVu Sans Mono", 10))

    def append_line(self, text: str) -> None:
        scrollbar = self.verticalScrollBar()
        at_bottom = scrollbar.value() >= scrollbar.maximum() - 2
        self.appendPlainText(text.rstrip("\n"))
        if at_bottom:
            scrollbar.setValue(scrollbar.maximum())
