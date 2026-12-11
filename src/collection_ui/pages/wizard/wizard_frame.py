"""六步向导框架：步骤条 + 步骤页 + 上一步 / 下一步。框架与具体业务无关。"""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QStackedWidget, QVBoxLayout, QWidget

from collection.config import ValidationError
from collection_ui.widgets.displays import StepRail
from collection_ui.widgets.pickers import ActionButtons, Divider


def step_page(title: str, hint: str, body: QWidget) -> QWidget:
    """步骤页的统一版式：标题 + 说明 + 内容。"""
    heading = QLabel(title)
    heading.setObjectName("SectionTitle")
    caption = QLabel(hint)
    caption.setObjectName("Caption")
    caption.setWordWrap(True)
    layout = QVBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)
    layout.addWidget(heading)
    layout.addWidget(caption)
    layout.addWidget(body, 1)
    wrapper = QWidget()
    wrapper.setLayout(layout)
    return wrapper


class WizardStep(QObject):
    """向导步骤基类：子类实现 title / widget / validate，并在选择变化时发出 ``changed``。"""

    changed = Signal()

    def title(self) -> str:
        raise NotImplementedError

    def widget(self) -> QWidget:
        raise NotImplementedError

    def validate(self) -> list[ValidationError]:
        """返回当前步的错误；空列表表示可进入下一步。"""
        return []

    def on_enter(self) -> None:
        """进入该步时调用；依赖上游选择的步骤在此刷新选项。"""


class WizardFrame(QWidget):
    committed = Signal()                    # 最后一步校验通过后发出
    cancelled = Signal()

    def __init__(self, steps: list, parent=None):
        super().__init__(parent)
        if not steps:
            raise ValueError("向导至少需要一步")
        self._steps = steps
        self._index = 0
        self._rail = StepRail([step.title() for step in steps])
        self._stack = QStackedWidget()
        for step in steps:
            self._stack.addWidget(step.widget())
            step.changed.connect(self._refresh)
        self._error = QLabel("")
        self._error.setObjectName("Error")
        self._error.setWordWrap(True)
        self._buttons = ActionButtons([
            ("取消", "ghost", "cancel"), ("上一步", "", "back"),
            ("下一步", "primary", "next"), ("完成", "primary", "finish"),
        ])
        content = QVBoxLayout()
        content.setSpacing(12)
        content.addWidget(self._stack, 1)
        content.addWidget(self._error)
        content.addWidget(Divider())
        content.addWidget(self._buttons)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(32)
        body.addWidget(self._rail)
        body.addLayout(content, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(body)
        self._buttons.button("cancel").clicked.connect(self.cancelled)
        self._buttons.button("back").clicked.connect(self.back)
        self._buttons.button("next").clicked.connect(self.next)
        self._buttons.button("finish").clicked.connect(self.finish)
        self.go_to(0)

    def index(self) -> int:
        return self._index

    def go_to(self, index: int) -> None:
        """跳到第 ``index`` 步（越界时停在最前 / 最后一步）。"""
        self._index = max(0, min(index, len(self._steps) - 1))
        self._rail.set_current(self._index)
        self._stack.setCurrentIndex(self._index)
        self._steps[self._index].on_enter()
        self._refresh()

    def next(self) -> None:
        self.go_to(self._index + 1)

    def back(self) -> None:
        self.go_to(self._index - 1)

    def finish(self) -> None:
        """只在最后一步校验通过时发出 committed。"""
        if self._index == len(self._steps) - 1 and not self._current_errors():
            self.committed.emit()

    def _current_errors(self) -> list:
        return list(self._steps[self._index].validate())

    def _refresh(self) -> None:
        errors = self._current_errors()
        last = self._index == len(self._steps) - 1
        self._error.setText("；".join(e.message for e in errors))
        self._buttons.button("back").setEnabled(self._index > 0)
        self._buttons.button("next").setVisible(not last)
        self._buttons.button("next").setEnabled(not errors)
        self._buttons.button("finish").setVisible(last)
        self._buttons.button("finish").setEnabled(not errors)
