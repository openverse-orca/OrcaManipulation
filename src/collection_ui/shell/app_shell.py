"""应用外壳：侧边导航 + 页面栈。

页面通过 ``PageSpec`` 注册。页面实例在整个应用生命周期内复用；页面可以提供
``sidebar_widget()`` / ``action_widget()``，把侧边栏的对象列表区和底部动作区交给页面管理。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtWidgets import QHBoxLayout, QLabel, QListWidget, QMainWindow, QStackedWidget, QVBoxLayout, QWidget


@dataclass(frozen=True)
class PageSpec:
    id: str
    title: str
    create: Callable[[], QWidget]


class PageRegistry:
    def __init__(self):
        self._pages: dict[str, PageSpec] = {}

    def register(self, spec: PageSpec) -> None:
        """登记一个页面；id 重复抛 ValueError。"""
        if spec.id in self._pages:
            raise ValueError(f"页面 id 重复: {spec.id}")
        self._pages[spec.id] = spec

    def specs(self) -> list[PageSpec]:
        """按注册顺序返回全部页面。"""
        return list(self._pages.values())


class Sidebar(QWidget):
    """侧边栏：自上而下为功能导航、当前功能的对象列表、底部主动作。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(280)
        brand = QLabel("OrcaManipulation")
        brand.setObjectName("SidebarBrand")
        self.nav = QListWidget()
        self.nav.setObjectName("NavList")
        self.section = QLabel("")                # 标题跟随当前显示的页面，见 AppShell.show_page
        self.section.setObjectName("SectionLabel")
        self.list_zone = QStackedWidget()
        self.action_zone = QStackedWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(brand)
        layout.addWidget(self.nav)
        layout.addSpacing(12)
        layout.addWidget(self.section)
        layout.addWidget(self.list_zone, 1)
        layout.addWidget(self.action_zone)


class AppShell(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.registry = PageRegistry()
        self._pages: dict[str, QWidget] = {}
        self._sidebar = Sidebar()
        self._stack = QStackedWidget()
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._sidebar)
        layout.addWidget(self._stack)
        self.setCentralWidget(central)
        self._sidebar.nav.currentRowChanged.connect(self._nav_changed)
        self._nav_rows: list[str] = []        # 导航行 → 页面 id

    def register_page(self, spec: PageSpec, in_nav: bool = True) -> QWidget:
        """注册并创建页面，返回页面实例。``in_nav=False`` 的页面不出现在导航中（如运行页）。"""
        self.registry.register(spec)
        page = spec.create()
        self._pages[spec.id] = page
        self._stack.addWidget(page)
        if in_nav:
            self._nav_rows.append(spec.id)
            self._sidebar.nav.addItem(spec.title)
        sidebar_page = page.sidebar_widget() if hasattr(page, "sidebar_widget") else None
        actions_page = page.action_widget() if hasattr(page, "action_widget") else None
        self._sidebar.list_zone.addWidget(sidebar_page or QWidget())
        self._sidebar.action_zone.addWidget(actions_page or QWidget())
        return page

    def show_page(self, page_id: str) -> None:
        """切换到已注册的页面，侧边栏选中项同步。"""
        if page_id not in self._pages:
            raise KeyError(f"页面未注册: {page_id}")
        specs = self.registry.specs()
        index = [s.id for s in specs].index(page_id)
        self._stack.setCurrentIndex(index)
        self._sidebar.list_zone.setCurrentIndex(index)
        self._sidebar.action_zone.setCurrentIndex(index)
        self._sidebar.section.setText(specs[index].title)
        if page_id in self._nav_rows:
            row = self._nav_rows.index(page_id)
            if self._sidebar.nav.currentRow() != row:
                self._sidebar.nav.setCurrentRow(row)
        page = self._pages[page_id]
        if hasattr(page, "on_shown"):
            page.on_shown()

    def set_sidebar_enabled(self, enabled: bool) -> None:
        """运行采集等需要锁定导航的场景下禁用侧边栏。"""
        self._sidebar.nav.setEnabled(enabled)

    def _nav_changed(self, row: int) -> None:
        if 0 <= row < len(self._nav_rows):
            self.show_page(self._nav_rows[row])
