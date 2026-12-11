"""应用入口：创建窗口、注册页面、处理运行期间的导航锁定与关闭确认。"""
from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from collection.registry import default_registries
from collection_ui.pages.home_page import HomePage
from collection_ui.pages.run_page import RunPage
from collection_ui.shell.app_shell import AppShell, PageSpec
from collection_ui.theme import apply_theme

WINDOW_SIZE = (1280, 800)
MIN_SIZE = (1100, 700)
HOME_PAGE, RUN_PAGE = "home", "run"


class MainWindow(AppShell):
    """主窗口。运行期间锁定导航；关闭窗口时若仍在采集则先确认再结束子进程。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OrcaManipulation 数据采集")
        registries = default_registries()
        self.home_page: HomePage = self.register_page(PageSpec(HOME_PAGE, "数据采集", lambda: HomePage(registries)))
        self.run_page: RunPage = self.register_page(PageSpec(RUN_PAGE, "采集运行", RunPage), in_nav=False)
        self.home_page.start_requested.connect(self._start_collection)
        self.run_page.back_requested.connect(self._back_to_home)
        self.show_page(HOME_PAGE)

    def _start_collection(self, config_path: str, supports_resume: bool) -> None:
        name = os.path.splitext(os.path.basename(config_path))[0]
        self.show_page(RUN_PAGE)
        self.set_sidebar_enabled(False)
        self.run_page.start(config_path, name, supports_resume)

    def _back_to_home(self) -> None:
        self.set_sidebar_enabled(True)
        self.show_page(HOME_PAGE)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.run_page.is_running():
            answer = QMessageBox.question(self, "采集正在进行", "采集仍在进行，关闭窗口会结束采集进程。确定关闭吗？")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.run_page.shutdown()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("OrcaManipulation")
    apply_theme(app)
    window = MainWindow()
    window.resize(*WINDOW_SIZE)
    window.setMinimumSize(*MIN_SIZE)
    window.show()
    return app.exec()
