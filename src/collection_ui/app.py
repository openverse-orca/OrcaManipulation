"""应用入口：创建窗口、注册页面、处理运行期间的导航锁定与关闭确认。"""
from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from collection.config import CollectionConfig, ConfigError, load_config
from collection.registry import default_registries
from collection_ui.pages.home_page import HomePage
from collection_ui.pages.platform_page import PlatformPage
from collection_ui.pages.precheck_dialog import wait_pending_checks
from collection_ui.pages.run_page import RunPage
from collection_ui.platform_service import PlatformService
from collection_ui.shell.app_shell import AppShell, PageSpec
from collection_ui.theme import apply_theme

WINDOW_SIZE = (1280, 800)
MIN_SIZE = (1100, 700)
HOME_PAGE, RUN_PAGE, PLATFORM_PAGE = "home", "run", "platform"


class MainWindow(AppShell):
    """主窗口。运行期间锁定导航；关闭窗口时若仍在采集则先确认再结束子进程。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OrcaManipulation 数据采集")
        registries = default_registries()
        self.platform_service = PlatformService()
        self.home_page: HomePage = self.register_page(PageSpec(HOME_PAGE, "数据采集", lambda: HomePage(registries)))
        self.platform_page: PlatformPage = self.register_page(
            PageSpec(PLATFORM_PAGE, "平台工单", lambda: PlatformPage(registries, self.platform_service)))
        self.run_page: RunPage = self.register_page(PageSpec(RUN_PAGE, "采集运行", RunPage), in_nav=False)
        self.home_page.start_requested.connect(self._start_collection)
        self.platform_page.start_requested.connect(self._start_collection)
        self.run_page.back_requested.connect(self._back_to_home)
        self.show_page(HOME_PAGE)
        self.platform_service.start()

    def _start_collection(self, config, supports_resume: bool) -> None:
        """``config`` 为本地配置文件路径（手动创建的配置），或内存中的配置对象（平台工单，不落盘）。"""
        if isinstance(config, CollectionConfig):
            name = config.name
            has_platform = config.platform is not None
        else:
            name = os.path.splitext(os.path.basename(config))[0]
            has_platform = self._bound_to_platform(config)
        # 采集运行期间由采集子进程向平台发送心跳，界面进程暂停
        self.platform_service.pause()
        self.show_page(RUN_PAGE)
        self.set_sidebar_enabled(False)
        self.run_page.start(config, name, supports_resume, has_platform=has_platform)

    @staticmethod
    def _bound_to_platform(config_path: str) -> bool:
        try:
            return load_config(config_path).platform is not None
        except ConfigError:
            return False

    def _back_to_home(self) -> None:
        self.platform_service.resume()
        self.set_sidebar_enabled(True)
        self.show_page(HOME_PAGE)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.run_page.is_running():
            answer = QMessageBox.question(self, "采集正在进行", "采集仍在进行，关闭窗口会结束采集进程。确定关闭吗？")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.run_page.shutdown()
        self.platform_service.stop()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("OrcaManipulation")
    app.aboutToQuit.connect(wait_pending_checks)  # 退出前等启动前检查线程结束，见 precheck_dialog
    apply_theme(app)
    window = MainWindow()
    window.resize(*WINDOW_SIZE)
    window.setMinimumSize(*MIN_SIZE)
    window.show()
    return app.exec()
