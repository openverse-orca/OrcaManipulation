"""启动前检查对话框：逐项显示检查结果，全部通过才能开始采集。"""
from __future__ import annotations

import os
import socket
import tempfile
from typing import Callable

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout

from collection.pico_check import CheckResult
from collection_ui.widgets.displays import StatusDot
from collection_ui.widgets.pickers import ActionButtons, Divider

CheckFn = Callable[[], list]


class _CheckThread(QThread):
    done = Signal(object)

    def __init__(self, checks: list):
        # 不设父对象：线程对象由 _LINGERING 保管到运行结束，对话框被销毁时不会连带销毁运行中的线程
        super().__init__()
        self._checks = checks
        _LINGERING.append(self)
        self.finished.connect(self.retire, Qt.ConnectionType.QueuedConnection)

    def retire(self) -> None:
        """线程结束后在主线程调用：等它完全退出再移出登记；重复调用没有副作用。

        ``finished`` 发出时线程还没有完全退出，此时释放线程对象同样会让 Qt 中止进程。
        """
        self.wait()
        if self in _LINGERING:
            _LINGERING.remove(self)

    def run(self) -> None:
        results: list = []
        for check in self._checks:
            try:
                results.extend(check())
            except Exception as e:              # 单项检查异常不阻断其余检查
                results.append(CheckResult("检查执行失败", False, str(e), "重试；仍失败请查看日志"))
        self.done.emit(results)


# 关闭对话框时等待检查线程结束的上限；超时仍未结束的线程由 _LINGERING 继续保管到运行结束
CHECK_WAIT_MS = 6000
# 退出应用时等待检查线程结束的上限。检查项自带超时（adb 命令各 5 秒），这里只兜底
QUIT_WAIT_MS = 20000
# 仍在运行的检查线程。线程对象不设父对象而是登记在这里，运行结束后才移出：若以对话框为父对象，
# 对话框在检查运行期间被销毁（如父页面被销毁，不经过 done()）时，Qt 会连带销毁运行中的线程并中止进程。
_LINGERING: list[_CheckThread] = []


def wait_pending_checks() -> None:
    """退出应用前等待仍在运行的检查线程结束：进程退出时销毁运行中的线程会让 Qt 中止进程。"""
    for thread in list(_LINGERING):
        if thread.wait(QUIT_WAIT_MS):
            thread.retire()


def check_orcagym(address: str) -> list:
    host, _, port = address.rpartition(":")
    host, port = host or "localhost", int(port) if port.isdigit() else 50051
    try:
        with socket.create_connection((host, port), timeout=2):
            return [CheckResult("OrcaGym 可达", True, address, "")]
    except OSError as e:
        return [CheckResult("OrcaGym 可达", False, f"{address} 无法连接（{e}）",
                            "请先启动 OrcaStudio 的 OrcaGym 场景服务")]


def check_output_dir(path: str) -> list:
    directory = os.path.abspath(os.path.expanduser(path))
    try:
        os.makedirs(directory, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".collection-check-"):
            pass
    except OSError as e:
        return [CheckResult("输出目录可写", False, f"{directory}：{e}", "换一个有写权限的目录")]
    return [CheckResult("输出目录可写", True, directory)]


def build_checks(config, modes) -> list:
    """按配置生成检查项；遥操作模式包含 Pico 检查。"""
    from collection.pico_check import check_pico

    checks: list = []
    if modes.get(config.mode).requires_pico:
        checks.append(lambda: check_pico(config.pico_port))
    checks.append(lambda: check_orcagym(config.orcagym_addr))
    checks.append(lambda: check_output_dir(config.storage.output_dir))
    return checks


class PrecheckDialog(QDialog):
    def __init__(self, title: str, checks: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(520)
        heading = QLabel("开始采集前检查")
        heading.setObjectName("SectionTitle")
        self._rows = QVBoxLayout()
        self._rows.setSpacing(10)
        self._buttons = ActionButtons([("取消", "ghost", "cancel"), ("重新检查", "", "retry"),
                                       ("开始采集", "primary", "start")])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 0)
        layout.setSpacing(16)
        layout.addWidget(heading)
        layout.addLayout(self._rows)
        layout.addWidget(Divider())
        layout.addWidget(self._buttons)
        self._checks = checks
        self._thread: _CheckThread | None = None
        self._buttons.button("cancel").clicked.connect(self.reject)
        self._buttons.button("retry").clicked.connect(self.run_checks)
        self._buttons.button("start").clicked.connect(self.accept)
        self.run_checks()

    def run_checks(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        self._clear_rows()
        self._buttons.button("start").setEnabled(False)
        self._buttons.button("retry").setEnabled(False)
        working = QLabel("正在检查…")
        working.setObjectName("Caption")
        self._rows.addWidget(working)
        self._thread = _CheckThread(self._checks)
        self._thread.done.connect(self._show_results)
        self._thread.start()

    def _clear_rows(self) -> None:
        while self._rows.count():
            item = self._rows.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _show_results(self, results: list) -> None:
        self._clear_rows()
        failed_hints = []
        for result in results:
            row = QHBoxLayout()
            dot = StatusDot("success" if result.passed else "danger")
            row.addWidget(dot)
            row.addWidget(QLabel(result.name), 1)
            detail = QLabel(result.detail)
            detail.setObjectName("Caption")
            detail.setWordWrap(True)
            row.addWidget(detail, 2)
            self._rows.addLayout(row)
            if not result.passed:
                failed_hints.append(f"{result.name}：{result.hint}" if result.hint else result.name)
        all_passed = all(r.passed for r in results)
        self._buttons.button("start").setEnabled(all_passed)
        self._buttons.button("retry").setEnabled(True)
        if not all_passed:
            working = QLabel("；".join(failed_hints))
            working.setObjectName("Error")
            working.setWordWrap(True)
            self._rows.addWidget(working)

    def done(self, result: int) -> None:
        """结束对话框（开始 / 取消 / 关闭窗口）前先等检查线程结束（最多 ``CHECK_WAIT_MS`` 毫秒）。

        线程对象不以对话框为父对象而由 ``_LINGERING`` 保管，因此超时仍未结束时关闭对话框也是安全的。
        """
        thread = self._thread
        if thread is not None and thread.wait(CHECK_WAIT_MS):
            thread.retire()  # 线程已结束：立即移出登记，不等主线程处理 finished 的排队信号
        super().done(result)
