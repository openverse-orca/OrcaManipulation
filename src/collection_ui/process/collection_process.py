"""用 QProcess 运行采集子进程，并把 stdout 的状态行转成 Qt 信号。"""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from collection.config import CollectionConfig, dump_config
from collection.progress import ProgressEvent
from collection.registry import PROJECT_SRC_DIR


class CollectionProcess(QObject):
    started = Signal()
    finished = Signal(int)
    start_failed = Signal(str)                 # 子进程未能启动的原因
    event_received = Signal(object)         # ProgressEvent
    log_line = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = QProcess()
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyRead.connect(self._read_output)
        self._process.started.connect(self.started)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(self._on_error)
        self._buffer = b""
        self._stop_sent = False

    def start(self, config: str | CollectionConfig, python: str = "") -> None:
        """启动采集子进程；``python`` 缺省为当前解释器。

        ``config`` 为本地配置文件路径，或只存在于内存中的配置对象（平台工单，不落盘）。
        """
        environment = QProcessEnvironment.systemEnvironment()
        python_path = environment.value("PYTHONPATH", "")
        parts = [PROJECT_SRC_DIR] + ([python_path] if python_path else [])
        environment.insert("PYTHONPATH", os.pathsep.join(parts))
        self._process.setProcessEnvironment(environment)
        self._buffer = b""
        self._stop_sent = False
        self._process.setWorkingDirectory(PROJECT_SRC_DIR)
        option = ("--config-yaml", dump_config(config)) if isinstance(config, CollectionConfig) \
            else ("--config", config)
        self._process.start(python or sys.executable, ["-m", "collection.worker", *option])

    def stop(self) -> None:
        """请求优雅停止；再次调用则强制结束。"""
        if self._stop_sent:
            self._process.kill()
            return
        self._stop_sent = True
        if self._process.state() == QProcess.ProcessState.Running:
            self._process.write(b"stop\n")

    def waitForFinished(self, timeout_ms: int = 30000) -> bool:
        """等待子进程退出；``timeout_ms`` 毫秒内退出返回 True。"""
        return self._process.waitForFinished(timeout_ms)

    def _read_output(self) -> None:
        self._buffer += bytes(self._process.readAll())
        while b"\n" in self._buffer:
            raw, self._buffer = self._buffer.split(b"\n", 1)
            self._handle_line(raw.decode("utf-8", errors="replace"))

    def _handle_line(self, line: str) -> None:
        event = ProgressEvent.parse_line(line)
        if event is None:
            self.log_line.emit(line)
        else:
            self.event_received.emit(event)

    def _on_error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:      # 启动失败时 Qt 不会发出 finished
            self.start_failed.emit(self._process.errorString())

    def _on_finished(self, exit_code, _status) -> None:
        if self._buffer:
            self._handle_line(self._buffer.decode("utf-8", errors="replace"))
            self._buffer = b""
        self.finished.emit(exit_code)
