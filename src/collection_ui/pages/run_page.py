"""运行页：监控采集子进程（阶段、集数、日志、停止）。"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from collection.progress import PHASE_FINALIZING, PHASE_INIT, PHASE_RUNNING, ProgressEvent
from collection_ui.process.collection_process import CollectionProcess
from collection_ui.widgets.displays import LogConsole, StatTile, StatusDot
from collection_ui.widgets.pickers import ActionButtons, Banner, Divider

PHASE_TEXT = {
    PHASE_INIT: "初始化（连接仿真、启动场景）",
    PHASE_RUNNING: "采集中",
    PHASE_FINALIZING: "正在收尾并写入数据",
}
REASON_TEXT = {
    "target_reached": ("已达到目标集数，采集完成", "success"),
    "user_stop": ("采集已停止", "info"),
    "engine_lost": ("仿真引擎连接断开，采集结束", "danger"),
    "error": ("采集异常结束", "danger"),
}
STOP_HINT = "再次点击“停止采集”会强制结束进程；强制结束时当前这一集不会保存。"
RLDS_HINT = "RLDS 格式只在正常收尾后数据才完整，请等待“采集已停止”再关闭窗口。"


class RunPage(QWidget):
    """启动并监控一次采集运行。``back_requested`` 在用户返回配置列表时发出。"""

    back_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = CollectionProcess(self)
        self._process.started.connect(self._on_started)
        self._process.event_received.connect(self._on_event)
        self._process.log_line.connect(self._append_log)
        self._process.finished.connect(self._on_finished)
        self._process.start_failed.connect(self._on_start_failed)
        self._running = False
        self._failed = 0
        self._target = 0
        self._ended = False

        self._title = QLabel("采集运行")
        self._title.setObjectName("PageTitle")
        self._config_name = QLabel("")
        self._config_name.setObjectName("Caption")
        self._dot = StatusDot("idle")
        self._phase = QLabel("未开始")
        self._phase.setObjectName("Body")
        header = QHBoxLayout()
        header.setSpacing(12)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title_box.addWidget(self._title)
        title_box.addWidget(self._config_name)
        header.addLayout(title_box, 1)
        header.addWidget(self._dot)
        header.addWidget(self._phase)
        header.addStretch(1)

        self._tile_episode = StatTile("当前集", "0")
        self._tile_success = StatTile("成功集", "0")
        self._tile_failed = StatTile("失败集", "0")
        self._tile_frames = StatTile("本集帧数", "0")
        tiles = QHBoxLayout()
        tiles.setSpacing(16)
        for tile in (self._tile_episode, self._tile_success, self._tile_failed, self._tile_frames):
            tiles.addWidget(tile)
        tiles.addStretch(1)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        self._output = QLabel("")
        self._output.setObjectName("Mono")
        self._output.setWordWrap(True)
        self._output_caption = QLabel("输出目录")
        self._output_caption.setObjectName("Caption")
        self._banner = Banner("")
        self._log = LogConsole()
        self._format_supports_resume = True
        self._stop_hint = QLabel(STOP_HINT)
        self._stop_hint.setObjectName("Hint")
        self._buttons = ActionButtons([("停止采集", "danger", "stop"), ("返回配置列表", "", "back")])
        self._buttons.button("stop").clicked.connect(self.stop)
        self._buttons.button("back").clicked.connect(self.back_requested)

        body = QVBoxLayout()
        body.setSpacing(16)
        body.addLayout(header)
        body.addLayout(tiles)
        body.addWidget(self._progress)
        body.addWidget(self._output_caption)
        body.addWidget(self._output)
        body.addWidget(self._banner)
        body.addWidget(self._log, 1)
        body.addWidget(self._stop_hint)
        body.addWidget(Divider())
        body.addWidget(self._buttons)
        margin = QVBoxLayout(self)
        margin.setContentsMargins(24, 24, 24, 24)
        margin.addLayout(body)
        self._set_idle()

    def is_running(self) -> bool:
        return self._running

    # ---------- 外壳协议 ----------
    def sidebar_widget(self) -> QWidget:
        return QWidget()

    def action_widget(self) -> QWidget:
        return QWidget()

    # ---------- 运行控制 ----------
    def start(self, config_path: str, config_name: str = "", supports_resume: bool = True) -> None:
        """启动采集。不支持续采的格式（RLDS）在停止前后会提示数据完整性注意事项。"""
        if self._running:
            return
        self._format_supports_resume = supports_resume
        self._config_name.setText(config_name or config_path)
        self._stop_hint.setText("")
        self._stop_hint.setVisible(False)
        self._failed = 0
        self._target = 0
        self._ended = False
        self._banner.set_message("")
        self._output.setText("")
        self._log.clear()
        for tile in (self._tile_episode, self._tile_success, self._tile_failed, self._tile_frames):
            tile.set_value("0")
        self._progress.setValue(0)
        self._phase.setText("正在启动采集进程…")
        self._dot.set_state("running")
        self._running = True
        stop = self._buttons.button("stop")
        stop.setEnabled(True)
        stop.setText("停止采集")
        self._buttons.button("back").setEnabled(False)
        self._process.start(config_path)

    def stop(self) -> None:
        """第一次点击发送优雅停止；再次点击强制结束。"""
        if not self._running:
            return
        stop = self._buttons.button("stop")
        if stop.text() == "停止采集":
            self._process.stop()
            stop.setText("强制结束")
            self._phase.setText("正在停止，等待当前操作结束…")
            self._stop_hint.setText(RLDS_HINT if not self._format_supports_resume else STOP_HINT)
            self._stop_hint.setVisible(True)
        else:
            self._process.stop()

    def _on_started(self) -> None:
        self._phase.setText("采集进程已启动")

    def _on_event(self, event: ProgressEvent) -> None:
        data = event.data
        if event.event == "phase":
            self._phase.setText(PHASE_TEXT[data["phase"]])
            self._dot.set_state("running")
        elif event.event == "ready":
            self._target = int(data.get("target", 0))
        elif event.event == "episode_start":
            self._tile_episode.set_value(str(data["episode"]))
            self._tile_frames.set_value("0")
        elif event.event == "episode_end":
            self._tile_episode.set_value(str(data["episode"]))
            self._tile_frames.set_value(str(data.get("frames", 0)))
            self._tile_success.set_value(str(data["success_total"]),
                                        f"目标 {self._target}" if self._target else "手动停止")
            if not data["success"]:
                self._failed += 1
                self._tile_failed.set_value(str(self._failed))
            if self._target:
                self._progress.setValue(min(100, int(100 * data["success_total"] / self._target)))
        elif event.event == "run_end":
            self._on_run_end(data)

    def _on_run_end(self, data: dict) -> None:
        self._ended = True
        text, kind = REASON_TEXT.get(data["reason"], ("采集结束", "info"))
        if data.get("message"):
            text = f"{text}：{data['message']}"
        if data.get("incomplete"):
            text += "（部分成功集未能写入存储）"
        if data.get("incomplete") and not self._format_supports_resume:
            text += f"。{RLDS_HINT}"
        self._banner.set_message(text, kind)
        self._phase.setText(text)
        self._dot.set_state("success" if kind == "success" else ("danger" if kind == "danger" else "idle"))
        if data.get("output_path"):
            self._output.setText(data["output_path"])

    def _on_start_failed(self, message: str) -> None:
        """子进程未能启动（如解释器路径无效）：与异常结束走同一条收尾路径。"""
        self._on_run_end({"reason": "error", "message": f"无法启动采集进程：{message}"})
        self._on_finished(0)                    # 进程从未启动，退出码没有意义

    def _on_finished(self, exit_code: int) -> None:
        self._running = False
        stop = self._buttons.button("stop")
        stop.setEnabled(False)
        stop.setText("停止采集")
        self._buttons.button("back").setEnabled(True)
        if not self._ended:
            text = "采集进程异常结束"
            self._banner.set_message(f"{text}（退出码 {exit_code}）", "danger")
            self._phase.setText(text)
            self._dot.set_state("danger")
        self._set_idle_hint()

    def _set_idle(self) -> None:
        self._buttons.button("back").setEnabled(True)
        self._buttons.button("stop").setEnabled(False)
        self._stop_hint.setVisible(False)

    def _set_idle_hint(self) -> None:
        self._stop_hint.setVisible(False)

    def _append_log(self, line: str) -> None:
        self._log.append_line(line)

    def shutdown(self) -> bool:
        """窗口关闭时调用；采集仍在运行则先结束进程。"""
        if self._running:
            self._process.stop()
            self._process.stop()
            self._process.waitForFinished(2000)
        return True
