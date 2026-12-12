"""运行页：监控采集子进程（阶段、集数、日志、停止）。"""
from __future__ import annotations

import time

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from collection.config import CollectionConfig
from collection.progress import (
    PHASE_FINALIZING,
    PHASE_INIT,
    PHASE_RUNNING,
    STREAM_FAILED,
    STREAM_PUBLISHING,
    STREAM_RECONNECTING,
    ProgressEvent,
)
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
UPLOAD_HINT = "强制结束进程会中断正在进行的上传，未上传的批次保留在输出目录中。"
HEARTBEAT_TEXT = {"online": "采集进程与平台保持连接", "offline": "采集进程与平台失去连接",
                  "invalid": "设备凭证无效"}
STREAM_TEXT = {"connecting": "连接中", STREAM_PUBLISHING: "推流中", STREAM_RECONNECTING: "重连中",
               "stopped": "已停止", STREAM_FAILED: "推流失败"}


def format_duration(seconds: int) -> str:
    """把时长写成便于阅读的形式：``45 秒``、``3 分 05 秒``、``2 小时 3 分``。"""
    seconds = max(0, seconds)
    if seconds < 60:
        return f"{seconds} 秒"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} 分 {seconds:02d} 秒"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 小时 {minutes} 分"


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

        # 平台上传状态：仅绑定平台工单的运行显示
        self._tile_uploaded = StatTile("已上传批次", "0")
        self._tile_upload_failed = StatTile("上传失败批次", "0")
        self._tile_upload_waiting = StatTile("待上传批次", "0")
        self._platform_state = QLabel("")
        self._platform_state.setObjectName("Caption")
        self._platform_state.setWordWrap(True)
        upload_tiles = QHBoxLayout()
        upload_tiles.setSpacing(16)
        for tile in (self._tile_uploaded, self._tile_upload_failed, self._tile_upload_waiting):
            upload_tiles.addWidget(tile)
        upload_tiles.addStretch(1)
        upload_box = QVBoxLayout()
        upload_box.setSpacing(6)
        upload_box.addLayout(upload_tiles)
        upload_box.addWidget(self._platform_state)
        # 各相机的实时预览推流状态（平台要求推流时才有内容）
        self._stream_state = QLabel("")
        self._stream_state.setObjectName("Caption")
        self._stream_state.setWordWrap(True)
        upload_box.addWidget(self._stream_state)
        self._upload_panel = QWidget()
        self._upload_panel.setLayout(upload_box)
        self._upload_panel.setVisible(False)
        self._batches = 0
        self._batches_done = 0
        self._batches_failed = 0
        self._seen_batches: set[str] = set()
        self._streams: dict[str, dict[str, object]] = {}      # 相机名 → {"state", "elapsed", "message", "received"}
        self._has_platform = False
        # 推流进行中时每秒刷新一次已推时长（推流事件本身约每 5 秒才上报一次）
        self._stream_tick = QTimer(self)
        self._stream_tick.setInterval(1000)
        self._stream_tick.timeout.connect(self._render_streams)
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
        body.addWidget(self._upload_panel)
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
    def start(self, config: str | CollectionConfig, config_name: str = "", supports_resume: bool = True,
              has_platform: bool = False) -> None:
        """启动采集。不支持续采的格式（RLDS）在停止前后会提示数据完整性注意事项。

        ``config`` 为本地配置文件路径，或只存在于内存中的配置对象（平台工单，不落盘）。
        ``has_platform`` 为 True 表示配置绑定了平台工单，运行页同时显示上传状态。
        """
        if self._running:
            return
        self._format_supports_resume = supports_resume
        self._has_platform = has_platform
        self._batches = self._batches_done = self._batches_failed = 0
        self._seen_batches.clear()
        self._streams.clear()
        self._stream_tick.stop()
        self._stream_state.setText("")
        self._platform_state.setText("等待批次产生" if has_platform else "")
        for tile in (self._tile_uploaded, self._tile_upload_failed, self._tile_upload_waiting):
            tile.set_value("0")
        self._upload_panel.setVisible(has_platform)
        self._config_name.setText(config_name or (config.name if isinstance(config, CollectionConfig) else config))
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
        self._process.start(config)

    def stop(self) -> None:
        """第一次点击发送优雅停止；再次点击强制结束。"""
        if not self._running:
            return
        stop = self._buttons.button("stop")
        if stop.text() == "停止采集":
            self._process.stop()
            stop.setText("强制结束")
            self._phase.setText("正在停止，等待当前操作结束…")
            hint = RLDS_HINT if not self._format_supports_resume else STOP_HINT
            if self._has_platform:
                hint += UPLOAD_HINT
            self._stop_hint.setText(hint)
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
        elif event.event.startswith("upload_"):
            self._on_upload(event.event, data)
        elif event.event == "heartbeat":
            if data.get("state") in ("offline", "invalid"):      # 连接正常时不覆盖上传进度
                self._platform_state.setText(HEARTBEAT_TEXT.get(data["state"], ""))
        elif event.event == "stream":
            self._on_stream(data)

    # ---------- 相机实时预览推流 ----------
    def _on_stream(self, data: dict) -> None:
        """记下每路相机的推流状态：推流中显示已推时长，重连或失败时附上原因（不含推流令牌）。"""
        self._streams[str(data.get("camera", ""))] = {
            "state": str(data.get("state", "")),
            "elapsed": float(data.get("elapsed", 0) or 0),
            "message": str(data.get("message", "")),
            "received": time.monotonic(),
        }
        self._render_streams()

    def _render_streams(self) -> None:
        """刷新推流状态一行；``elapsed`` 是事件上报时的时长，之后按本地经过的时间继续累加。"""
        now = time.monotonic()
        parts = []
        for camera, stream in self._streams.items():
            state = str(stream["state"])
            text = f"{camera} {STREAM_TEXT.get(state, state)}"
            if state == STREAM_PUBLISHING:
                seconds = int(float(stream["elapsed"]) + (now - float(stream["received"])))
                text += f"（已推流 {format_duration(seconds)}）"
            elif state in (STREAM_RECONNECTING, STREAM_FAILED) and stream["message"]:
                text += f"：{stream['message']}"
            parts.append(text)
        self._stream_state.setText("实时预览推流：" + "；".join(parts))
        publishing = any(str(stream["state"]) == STREAM_PUBLISHING for stream in self._streams.values())
        if publishing and not self._stream_tick.isActive():
            self._stream_tick.start()
        elif not publishing and self._stream_tick.isActive():
            self._stream_tick.stop()

    # ---------- 平台上传 ----------
    def _on_upload(self, event: str, data: dict) -> None:
        key = str(data.get("batch_key", ""))
        if key not in self._seen_batches:
            self._seen_batches.add(key)
            self._batches += 1
        if event == "upload_pending":
            self._batches = max(self._batches, int(data.get("pending", 0)) + self._batches_done + self._batches_failed)
            self._platform_state.setText(f"批次 {key} 等待上传")
        elif event == "upload_start":
            self._platform_state.setText(f"正在上传批次 {key}（{data.get('files', 0)} 个文件）")
        elif event == "upload_progress":
            self._platform_state.setText(
                f"正在上传 {data.get('file', '')}（分片 {data.get('part', 0)}/{data.get('parts', 0)}）")
        elif event == "upload_done":
            self._batches_done += 1
            self._platform_state.setText(
                f"批次 {key} 服务端已存在，已跳过" if data.get("duplicate") else f"批次 {key} 上传完成")
        elif event == "upload_failed":
            self._batches_failed += 1
            self._platform_state.setText(
                f"设备凭证失效，批次 {key} 及之后的批次不再上传" if data.get("fatal")
                else f"批次 {key} 上传失败：{data.get('reason', '')}")
        self._tile_uploaded.set_value(str(self._batches_done))
        self._tile_upload_failed.set_value(str(self._batches_failed))
        self._tile_upload_waiting.set_value(str(max(0, self._batches - self._batches_done - self._batches_failed)))

    def _on_run_end(self, data: dict) -> None:
        self._ended = True
        text, kind = REASON_TEXT.get(data["reason"], ("采集结束", "info"))
        if data.get("message"):
            text = f"{text}：{data['message']}"
        if data.get("incomplete"):
            text += "（部分成功集未能写入存储）"
        if data.get("incomplete") and not self._format_supports_resume:
            text += f"。{RLDS_HINT}"
        if self._has_platform and "uploaded_batches" in data:
            uploaded, failed, pending = (int(data.get(k, 0)) for k in
                                         ("uploaded_batches", "failed_batches", "pending_batches"))
            self._batches = max(self._batches, uploaded + failed + pending)
            self._batches_done, self._batches_failed = uploaded, failed
            self._tile_uploaded.set_value(str(uploaded))
            self._tile_upload_failed.set_value(str(failed))
            self._tile_upload_waiting.set_value(str(pending))
            if failed or pending:
                text += f"。上传：成功 {uploaded} 批，失败 {failed} 批，未上传 {pending} 批"
                kind = "danger" if failed else kind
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
