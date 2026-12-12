"""相机实时预览推流：把采集期间各相机的 H.264 码流原样转发到媒体服务器（RTSP）。

不转码：从仿真程序的本机 WebSocket 取出每一帧（12 字节帧头 + Annex-B H.264），去掉帧头后
直接封装进 RTSP。推流指令来自平台心跳（``HeartbeatResult.streams``，见 ``device_api``）：
心跳列出哪些相机就推哪些相机，列表为空即停止全部推流。

``StreamRelay`` 只含控制逻辑，取帧与输出都通过工厂注入，因此不依赖网络即可测试；
``WebSocketFrameSourceFactory`` 和 ``AvOutputFactory`` 分别是 ``websockets`` 与 PyAV 的薄封装。
所有工作都在后台守护线程中完成，调用方（心跳线程、采集主线程）不会被阻塞；线程内的异常
一律被捕获并上报，不会影响采集。推流令牌只在建立输出时才拼进地址，日志、事件与异常信息里
出现的内容都经过脱敏。
"""

from __future__ import annotations

import logging
import struct
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterator, Protocol
from urllib.parse import quote, urlsplit, urlunsplit

from collection.device_api import StreamCamera
from collection.progress import (
    EVENT_STREAM,
    STREAM_CONNECTING,
    STREAM_FAILED,
    STREAM_PUBLISHING,
    STREAM_RECONNECTING,
    STREAM_STOPPED,
    ProgressEvent,
)

logger = logging.getLogger("collection")

WS_HEADER = struct.Struct("<Qi")  # WebSocket 每条消息的帧头：<Q 时间戳（纳秒）<i 仿真步序号
RTSP_CLOCK = 90000  # RTSP 时钟：每秒的时钟数

BACKOFF_DELAYS = (0.5, 1.0, 2.0, 4.0, 8.0)  # 断线重连的退避间隔（秒），达到上限后不再增长
STOP_TIMEOUT = 5.0  # stop() 等待全部推流线程退出的最长时间（秒）
REPORT_INTERVAL = 5.0  # 推流进行中上报进度事件的最小间隔（秒）
WS_OPEN_TIMEOUT = 5.0  # 连接相机 WebSocket 的超时（秒）
WS_CLOSE_TIMEOUT = 2.0  # 关闭相机 WebSocket 时等待对端应答的时间（秒）
WS_RECV_TIMEOUT = 0.5  # 收帧超时（秒）：超时后检查是否需要停止
WS_MAX_MESSAGE = 16 * 1024 * 1024  # 单帧消息的大小上限（字节）
REDACTED = "***"

Frame = tuple[int, int, bytes]  # (timestamp_ns, step_index, annexb_bytes)


class StreamConfigError(Exception):
    """推流目标无法使用（如地址不合法）：重试也不会成功。"""


def parse_frame(message: bytes) -> Frame | None:
    """解析 WebSocket 视频消息：返回 ``(timestamp_ns, step_index, annexb_bytes)``，消息不完整时返回 ``None``。"""
    if not isinstance(message, bytes) or len(message) < WS_HEADER.size + 4:
        return None
    timestamp_ns, step_index = WS_HEADER.unpack_from(message)
    return timestamp_ns, step_index, message[WS_HEADER.size:]


def is_keyframe(annexb: bytes) -> bool:
    """Annex-B 码流是否含 IDR 帧（起始码 ``00 00 01`` 之后一个字节的低 5 位为 5）。"""
    position = 0
    while True:
        index = annexb.find(b"\x00\x00\x01", position)
        if index < 0:
            return False
        if index + 3 < len(annexb) and (annexb[index + 3] & 0x1F) == 5:
            return True
        position = index + 3


def with_credentials(url: str, token: str, user: str = "device") -> str:
    """把推流令牌拼进不含凭证的推流地址：``rtsp://host:8554/path`` → ``rtsp://user:token@host:8554/path``。

    用户名与令牌都按 URL 规则转义。地址没有主机名、已经带有凭证或令牌为空时抛 ``StreamConfigError``。
    """
    parts = urlsplit(url)
    if not parts.hostname or "@" in parts.netloc or not token:
        raise StreamConfigError("推流地址不合法或已带有凭证")
    credentials = f"{quote(user, safe='')}:{quote(token, safe='')}@"
    return urlunsplit((parts.scheme, credentials + parts.netloc, parts.path, parts.query, parts.fragment))


def redact(text: str, token: str) -> str:
    """把 ``text`` 中出现的推流令牌（原文或 URL 转义形式）替换为占位符。"""
    for secret in dict.fromkeys((token, quote(token, safe=""))):
        if secret:
            text = text.replace(secret, REDACTED)
    return text


@dataclass(frozen=True)
class RelayPacket:
    """交给输出端封装的一帧：``pts_ns`` / ``dts_ns`` 是相对首帧的时间戳（纳秒）。"""

    data: bytes
    pts_ns: int
    dts_ns: int
    is_keyframe: bool


class StreamOutput(Protocol):
    """输出端的接口：``mux`` 封装一帧，``close`` 释放连接。"""

    def mux(self, packet: RelayPacket) -> None: ...

    def close(self) -> None: ...


class TimestampPlanner:
    """把帧时间戳换算成推流时间戳：相对首帧，且严格递增。"""

    def __init__(self) -> None:
        self._base: int | None = None
        self._last = -1

    def plan(self, timestamp_ns: int, annexb: bytes) -> RelayPacket:
        if self._base is None:
            self._base = timestamp_ns
        pts = timestamp_ns - self._base
        if pts <= self._last:
            pts = self._last + 1  # 时间戳重复或回退（如仿真重置）：顺延一拍，保证单调递增
        self._last = pts
        return RelayPacket(annexb, pts, pts, is_keyframe(annexb))


def _close_quietly(target: object | None) -> None:
    """调用 ``target.close()``（如果提供）：关闭失败只记录异常类型，不影响后续流程。"""
    closer = getattr(target, "close", None)
    if closer is None:
        return
    try:
        closer()
    except Exception as error:  # 关闭失败没有补救手段
        logger.warning("streamer: 关闭 %s 失败: %s", type(target).__name__, type(error).__name__)


def _sleep_interruptibly(stop_event: threading.Event, delay: float) -> bool:
    return stop_event.wait(delay)


class _CameraJob:
    """一路相机的推流任务及其状态；状态字段只在 ``StreamRelay`` 的锁内读写。"""

    def __init__(self, camera: StreamCamera, loop: Callable[[_CameraJob], None]) -> None:
        self.camera = camera
        self.stop_event = threading.Event()
        self.planner = TimestampPlanner()
        self.thread = threading.Thread(target=loop, args=(self,), name=f"streamer-{camera.camera_name}", daemon=True)
        self.state = STREAM_CONNECTING
        self.message = ""
        self.frames = 0
        self.reconnects = 0
        self.source: object | None = None
        self.reported = 0.0
        self.published_since: float | None = None     # 本轮进入推流中的时刻（monotonic）；不在推流中时为 None

    def wanted(self) -> bool:
        return not self.stop_event.is_set()


class StreamRelay:
    """按心跳指令推流：每路相机一个后台线程，断线后按退避间隔重连。

    Args:
        frame_source_factory: 帧源工厂，参数为相机，返回 ``(timestamp_ns, step_index, annexb_bytes)``
            的迭代器；返回的迭代器可以实现 ``close()``，停止时会被调用，用来打断阻塞中的取帧。
        output_factory: 输出工厂，参数为相机，返回带 ``mux(packet)`` / ``close()`` 的输出对象。
        sink: 进度事件的接收函数，须线程安全；缺省不输出。
        backoff: 重连退避间隔（秒）。
        sleep: 可中断的等待函数 ``(stop_event, delay) -> bool``，返回 ``True`` 表示等待被打断；测试中替换。
        report_interval: 推流进行中上报进度事件的最小间隔（秒），小于等于 0 时不上报。
    """

    def __init__(
        self,
        frame_source_factory: Callable[[StreamCamera], Iterator[Frame]],
        output_factory: Callable[[StreamCamera], StreamOutput],
        sink: Callable[[object], None] | None = None,
        *,
        backoff: tuple[float, ...] = BACKOFF_DELAYS,
        sleep: Callable[[threading.Event, float], bool] = _sleep_interruptibly,
        report_interval: float = REPORT_INTERVAL,
    ) -> None:
        self._frame_sources = frame_source_factory
        self._outputs = output_factory
        self._sink = sink or (lambda event: None)
        self._backoff = tuple(backoff) or (0.0,)
        self._sleep = sleep
        self._report_interval = report_interval
        self._lock = threading.RLock()
        self._jobs: dict[str, _CameraJob] = {}
        self._stopped = False

    def apply(self, streams: tuple[StreamCamera, ...]) -> None:
        """按一次心跳更新推流列表（幂等）：新列出的相机开始推流，不再列出的相机停止推流。

        推流地址或令牌发生变化时，该相机按新的目标重新开始推流。
        """
        wanted: dict[str, StreamCamera] = {}
        for camera in streams:
            wanted.setdefault(camera.camera_name, camera)
        dropped: list[_CameraJob] = []
        with self._lock:
            if self._stopped:
                return
            for job in self._jobs.values():
                if job.wanted() and wanted.get(job.camera.camera_name) != job.camera:
                    job.stop_event.set()        # 不再列出，或推流目标已变
                    dropped.append(job)
            for job in dropped:
                self._set_state(job, STREAM_STOPPED, "平台不再要求推流")
            for name, camera in wanted.items():
                job = self._jobs.get(name)
                if job is None or not job.wanted():     # 新列出的相机，或此前已停止的相机重新列出
                    self._start(camera)
        for job in dropped:
            self._interrupt(job)

    def stop(self, timeout: float = STOP_TIMEOUT) -> None:
        """停止全部推流并等待线程退出（总共最多等 ``timeout`` 秒）；超时仍未退出的线程不再等待。"""
        deadline = time.monotonic() + timeout
        with self._lock:
            self._stopped = True
            jobs = list(self._jobs.values())
            for job in jobs:
                job.stop_event.set()
        for job in jobs:
            self._interrupt(job)
        with self._lock:
            for job in jobs:
                if job.state not in (STREAM_STOPPED, STREAM_FAILED):      # 已停止或已失败的保持原状态
                    self._set_state(job, STREAM_STOPPED, "采集已结束")
        for job in jobs:
            if job.thread.is_alive():
                job.thread.join(max(0.0, deadline - time.monotonic()))

    def status(self) -> dict[str, dict]:
        """各相机的推流状态快照：``{相机名: {"state", "frames", "elapsed", "message", "reconnects"}}``，不含令牌。

        ``elapsed`` 为本轮连续推流的时长（秒），不在推流中时为 0。
        """
        with self._lock:
            return {
                name: {"state": job.state, "frames": job.frames, "elapsed": self._elapsed(job),
                       "message": job.message, "reconnects": job.reconnects}
                for name, job in self._jobs.items()
            }

    @staticmethod
    def _elapsed(job: _CameraJob) -> float:
        return 0.0 if job.published_since is None else time.monotonic() - job.published_since

    def _start(self, camera: StreamCamera) -> None:
        job = _CameraJob(camera, self._loop)
        self._jobs[camera.camera_name] = job
        try:
            with_credentials(camera.publish_url, camera.publish_token)   # 只做校验，结果不用
        except StreamConfigError as error:      # 推流目标无法使用：不启动线程，也不再重试
            self._set_state(job, STREAM_FAILED, str(error))
            return
        self._set_state(job, STREAM_CONNECTING)
        job.thread.start()

    def _set_state(self, job: _CameraJob, state: str, message: str = "") -> None:
        """更新状态并发出事件；调用方须持有锁。"""
        job.state = state
        job.message = message
        if state == STREAM_PUBLISHING:
            if job.published_since is None:       # 状态保持不变时的上报不重置计时
                job.published_since = time.monotonic()
        else:
            job.published_since = None
        self._emit(job)

    def _transition(self, job: _CameraJob, state: str, message: str = "") -> None:
        """推流线程发起的状态变更：相机已不再需要，或状态没有变化时不做任何事。"""
        with self._lock:
            if not job.wanted() or (job.state == state and job.message == message):
                return
            self._set_state(job, state, message)

    def _emit(self, job: _CameraJob) -> None:
        try:
            self._sink(
                ProgressEvent(
                    EVENT_STREAM,
                    {
                        "camera": job.camera.camera_name,
                        "state": job.state,
                        "message": job.message,
                        "frames": job.frames,
                        "elapsed": self._elapsed(job),
                    },
                )
            )
        except Exception as error:  # 事件通道故障不能影响推流
            logger.warning("streamer: 发送推流事件失败: %s", type(error).__name__)

    def _describe(self, job: _CameraJob, error: Exception) -> str:
        """异常描述（已脱敏）：令牌可能出现在连接失败的信息里，替换后再截断。"""
        return redact(f"{type(error).__name__}: {error}", job.camera.publish_token)[:160]

    def _interrupt(self, job: _CameraJob) -> None:
        """打断线程中阻塞的取帧：帧源提供 ``close()`` 时从外部调用它。"""
        with self._lock:
            source = job.source
        _close_quietly(source)

    def _attach(self, job: _CameraJob, source: object | None) -> None:
        with self._lock:
            job.source = source
            cancelled = source is not None and not job.wanted()
        if cancelled:
            _close_quietly(source)  # 等待建立连接期间相机已被取消：建立好的连接立即关闭

    def _relay_once(self, job: _CameraJob) -> int:
        """建立一次连接并推流直到断开；返回本次连接期间封装的帧数。异常交给线程主体处理。"""
        source = self._frame_sources(job.camera)
        output = None
        muxed = 0
        try:
            self._attach(job, source)
            for timestamp_ns, _step_index, annexb in source:
                if not job.wanted():
                    break
                if output is None:
                    if not is_keyframe(annexb):  # 从第一个关键帧开始推流，中途接入的观看者才能解码
                        continue
                    output = self._outputs(job.camera)
                muxed += 1
                output.mux(job.planner.plan(timestamp_ns, annexb))
                self._note_muxed(job)
            return muxed
        finally:
            self._attach(job, None)
            _close_quietly(source)
            _close_quietly(output)

    def _note_muxed(self, job: _CameraJob) -> None:
        now = time.monotonic()
        with self._lock:
            job.frames += 1
            report = job.state != STREAM_PUBLISHING or now - job.reported >= self._report_interval
            if report:
                job.reported = now
                if job.state == STREAM_PUBLISHING:
                    self._emit(job)         # 推流进行中：周期上报已推时长
        if report:
            self._transition(job, STREAM_PUBLISHING)

    def _loop(self, job: _CameraJob) -> None:
        """推流线程主体：连接、推流、断线后按退避间隔重连，直到相机不再需要或 ``stop()``。"""
        failures = 0  # 连续失败的次数
        while job.wanted():
            try:
                muxed = self._relay_once(job)
            except Exception as error:
                if isinstance(error, StreamConfigError):
                    with self._lock:
                        if job.wanted():
                            self._set_state(job, STREAM_FAILED, self._describe(job, error))
                    return
                detail = self._describe(job, error)
                with self._lock:
                    job.reconnects += 1
                self._transition(job, STREAM_RECONNECTING, detail)
                logger.warning("streamer: 相机 %s 推流中断，将重试: %s", job.camera.camera_name, detail)
            else:
                if muxed:
                    failures = 0  # 推出过画面：连接曾经正常，退避重新计数
            # 帧源正常结束也要等退避间隔再连接。否则相机流已断（如仿真环境关闭）时，
            # 每一圈都立刻重建帧源和输出，形成空转，对象持续堆积直到内存耗尽。
            delay = self._backoff[min(failures, len(self._backoff) - 1)]
            failures += 1
            if self._sleep(job.stop_event, delay):
                break


class _WebSocketFrames:
    """一次 WebSocket 连接上的帧迭代器。

    ``close()`` 可以从任意线程调用，它的作用是置位结束标志。取帧线程发现标志后断开连接并结束
    迭代；若它正阻塞在 ``recv`` 中，最多再等 ``recv_timeout`` 秒。这样连接始终只由取帧线程
    自己关闭，不需要跨线程操作连接。
    """

    def __init__(self, websocket, recv_timeout: float) -> None:
        self._ws = websocket
        self._recv_timeout = recv_timeout
        self._closing = threading.Event()
        self._reader: int | None = None

    def __iter__(self) -> _WebSocketFrames:
        self._reader = threading.get_ident()
        return self

    def __next__(self) -> Frame:
        while not self._closing.is_set():
            try:
                message = self._ws.recv(timeout=self._recv_timeout)
            except TimeoutError:
                continue  # 这段时间没有新帧（如仿真暂停），不算断线
            frame = parse_frame(message)
            if frame is not None:
                return frame
        self._disconnect()
        raise StopIteration

    def close(self) -> None:
        self._closing.set()
        if self._reader == threading.get_ident():
            self._disconnect()  # 取帧线程自己放弃连接（不在 recv 中）：立即断开

    def _disconnect(self) -> None:
        try:
            self._ws.close()
        except Exception as error:  # 关闭握手失败不影响结束推流
            logger.warning("streamer: 关闭相机视频流失败: %s", type(error).__name__)


class WebSocketFrameSourceFactory:
    """``websockets`` 同步客户端帧源：按相机名解析本机 WebSocket 端口，连接后逐帧解析。"""

    def __init__(
        self, port_resolver: Callable[[str], int | None], host: str = "localhost", *, recv_timeout: float = WS_RECV_TIMEOUT
    ) -> None:
        self._resolve_port = port_resolver
        self._host = host
        self._recv_timeout = recv_timeout

    def __call__(self, camera: StreamCamera) -> _WebSocketFrames:
        port = self._resolve_port(camera.camera_name)
        if port is None:
            raise ConnectionRefusedError(f"相机 {camera.camera_name} 的视频流尚未就绪")
        from websockets.sync.client import connect

        websocket = connect(
            f"ws://{self._host}:{port}",
            open_timeout=WS_OPEN_TIMEOUT,
            close_timeout=WS_CLOSE_TIMEOUT,
            max_size=WS_MAX_MESSAGE,
        )
        return _WebSocketFrames(websocket, self._recv_timeout)


class AvOutput:
    """PyAV 输出：把 Annex-B H.264 帧原样封装，不转码。``url`` 含凭证，不会被记录到任何地方。"""

    def __init__(self, url: str, *, format: str = "rtsp", options: dict[str, str] | None = None) -> None:
        import av

        self._av = av
        self._container = av.open(url, "w", format=format, options=options or {})
        try:
            self._stream = self._container.add_stream("h264")
            self._stream.time_base = Fraction(1, RTSP_CLOCK)
        except Exception:
            self._container.close()
            raise

    def mux(self, packet: RelayPacket) -> None:
        time_base = self._stream.time_base
        ticks = round(Fraction(packet.pts_ns, 1_000_000_000) / time_base)
        av_packet = self._av.Packet(packet.data)
        av_packet.stream = self._stream
        av_packet.pts = av_packet.dts = ticks
        av_packet.time_base = time_base
        av_packet.is_keyframe = packet.is_keyframe
        self._container.mux(av_packet)

    def close(self) -> None:
        self._container.close()


class AvOutputFactory:
    """为每路相机建立 PyAV RTSP 输出。令牌只在这一步拼进地址，拼好的地址不会被输出到任何地方。"""

    def __init__(self, *, user: str = "device", format: str = "rtsp", options: dict[str, str] | None = None) -> None:
        self._user = user
        self._format = format
        self._options = {"rtsp_transport": "tcp"} if options is None else options

    def __call__(self, camera: StreamCamera) -> AvOutput:
        url = with_credentials(camera.publish_url, camera.publish_token, self._user)
        return AvOutput(url, format=self._format, options=self._options)
