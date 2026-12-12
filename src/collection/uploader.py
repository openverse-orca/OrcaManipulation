"""批量上传：把一批本地文件作为一个批次上传到数据平台。

上传在后台守护线程中进行。``enqueue`` 只把批次放进队列；计算文件 md5、上传分片都在该
线程里完成，不占用采集控制回路。运行结束时调用 ``finish`` 等待队列中的批次上传完。

进度通过 ``sink`` 输出 ``[COLLECT]`` 事件，事件名见 ``collection.progress``。
"""
from __future__ import annotations

import hashlib
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

from collection.device_api import DeviceApiClient, DeviceApiError, StreamCamera, UploadFile
from collection.progress import (
    EVENT_UPLOAD_DONE,
    EVENT_UPLOAD_FAILED,
    EVENT_UPLOAD_PENDING,
    EVENT_UPLOAD_PROGRESS,
    EVENT_UPLOAD_START,
    EVENT_WORKER_HEARTBEAT,
    STATE_INVALID,
    STATE_OFFLINE,
    STATE_ONLINE,
    ProgressEvent,
)

logger = logging.getLogger("collection")

WORKER_HEARTBEAT_INTERVAL = 10.0     # 采集期间向平台发送心跳的间隔
DRAIN_TIMEOUT = 600.0                # 运行结束后等待队列中的批次上传完的最长时间（秒）
RETRY_DELAYS = (2.0, 5.0)            # 网络错误后的重试间隔
PROGRESS_INTERVAL = 0.25             # 上传进度事件的最小间隔（秒）
READ_CHUNK = 1024 * 1024
CREDENTIAL_INVALID_REASON = "设备凭证无效或已停用，批次未上传"


@dataclass(frozen=True)
class UploadBatch:
    """一个待上传的批次：``paths`` 中的目录 / 文件都在 ``root`` 之下。"""
    root: str
    paths: tuple[str, ...]
    format: str                       # 服务端数据格式名
    task_id: int
    episodes: int = 0
    key: str = ""                     # 批次标识，由上传器在入队时生成


@dataclass(frozen=True)
class UploadStats:
    uploaded: int = 0                 # 上传完成（含服务端判定重复而跳过）的批次数
    failed: int = 0                  # 上传失败的批次数
    pending: int = 0                 # 运行结束时仍未上传完的批次数


def collect_files(root: str, paths) -> list[UploadFile]:
    """列出批次中的普通文件并计算大小与 md5。

    ``relative_path`` 相对于 ``root``，统一使用 ``/`` 分隔；符号链接等非常规文件不计入。
    读取失败时抛出 ``OSError``。
    """
    found: list[str] = []
    for path in paths:
        found.extend(_iter_files(path))
    files: list[UploadFile] = []
    for file_path in found:
        digest = hashlib.md5()
        size = 0
        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(READ_CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                digest.update(chunk)
        relative = os.path.relpath(file_path, root).replace(os.sep, "/")
        files.append(UploadFile(relative, size, digest.hexdigest()))
    return files


def _iter_files(path: str):
    """按名称顺序列出 ``path``（文件或目录）之下的普通文件；符号链接等非常规文件不计入。"""
    if os.path.isfile(path):
        yield path
        return
    with os.scandir(path) as entries:
        for entry in sorted(entries, key=lambda e: e.name):
            if entry.is_dir(follow_symlinks=False):
                yield from _iter_files(entry.path)
            elif entry.is_file(follow_symlinks=False):
                yield entry.path


def _retryable(error: DeviceApiError) -> bool:
    """传输层失败或服务端 5xx 才重试；明确的业务拒绝重试也不会成功。"""
    return error.code is None or (error.http_status or 0) >= 500


class BatchUploader:
    """后台批量上传线程。

    Args:
        client: 设备端 API 客户端。
        task_id: 平台工单 ID。
        fmt: 服务端数据格式名。
        sink: 进度事件接收函数。
        heartbeat_interval: 心跳间隔（秒）；小于等于 0 时不发送心跳。
        sleep: 重试等待函数，测试中替换以免真实等待。
        on_heartbeat: 每次成功收到心跳响应后以其中的推流指令（当前应推流的相机）调用（在心跳线程中），
            例如据此调整推流；心跳未下发推流指令（``streams`` 缺失或为 ``None``）时不调用。
            调用失败只记录日志，不影响心跳状态。
    """

    def __init__(self, client: DeviceApiClient, task_id: int, fmt: str,
                 sink: Callable[[ProgressEvent], None], *,
                 heartbeat_interval: float = WORKER_HEARTBEAT_INTERVAL, sleep=time.sleep,
                 on_heartbeat: Callable[[tuple[StreamCamera, ...]], None] | None = None):
        self._client = client
        self._task_id = task_id
        self._format = fmt
        self._sink = sink
        self._heartbeat_interval = heartbeat_interval
        self._sleep = sleep
        self._on_heartbeat = on_heartbeat
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._enqueued = 0
        self._uploaded = 0
        self._failed = 0
        self._fatal = False
        self._closed = threading.Event()
        self._sequence = 0
        self._stamp = time.strftime("%Y%m%d%H%M%S")
        self._heartbeat_state = ""
        self._thread = threading.Thread(target=self._run, name="collection-uploader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def enqueue(self, batch: UploadBatch) -> None:
        """把批次放入上传队列。批次标识每次运行重新生成，重复上传同一批文件时服务端不会判定为重复。"""
        with self._lock:
            self._sequence += 1
            digest = hashlib.md5("|".join(batch.paths).encode("utf-8")).hexdigest()[:8]
            key = f"{self._stamp}-{self._sequence:04d}-{digest}"
            self._enqueued += 1
            pending = self._enqueued - self._uploaded - self._failed
            refused = self._fatal
            if refused:
                self._failed += 1
            else:
                self._queue.put(replace(batch, key=key))
        if refused:
            self._emit(EVENT_UPLOAD_FAILED, batch_key=key, reason=CREDENTIAL_INVALID_REASON, fatal=True)
        else:
            self._emit(EVENT_UPLOAD_PENDING, batch_key=key, pending=pending)

    def finish(self, timeout: float = DRAIN_TIMEOUT) -> UploadStats:
        """运行结束时调用：不再接收新批次，等待队列中的批次上传完（最多 ``timeout`` 秒）。"""
        self._closed.set()
        if self._thread.ident is not None:
            self._thread.join(timeout)
        with self._lock:
            return UploadStats(self._uploaded, self._failed, self._enqueued - self._uploaded - self._failed)

    def _run(self) -> None:
        next_heartbeat = time.monotonic()
        while not (self._closed.is_set() and self._queue.empty()):
            now = time.monotonic()
            if now >= next_heartbeat:
                self._heartbeat()
                next_heartbeat = time.monotonic() + self._heartbeat_interval
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process(item)
            except Exception:           # 单个批次的意外错误不应让线程退出、丢掉之后的批次
                logger.exception("上传批次 %s 时出现异常", item.key)
                self._fail(item.key, "上传过程出现异常，详见日志")

    def _heartbeat(self) -> None:
        if self._heartbeat_interval <= 0:
            return
        try:
            result = self._client.heartbeat()
            state = STATE_ONLINE
        except DeviceApiError as e:
            state = STATE_INVALID if e.credential_invalid else STATE_OFFLINE
            if e.credential_invalid:
                with self._lock:
                    self._fatal = True
        else:
            if self._on_heartbeat is not None and result.streams is not None:
                try:
                    self._on_heartbeat(result.streams)
                except Exception as e:      # 处理心跳响应出错不能影响心跳本身
                    logger.warning("处理心跳响应失败: %s", type(e).__name__)
        if state != self._heartbeat_state:
            self._heartbeat_state = state
            self._emit(EVENT_WORKER_HEARTBEAT, state=state)

    def _process(self, item: UploadBatch) -> None:
        if self._is_fatal():
            self._fail(item.key, CREDENTIAL_INVALID_REASON, fatal=True)
            return
        try:
            files = collect_files(item.root, item.paths)
        except OSError as e:
            self._fail(item.key, f"读取批次文件失败（{type(e).__name__}）")
            return
        if not files:
            self._fail(item.key, "批次中没有可上传的文件")
            return
        total_bytes = sum(f.size for f in files)
        self._emit(EVENT_UPLOAD_START, batch_key=item.key, files=len(files), bytes=total_bytes,
                   pending=self._pending_count())
        try:
            duplicate = self._upload_with_retry(item, files)
        except DeviceApiError as e:
            fatal = e.credential_invalid
            if fatal:
                with self._lock:
                    self._fatal = True
            self._fail(item.key, f"平台拒绝（错误码 {e.code}）：{e.message}" if e.code is not None else e.message,
                       fatal=fatal)
            return
        except OSError as e:
            self._fail(item.key, f"读取批次文件失败（{type(e).__name__}）")
            return
        with self._lock:
            self._uploaded += 1
        self._emit(EVENT_UPLOAD_DONE, batch_key=item.key, files=len(files), bytes=total_bytes,
                   duplicate=duplicate)

    def _upload_with_retry(self, item: UploadBatch, files: list[UploadFile]) -> bool:
        """上传一个批次；网络错误按 ``RETRY_DELAYS`` 重试。返回服务端是否判定为重复批次。"""
        last: DeviceApiError | None = None
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                return self._upload_batch(item.key, files, item.root)
            except DeviceApiError as e:
                if not _retryable(e):
                    raise
                last = e
                if attempt < len(RETRY_DELAYS):
                    self._sleep(RETRY_DELAYS[attempt])
        raise last                      # 循环至少执行一次，last 一定已被赋值

    def _upload_batch(self, key: str, files: list[UploadFile], root: str) -> bool:
        plan = self._client.create_batch(self._task_id, key, self._format, files)
        if plan.duplicate:
            return True
        by_path = {f.relative_path: f for f in files}
        for session in plan.uploads:
            file = by_path.get(session.relative_path)
            if file is None:
                raise DeviceApiError(None, None, f"平台返回了批次之外的文件的上传会话：{session.relative_path}")
            self._upload_file(key, file, root, session)
        for session in plan.uploads:
            self._client.complete(session.upload_id)
        return False

    def _upload_file(self, key: str, file: UploadFile, root: str, session) -> None:
        part_size = max(1, session.part_size)
        parts = max(1, -(-file.size // part_size))
        sent = 0
        last_emit = 0.0
        with open(os.path.join(root, file.relative_path), "rb") as f:
            for number in range(1, parts + 1):
                chunk = f.read(part_size)
                self._client.upload_part(session.upload_id, number, chunk, hashlib.md5(chunk).hexdigest())
                sent += len(chunk)
                now = time.monotonic()
                if number == parts or now - last_emit >= PROGRESS_INTERVAL:
                    self._emit(EVENT_UPLOAD_PROGRESS, batch_key=key, file=file.relative_path, part=number,
                               parts=parts, sent=sent, total=file.size)
                    last_emit = now

    def _is_fatal(self) -> bool:
        with self._lock:
            return self._fatal

    def _pending_count(self) -> int:
        with self._lock:
            return self._enqueued - self._uploaded - self._failed

    def _fail(self, key: str, reason: str, fatal: bool = False) -> None:
        with self._lock:
            self._failed += 1
        self._emit(EVENT_UPLOAD_FAILED, batch_key=key, reason=reason, fatal=fatal)

    def _emit(self, event: str, **data) -> None:
        self._sink(ProgressEvent(event, data))
