"""界面进程与数据平台的心跳。

后台线程按固定间隔发送心跳，并通过 Qt 信号把状态变化交给界面。心跳只在没有采集运行时
发送（采集运行期间由采集子进程自己发送）；每次心跳后刷新工单列表。工单详情的网络请求也由
这个线程执行，界面线程不等待网络。
"""
from __future__ import annotations

import queue
import threading
import time

from PySide6.QtCore import QObject, Signal

from collection.device_api import DeviceApiClient, DeviceApiError, RequestsTransport
from collection.platform_settings import PlatformSettingsError, load_credentials, load_settings

HEARTBEAT_INTERVAL = 30.0

STATE_UNCONFIGURED = "unconfigured"
STATE_ONLINE = "online"
STATE_OFFLINE = "offline"
STATE_INVALID = "invalid"
STATE_TEXT = {
    STATE_UNCONFIGURED: "未配置",
    STATE_ONLINE: "在线",
    STATE_OFFLINE: "离线",
    STATE_INVALID: "凭证无效",
}
_BEAT = ("beat", None)


def default_client(credential_id: str = "") -> DeviceApiClient | None:
    """根据本地平台设置和设备凭证创建客户端；未填写服务器地址或没有任何设备凭证时返回 None。

    ``credential_id`` 为空或对应的凭证已不存在时使用第一份设备凭证。
    """
    try:
        settings = load_settings()
        credentials = load_credentials()
    except PlatformSettingsError:
        return None
    credential = next((item for item in credentials if item.id == credential_id), None)
    if credential is None and credentials:
        credential = credentials[0]
    if not settings.base_url or credential is None:
        return None
    try:
        return DeviceApiClient(credential.credential, RequestsTransport(settings.base_url))
    except ValueError:                           # 凭证为空等无效取值：按未配置处理
        return None


class PlatformService(QObject):
    """平台心跳与工单数据源。``state_changed`` 的参数为（状态, 说明）。"""

    state_changed = Signal(str, str)
    work_orders_changed = Signal(object)      # list[WorkOrderSummary]
    order_loaded = Signal(object)             # WorkOrder
    order_failed = Signal(int, str)           # 工单 ID, 失败原因
    device_name_changed = Signal(str)         # 当前设备凭证对应的设备在平台上的名称（服务端下发时才有）

    def __init__(self, client_factory=None, interval: float = HEARTBEAT_INTERVAL, parent=None):
        super().__init__(parent)
        self._factory = client_factory or default_client
        self._interval = interval
        self._lock = threading.Lock()
        self._client: DeviceApiClient | None = None
        self._state = STATE_UNCONFIGURED
        self._note = ""
        self._orders: list = []
        self._device_name = ""
        self._start_error: DeviceApiError | None = None
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._paused = threading.Event()

    # ---------- 生命周期 ----------
    def start(self, client_factory=None) -> None:
        """读取平台设置并启动心跳线程；之后调用用于在设置变更后重新加载。

        ``client_factory`` 给出时替换客户端的创建方式，用于切换心跳所用的设备凭证。
        """
        if client_factory is not None:
            self._factory = client_factory
        try:
            client, error = self._factory(), None
        except DeviceApiError as e:
            client, error = None, e
        with self._lock:
            self._client = client
            self._device_name = ""                 # 新客户端对应的设备名称要等它自己的心跳下发
            self._start_error = error
            if client is None:
                self._orders = []
        if client is None:
            self.work_orders_changed.emit([])
            if error is None:
                self._set_state(STATE_UNCONFIGURED, "")
            else:
                self._report_error(error)
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="platform-heartbeat", daemon=True)
            self._thread.start()
        self.request_beat()

    def stop(self) -> None:
        """窗口关闭前调用：停止线程，之后不再发出信号。"""
        with self._lock:
            self._stop.set()
        thread = self._thread
        if thread is not None:
            self._jobs.put(_BEAT)
            thread.join(timeout=5.0)

    def pause(self) -> None:
        """采集运行期间暂停界面心跳。"""
        self._paused.set()

    def resume(self) -> None:
        """采集结束后恢复心跳，并立即发送一次。"""
        self._paused.clear()
        self.request_beat()

    def request_beat(self) -> None:
        self._jobs.put(_BEAT)

    def request_order(self, task_id: int) -> None:
        self._jobs.put(("order", task_id))

    # ---------- 查询（供界面线程读取） ----------
    def state(self) -> tuple[str, str]:
        with self._lock:
            return self._state, self._note

    def work_orders(self) -> list:
        with self._lock:
            return list(self._orders)

    # ---------- 后台线程 ----------
    def _run(self) -> None:
        next_beat = 0.0
        while not self._stop.is_set():
            if self._paused.is_set():
                # 暂停期间不设超时地等待，直到恢复、停止或新任务到来；否则下面的等待会退化成空转
                try:
                    job = self._jobs.get()
                except queue.Empty:
                    job = None
            else:
                try:
                    job = self._jobs.get(timeout=max(0.0, next_beat - time.monotonic()))
                except queue.Empty:
                    job = None
            if job is not None:
                if job[0] == "order":
                    self._load_order(job[1])
                else:
                    next_beat = 0.0                  # 手动请求心跳
            if time.monotonic() >= next_beat and not self._paused.is_set():
                self._beat()
                next_beat = time.monotonic() + self._interval

    def _beat(self) -> None:
        client = self._client_snapshot()
        if client is None:
            if self._start_error is None:
                self._set_state(STATE_UNCONFIGURED, "")
            else:
                self._report_error(self._start_error)   # 创建客户端失败：保持离线，线程继续
            return
        try:
            result = client.heartbeat()
        except DeviceApiError as e:
            self._report_error(e)
            return
        if client is not self._client_snapshot():
            return                                 # 请求期间客户端已被替换：结果属于上一份设备凭证
        if result.device_name and result.device_name != self._device_name:
            self._device_name = result.device_name
            self._emit(self.device_name_changed, result.device_name)
        self._set_state(STATE_ONLINE, "")
        # 每次心跳都重新拉取：已完成的集数随上传与校验变化，而工单 ID 集合通常不变，
        # 只按 ``collectTaskIds`` 是否变化来判断会让列表一直停在旧数字
        self._load_orders(client)

    def _load_orders(self, client: DeviceApiClient) -> None:
        try:
            orders = client.list_work_orders()
        except DeviceApiError as e:
            if e.credential_invalid:
                self._report_error(e)
            else:
                # 心跳刚成功，平台仍在线：保留上次的工单列表，只在说明里提示，下一次心跳自动重试
                self._set_state(STATE_ONLINE, f"工单列表刷新失败：{e.message}")
            return
        with self._lock:
            self._orders = list(orders)
        self._emit(self.work_orders_changed, list(orders))

    def _load_order(self, task_id: int) -> None:
        client = self._client_snapshot()
        if client is None:
            return
        try:
            order = client.get_work_order(task_id)
        except DeviceApiError as e:
            self._report_error(e)
            self._emit(self.order_failed, task_id, e.message)
            return
        self._emit(self.order_loaded, order)

    def _emit(self, signal, *args) -> None:
        """从后台线程发信号；线程被要求停止后不再发出。"""
        with self._lock:
            stopped = self._stop.is_set()
        if not stopped:
            signal.emit(*args)

    def _client_snapshot(self) -> DeviceApiClient | None:
        with self._lock:
            return self._client

    def _report_error(self, error: DeviceApiError) -> None:
        state = STATE_INVALID if error.credential_invalid else STATE_OFFLINE
        self._set_state(state, error.message)

    def _set_state(self, state: str, note: str) -> None:
        with self._lock:
            changed = (state, note) != (self._state, self._note)
            self._state, self._note = state, note
            stopped = self._stop.is_set()
        if changed and not stopped:
            self.state_changed.emit(state, note)
