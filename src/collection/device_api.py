"""数据平台设备端 API 客户端。

只依赖 ``requests`` 与标准库。HTTP 传输通过 ``Transport`` 接口注入，测试中用假传输对象，
不访问网络。所有接口都带 ``X-Device-Credential`` 请求头；凭证只存在于请求头中，不会出现在
异常信息和日志里。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

API_PREFIX = "/api/v1"
CREDENTIAL_HEADER = "X-Device-Credential"
PART_MD5_HEADER = "X-Part-Md5"
DEFAULT_TIMEOUT = 10.0
DEFAULT_PART_SIZE = 8 * 1024 * 1024
CREDENTIAL_INVALID = 30005


class DeviceApiError(Exception):
    """平台请求失败。

    Attributes:
        code: 服务端错误码；传输层失败或响应无法解析时为 None。
        http_status: HTTP 状态码；传输层失败时为 None。
        message: 面向用户的说明，不含凭证。
    """

    def __init__(self, code: int | None, http_status: int | None, message: str):
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.message = message

    @property
    def credential_invalid(self) -> bool:
        return self.code == CREDENTIAL_INVALID

    def __str__(self) -> str:
        return self.message


class Transport(Protocol):
    def send(self, method: str, path: str, body: bytes | None = None,
             headers: dict | None = None) -> tuple[int, bytes]:
        """发送一次请求，返回 (HTTP 状态码, 响应体)。失败时抛出 ``DeviceApiError``。"""
        ...


class RequestsTransport:
    """基于 ``requests`` 的传输实现，``requests`` 在首次请求时才导入。"""

    def __init__(self, base_url: str, timeout: float = DEFAULT_TIMEOUT):
        self._base_url = normalize_base_url(base_url)
        self._timeout = timeout
        self._session = None

    def send(self, method: str, path: str, body: bytes | None = None,
             headers: dict | None = None) -> tuple[int, bytes]:
        import requests

        if self._session is None:
            self._session = requests.Session()
        try:
            response = self._session.request(method, self._base_url + path, data=body,
                                              headers=headers or {}, timeout=self._timeout)
        except requests.RequestException as e:
            # 只保留异常类型名：requests 的异常文本可能带有完整的请求 URL
            raise DeviceApiError(None, None, f"无法连接数据平台（{type(e).__name__}）") from e
        return response.status_code, response.content


def normalize_base_url(base_url: str) -> str:
    """去掉末尾的斜杠；用户若粘贴了带 ``/api/v1`` 的地址也予以兼容。"""
    url = (base_url or "").strip().rstrip("/")
    if url.endswith(API_PREFIX):
        url = url[: -len(API_PREFIX)].rstrip("/")
    return url


@dataclass(frozen=True)
class UploadFile:
    """建会话时上报的文件信息；``relative_path`` 相对于批次根目录。"""
    relative_path: str
    size: int
    md5: str


@dataclass(frozen=True)
class UploadSession:
    """服务端为每个文件分配的上传会话。"""
    relative_path: str
    upload_id: str
    part_size: int
    max_concurrency: int


@dataclass(frozen=True)
class BatchPlan:
    duplicate: bool
    uploads: tuple[UploadSession, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class StreamCamera:
    """心跳下发的一路待推流相机：``publish_url`` 不含凭证，``publish_token`` 是推流令牌。

    ``publish_token`` 不参与 ``repr``：带令牌的对象被打印时不会泄露令牌。
    """
    camera_name: str
    publish_url: str
    publish_token: str = field(repr=False)


@dataclass(frozen=True)
class StreamSession:
    """服务端要求本设备推流的一个会话及其相机列表。"""
    session_id: str
    cameras: tuple[StreamCamera, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class HeartbeatResult:
    server_time: str = ""
    collect_task_ids: tuple[int, ...] = field(default_factory=tuple)
    streams: tuple[StreamSession, ...] = field(default_factory=tuple)     # 缺省表示心跳未下发推流指令


def parse_stream_sessions(value) -> tuple[StreamSession, ...]:
    """解析心跳中的 ``streams`` 字段；字段缺失或为 ``None`` 时返回空元组，格式不合法的条目跳过。"""
    sessions: list[StreamSession] = []
    for item in value or []:
        if not isinstance(item, dict):
            continue
        cameras: list[StreamCamera] = []
        for camera in item.get("cameras") or []:
            if not isinstance(camera, dict):
                continue
            name = _as_str(camera.get("cameraName"))
            url = _as_str(camera.get("publishUrl"))
            token = _as_str(camera.get("publishToken"))
            if name and url and token:      # 缺地址或令牌的相机无法推流，不登记
                cameras.append(StreamCamera(name, url, token))
        session_id = _as_str(item.get("sessionId"))
        if session_id and cameras:
            sessions.append(StreamSession(session_id, tuple(cameras)))
    return tuple(sessions)


@dataclass(frozen=True)
class WorkOrderSummary:
    """工单列表项。``trajectory_count`` 为 None 表示平台未设置采集数量。"""
    task_id: int
    name: str
    state: str
    trajectory_count: int | None
    trajectory_ready_count: int


@dataclass(frozen=True)
class WorkOrder:
    """工单详情；``data_config`` / ``robot_model`` / ``upload`` 保留服务端的原始字典。"""
    task_id: int
    name: str
    state: str
    trajectory_count: int | None
    trajectory_ready_count: int
    remaining_count: int
    steps: tuple[dict, ...]
    data_config: dict
    camera_names: tuple[str, ...]
    robot_model: dict | None
    upload: dict


def _decode(status: int, raw: bytes) -> object:
    """解析统一响应体 ``{"code": 0, "message": "ok", "data": ...}``，失败时抛 ``DeviceApiError``。"""
    if not raw:
        raise DeviceApiError(None, status, f"数据平台返回了空响应（HTTP {status}）")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise DeviceApiError(None, status, f"数据平台响应无法解析（HTTP {status}）") from e
    if not isinstance(payload, dict) or "code" not in payload:
        raise DeviceApiError(None, status, f"数据平台响应格式不正确（HTTP {status}）")
    code = payload.get("code")
    if not isinstance(code, int) or isinstance(code, bool):
        raise DeviceApiError(None, status, "数据平台响应中的错误码格式不正确")
    if not 200 <= status < 300 or code != 0:
        raise DeviceApiError(code, status, str(payload.get("message") or f"请求失败（错误码 {code}）"))
    return payload.get("data")


def _as_int(value, default: int) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _as_task_id(value) -> int | None:
    # 平台把 long 型 ID 序列化为字符串（避免 JS 精度丢失），这里还原成整数
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _as_str(value) -> str:
    return value if isinstance(value, str) else ""


class DeviceApiClient:
    """设备端接口：心跳、工单列表 / 详情、建批次上传会话、上传分片、完成上传。"""

    def __init__(self, credential: str, transport: Transport):
        if not credential:
            raise ValueError("设备凭证不能为空")
        self._credential = credential
        self._transport = transport

    def _call(self, method: str, path: str, payload=None, body: bytes | None = None,
              extra_headers: dict | None = None):
        headers = {CREDENTIAL_HEADER: self._credential}
        if extra_headers:
            headers.update(extra_headers)
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")
        elif body is not None:
            headers.setdefault("Content-Type", "application/octet-stream")
        try:
            status, raw = self._transport.send(method, path, body, headers)
        except DeviceApiError:
            raise
        except OSError as e:
            raise DeviceApiError(None, None, f"无法连接数据平台（{type(e).__name__}）") from e
        return _decode(status, raw)

    def heartbeat(self) -> HeartbeatResult:
        data = self._call("POST", "/api/v1/devices/heartbeat", payload={})
        if not isinstance(data, dict):
            return HeartbeatResult()
        ids = [i for i in data.get("collectTaskIds") or [] if isinstance(i, int) and not isinstance(i, bool)]
        return HeartbeatResult(_as_str(data.get("serverTime")), tuple(ids),
                               parse_stream_sessions(data.get("streams")))

    def list_work_orders(self) -> list[WorkOrderSummary]:
        data = self._call("GET", "/api/v1/device/collect-tasks")
        if not isinstance(data, list):
            raise DeviceApiError(None, None, "工单列表格式不正确")
        return [_summary(item) for item in data if isinstance(item, dict)]

    def get_work_order(self, task_id: int) -> WorkOrder:
        data = self._call("GET", f"/api/v1/device/collect-tasks/{task_id}")
        if not isinstance(data, dict):
            raise DeviceApiError(None, None, "工单详情格式不正确")
        data_config = data.get("dataConfig") if isinstance(data.get("dataConfig"), dict) else {}
        # 相机在 dataConfig.camera 下（接口契约 §3.1）；兼容早期放在顶层的写法
        camera = data_config.get("camera") if isinstance(data_config.get("camera"), dict) else {}
        if not camera and isinstance(data.get("camera"), dict):
            camera = data["camera"]
        robot_model = data.get("robotModel") if isinstance(data.get("robotModel"), dict) else None
        upload = data.get("upload") if isinstance(data.get("upload"), dict) else {}
        steps = tuple(s for s in data.get("steps") or [] if isinstance(s, dict))
        names = camera.get("cameraNames") or []
        return WorkOrder(
            task_id=_as_task_id(data.get("taskId")),
            name=_as_str(data.get("name")),
            state=_as_str(data.get("state")),
            trajectory_count=data.get("trajectoryCount"),
            trajectory_ready_count=_as_int(data.get("trajectoryReadyCount"), 0),
            remaining_count=_as_int(data.get("remainingTrajectoryCount"), 0),
            steps=steps,
            data_config=data_config,
            camera_names=tuple(_as_str(n) for n in names),
            robot_model=robot_model,
            upload=upload,
        )

    def create_batch(self, task_id: int, batch_key: str, fmt: str, files: list[UploadFile]) -> BatchPlan:
        payload = {
            "batchKey": batch_key,
            "format": fmt,
            "files": [{"relativePath": f.relative_path, "fileSize": f.size, "md5": f.md5} for f in files],
        }
        data = self._call("POST", f"/api/v1/device/collect-tasks/{task_id}/uploads", payload=payload)
        if not isinstance(data, dict):
            raise DeviceApiError(None, None, "建上传会话的响应格式不正确")
        sessions = []
        for item in data.get("uploads") or []:
            if not isinstance(item, dict):
                continue
            sessions.append(UploadSession(
                relative_path=_as_str(item.get("relativePath")),
                upload_id=str(item.get("uploadId", "")),
                part_size=_as_int(item.get("partSize"), DEFAULT_PART_SIZE) or DEFAULT_PART_SIZE,
                max_concurrency=_as_int(item.get("maxConcurrency"), 1),
            ))
        return BatchPlan(duplicate=data.get("duplicate") is True, uploads=tuple(sessions))

    def upload_part(self, upload_id: str, part_number: int, data: bytes, md5: str) -> None:
        self._call("PUT", f"/api/v1/device/uploads/{upload_id}/parts/{part_number}", body=data,
                   extra_headers={PART_MD5_HEADER: md5})

    def complete(self, upload_id: str) -> None:
        self._call("POST", f"/api/v1/device/uploads/{upload_id}/complete")


def _summary(item: dict) -> WorkOrderSummary:
    return WorkOrderSummary(
        task_id=_as_task_id(item.get("taskId")),
        name=_as_str(item.get("name")),
        state=_as_str(item.get("state")),
        trajectory_count=item.get("trajectoryCount"),
        trajectory_ready_count=_as_int(item.get("trajectoryReadyCount"), 0),
    )
