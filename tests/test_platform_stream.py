"""相机实时预览推流的测试：控制逻辑用假帧源 / 假输出，不访问外部网络。

其中两项使用真实组件：本机起一个 WebSocket 服务，验证 ``websockets`` 帧源与端口解析的完整链路；
以及用真实 PyAV 把帧写入临时容器，验证不转码的封装。

运行方式::

    PYTHONPATH=src python -m pytest tests/test_platform_stream.py -q
"""
import json
import os
import struct
import sys
import threading
import time

import pytest

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from collection.config import CollectionConfig, PlatformConfig  # noqa: E402
from collection.device_api import DeviceApiClient, HeartbeatResult, StreamCamera, parse_stream_cameras  # noqa: E402
from collection.progress import (  # noqa: E402
    EVENT_STREAM,
    EVENT_WORKER_HEARTBEAT,
    STREAM_CONNECTING,
    STREAM_FAILED,
    STREAM_PUBLISHING,
    STREAM_RECONNECTING,
    STREAM_STOPPED,
    ProgressEvent,
)
from collection.runner import CollectionRunner  # noqa: E402
from collection.streamer import (  # noqa: E402
    AvOutput,
    AvOutputFactory,
    StreamConfigError,
    StreamRelay,
    TimestampPlanner,
    WebSocketFrameSourceFactory,
    is_keyframe,
    parse_frame,
    redact,
    with_credentials,
)
from collection.uploader import BatchUploader  # noqa: E402

TOKEN = "s3cr3t-tok@en"
CAMERA = StreamCamera("cam_head", "rtsp://127.0.0.1:8554/d1s2/cam_head", TOKEN)
CAMERAS = (CAMERA,)


def nal(nal_type: int, payload: bytes = b"\x01\x02") -> bytes:
    return b"\x00\x00\x00\x01" + bytes([nal_type]) + payload


KEYFRAME = nal(9, b"AUD") + nal(7, b"SPS") + nal(8, b"PPS") + nal(5, b"IDR-DATA")   # 关键帧：AUD + SPS + PPS + IDR
FRAME = nal(9, b"AUD") + nal(1, b"P-DATA")                                        # 普通帧


def wait_until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "等待条件超时"
        time.sleep(0.005)


_RELAYS: list = []


def track(relay):
    """登记推流器，测试结束后统一停止。"""
    _RELAYS.append(relay)
    return relay


@pytest.fixture(autouse=True)
def _stop_relays_after_test():
    """测试结束后停掉全部推流线程：断言失败时线程不会留下来空转、持续堆积对象。"""
    yield
    for relay in _RELAYS:
        relay.stop(timeout=2.0)
    _RELAYS.clear()


@pytest.fixture(scope="session", autouse=True)
def _no_streamer_thread_survives_the_session():
    """全部测试结束时不得还有推流线程在运行。"""
    deadline = time.monotonic() + 15.0
    while _streamer_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _streamer_threads() == [], "推流线程未退出"


def _streamer_threads() -> list:
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("streamer-")]


def states(events: list, camera: str = "cam_head") -> list:
    return [e.data["state"] for e in events if e.event == EVENT_STREAM and e.data["camera"] == camera]


def last_message(events: list, camera: str = "cam_head") -> str:
    return [e.data["message"] for e in events if e.event == EVENT_STREAM and e.data["camera"] == camera][-1]


class FakeSource:
    """假帧源：依次给出 ``frames`` 中的 ``(timestamp_ns, annexb)``，产完后阻塞等待 ``close()``。"""

    def __init__(self, frames):
        self.frames = frames
        self.release = threading.Event()
        self.closed = False
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= len(self.frames):
            self.release.wait(10)              # 没有新帧：阻塞，模拟等待相机出图
            raise StopIteration
        timestamp_ns, annexb = self.frames[self.index]
        self.index += 1
        return timestamp_ns, self.index, annexb

    def close(self):
        self.closed = True
        self.release.set()


class FakeOutput:
    def __init__(self):
        self.packets = []
        self.closed = False
        self.mux_error = None

    def mux(self, packet):
        if self.mux_error is not None:
            raise self.mux_error
        self.packets.append(packet)

    def close(self):
        self.closed = True


class Harness:
    """把帧源、输出、事件和退避等待都记下来的 ``StreamRelay``。"""

    def __init__(self, frames=None, sink=None):
        self.events = []
        self.sources = []
        self.outputs = []
        self.delays = []
        self.source_error = None
        self.mux_error = None
        self.frames = frames or []
        self.relay = track(StreamRelay(self._source, self._output, sink or self.events.append, sleep=self._sleep))

    def _sleep(self, stop_event, delay):
        time.sleep(0.002)                    # 仍然不按退避间隔等待，但让出 CPU，线程不会全速空转
        self.delays.append(delay)
        return stop_event.is_set()

    def _source(self, camera):
        if self.source_error is not None:
            raise self.source_error
        self.sources.append(FakeSource(self.frames))
        return self.sources[-1]

    def _output(self, camera):
        self.outputs.append(FakeOutput())
        self.outputs[-1].mux_error = self.mux_error
        return self.outputs[-1]

    def apply(self, cameras=CAMERAS):
        self.relay.apply(cameras)

    def stop(self):
        self.relay.stop()


# ---------- 纯函数 ----------


def test_parse_frame_strips_the_12_byte_header():
    message = struct.pack("<Qi", 1_500_000_000, 42) + KEYFRAME
    assert parse_frame(message) == (1_500_000_000, 42, KEYFRAME)
    assert parse_frame(struct.pack("<Qi", 1, 1) + b"\x00\x00") is None      # 不够一个起始码
    assert parse_frame(b"") is None
    assert parse_frame("text") is None                                    # 文本消息不是视频帧


def test_is_keyframe_scans_nal_units():
    assert is_keyframe(KEYFRAME)                 # IDR 在 AUD / SPS / PPS 之后
    assert is_keyframe(nal(5))
    assert not is_keyframe(FRAME)
    assert not is_keyframe(nal(7) + nal(8))      # 只有参数集，没有 IDR
    assert not is_keyframe(b"")
    assert not is_keyframe(b"\x00\x00\x00\x01")    # 起始码后面没有字节，不能越界


def test_with_credentials_inserts_escaped_token():
    url = with_credentials("rtsp://media.example:8554/d1s2/cam_head", "a@b:/?", "dev")
    assert url == "rtsp://dev:a%40b%3A%2F%3F@media.example:8554/d1s2/cam_head"
    assert with_credentials("rtsp://[::1]:8554/x", "t", "u") == "rtsp://u:t@[::1]:8554/x"
    for bad in ("rtsp:///path", "rtsp://u:t@host/x", ""):
        with pytest.raises(StreamConfigError):
            with_credentials(bad, TOKEN)
    with pytest.raises(StreamConfigError):
        with_credentials("rtsp://host/x", "")


def test_redact_removes_token_in_both_spellings():
    assert redact(f"open rtsp://device:{TOKEN}@host/x failed", TOKEN) == "open rtsp://device:***@host/x failed"
    assert redact(f"open rtsp://device:{TOKEN.replace('@', '%40')}@host/x", TOKEN) == "open rtsp://device:***@host/x"
    assert redact("no secret here", TOKEN) == "no secret here"


def test_timestamps_are_relative_to_first_frame_and_monotonic():
    planner = TimestampPlanner()
    first = planner.plan(10_000_000_000, KEYFRAME)
    second = planner.plan(10_033_366_666, FRAME)
    third = planner.plan(10_033_366_666, FRAME)         # 时间戳重复：顺延一拍
    fourth = planner.plan(9_000_000_000, KEYFRAME)     # 时间戳回退：仍保持单调
    assert [p.pts_ns for p in (first, second, third, fourth)] == [0, 33_366_666, 33_366_667, 33_366_668]
    assert all(p.pts_ns == p.dts_ns for p in (first, second, third, fourth))
    assert [p.is_keyframe for p in (first, second, third, fourth)] == [True, False, False, True]


# ---------- 心跳解析 ----------


class StreamClient:
    """按 ``payload`` 回应心跳的假平台客户端；``calls`` 记录已收到的心跳次数。"""

    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def heartbeat(self):
        self.calls += 1
        return HeartbeatResult("2026-12-11T15:30:00", (7,), self.payload)


OMITTED = object()      # 心跳响应不带 ``streams`` 字段


class FakeTransport:
    def __init__(self, streams):
        self.streams = streams

    def send(self, method, path, body=None, headers=None):
        data = {"serverTime": "2026-12-11T15:30:00", "collectTaskIds": [7]}
        if self.streams is not OMITTED:
            data["streams"] = self.streams
        return 200, json.dumps({"code": 0, "message": "ok", "data": data}).encode("utf-8")


def test_parse_stream_cameras_reads_the_flat_list_and_skips_malformed_entries():
    assert parse_stream_cameras([
        None,                                                           # null 条目：跳过
        "junk",                                                         # 不是对象：跳过
        {"cameraName": "c", "publishUrl": "rtsp://h/x", "publishToken": "t"},
        {"cameraName": "no_url", "publishToken": "x"},                 # 缺地址：跳过
        {"cameraName": "no_token", "publishUrl": "rtsp://h/x"},        # 缺令牌：跳过
        {"publishUrl": "rtsp://h/x", "publishToken": "t"},             # 缺相机名：跳过
        {"cameraName": 5, "publishUrl": "rtsp://h/x", "publishToken": "t"},     # 字段类型不对：跳过
    ]) == (StreamCamera("c", "rtsp://h/x", "t"),)


def test_parse_stream_cameras_distinguishes_an_empty_list_from_no_instruction():
    assert parse_stream_cameras([]) == ()                       # 空列表：停止全部推流
    for value in (None, "junk", {}, {"cameraName": "c"}, 0, False):   # 缺失、null 或不是列表：未下发指令
        assert parse_stream_cameras(value) is None


def test_heartbeat_streams_are_optional_and_tolerate_bad_entries():
    for transport in (FakeTransport(OMITTED), FakeTransport(None)):      # 字段缺失或为 null：保持当前推流
        assert DeviceApiClient("credential", transport).heartbeat().streams is None
    assert DeviceApiClient("credential", FakeTransport([])).heartbeat().streams == ()
    assert DeviceApiClient("credential", FakeTransport("junk")).heartbeat().streams is None

    result = DeviceApiClient("credential", FakeTransport([
        {"cameraName": "cam_head", "publishUrl": "rtsp://host:8554/d1s2/cam_head", "publishToken": TOKEN},
        {"cameraName": "cam_wrist", "publishUrl": "rtsp://host:8554/d1s2/cam_wrist", "publishToken": "wrist"},
        {"cameraName": "no_url", "publishToken": "x"},                  # 缺地址：跳过
        "junk",                                                       # 不是对象：跳过
    ])).heartbeat()
    assert (result.server_time, result.collect_task_ids) == ("2026-12-11T15:30:00", (7,))
    assert result.streams == (StreamCamera("cam_head", "rtsp://host:8554/d1s2/cam_head", TOKEN),
                              StreamCamera("cam_wrist", "rtsp://host:8554/d1s2/cam_wrist", "wrist"))


def test_stream_objects_never_print_the_token():
    camera = StreamCamera("cam_head", "rtsp://host:8554/x", TOKEN)
    for holder in (camera, HeartbeatResult("t", (7,), (camera,))):
        assert TOKEN not in repr(holder)
        assert TOKEN not in str(holder)
        assert "cam_head" in repr(holder)


# ---------- 推流控制逻辑 ----------


def test_relay_starts_at_first_keyframe_and_derives_timestamps_from_frames():
    harness = Harness([(1_000_000_000, FRAME), (1_033_366_666, KEYFRAME), (1_067_333_333, FRAME),
                        (1_100_700_000, FRAME)])
    harness.apply()
    wait_until(lambda: harness.outputs and len(harness.outputs[0].packets) == 3)

    packets = harness.outputs[0].packets
    assert [p.data for p in packets] == [KEYFRAME, FRAME, FRAME]      # 首个关键帧之前的帧不推
    assert [p.pts_ns for p in packets] == [0, 33_966_667, 67_333_334]  # 由帧时间戳换算，相对首个关键帧
    assert [p.is_keyframe for p in packets] == [True, False, False]
    assert all(p.pts_ns == p.dts_ns for p in packets)
    assert states(harness.events) == [STREAM_CONNECTING, STREAM_PUBLISHING]
    status = harness.relay.status()
    assert {k: v for k, v in status["cam_head"].items() if k != "elapsed"} == {
        "state": STREAM_PUBLISHING, "frames": 3, "message": "", "reconnects": 0}
    assert status["cam_head"]["elapsed"] >= 0
    # 推流进行中会周期上报，界面据此显示已推时长
    wait_until(lambda: len(states(harness.events)) >= 3)
    assert set(states(harness.events)) == {STREAM_CONNECTING, STREAM_PUBLISHING}

    harness.stop()
    assert states(harness.events)[:2] == [STREAM_CONNECTING, STREAM_PUBLISHING]
    assert states(harness.events)[-1] == STREAM_STOPPED
    assert harness.sources[0].closed and harness.outputs[0].closed
    assert harness.relay.status()["cam_head"]["state"] == STREAM_STOPPED
    assert TOKEN not in json.dumps([e.data for e in harness.events])


def test_apply_is_idempotent_and_stops_cameras_missing_from_later_heartbeats():
    harness = Harness([(1_000_000_000, KEYFRAME)])
    harness.apply()
    wait_until(lambda: states(harness.events) == [STREAM_CONNECTING, STREAM_PUBLISHING])
    before = (len(harness.sources), len(harness.events))
    harness.apply()                                     # 同一份心跳重复到达：什么都不做
    harness.apply(list(CAMERAS))
    time.sleep(0.05)
    assert (len(harness.sources), len(harness.events)) == before

    wrist = StreamCamera("cam_wrist", "rtsp://127.0.0.1:8554/d1s2/cam_wrist", "wrist")
    harness.apply((wrist,))                             # cam_head 从心跳中消失
    assert states(harness.events) == [STREAM_CONNECTING, STREAM_PUBLISHING, STREAM_STOPPED]
    assert harness.sources[0].closed                     # 立即打断阻塞中的取帧
    wait_until(lambda: harness.outputs[0].closed)
    wait_until(lambda: states(harness.events, "cam_wrist")[-1:] == [STREAM_PUBLISHING])

    harness.apply(())                                    # 心跳下发空列表：全部停止
    wait_until(lambda: states(harness.events, "cam_wrist")[-1:] == [STREAM_STOPPED])
    assert harness.sources[1].closed
    harness.stop()
    harness.apply()                                      # 停止之后到达的心跳不再启动推流
    time.sleep(0.05)
    assert len(harness.sources) == 2
    assert {name: s["state"] for name, s in harness.relay.status().items()} == {
        "cam_head": STREAM_STOPPED, "cam_wrist": STREAM_STOPPED}


def test_relay_reconnects_with_bounded_backoff_and_redacts_the_token():
    harness = Harness()
    harness.source_error = OSError(f"refused rtsp://device:{TOKEN}@127.0.0.1:8554/x")
    harness.apply()
    wait_until(lambda: len(harness.delays) >= 9)
    assert harness.delays[:9] == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0, 8.0, 8.0, 8.0]   # 有上限的退避
    assert max(harness.delays) == 8.0
    assert set(states(harness.events)) == {STREAM_CONNECTING, STREAM_RECONNECTING}
    assert last_message(harness.events).startswith("OSError: refused ")
    dumped = json.dumps([e.data for e in harness.events])
    assert TOKEN not in dumped and "***" in dumped

    harness.source_error = None
    harness.frames = [(5_000_000_000, KEYFRAME)]
    wait_until(lambda: harness.relay.status()["cam_head"]["state"] == STREAM_PUBLISHING)
    status = harness.relay.status()["cam_head"]
    assert status["reconnects"] >= 9 and status["frames"] == 1 and status["message"] == ""
    harness.stop()
    assert states(harness.events)[-3:] == [STREAM_RECONNECTING, STREAM_PUBLISHING, STREAM_STOPPED]


def test_unusable_publish_url_fails_without_retrying():
    events, delays, sources = [], [], []
    camera = StreamCamera("cam_head", "media:8554/no-host", TOKEN)
    relay = track(StreamRelay(lambda c: sources.append(c) or iter(()), AvOutputFactory(), events.append,
                              sleep=lambda stop_event, delay: delays.append(delay) or False))
    relay.apply((camera,))
    assert relay.status()["cam_head"]["state"] == STREAM_FAILED   # 目标不合法：立即失败
    time.sleep(0.05)
    assert delays == [] and sources == []                         # 不取帧、不重试
    assert states(events) == [STREAM_FAILED]
    assert TOKEN not in json.dumps([e.data for e in events])
    relay.stop()
    assert states(events)[-1] == STREAM_FAILED                    # 已失败的相机不会被改写成 stopped


def test_relay_keeps_working_when_output_or_event_sink_raises():
    events, sent = [], []

    def flaky_sink(event):
        sent.append(event)
        if len(sent) % 4 == 1:                     # 第 1、5、9… 个事件发送失败
            raise OSError("事件通道已关闭")
        events.append(event)

    harness = Harness([(1_000_000_000, KEYFRAME), (1_033_366_666, FRAME)], sink=flaky_sink)
    harness.mux_error = RuntimeError(f"rtsp://device:{TOKEN}@host/x broke")
    harness.apply()
    wait_until(lambda: STREAM_RECONNECTING in states(events))   # 自定义 sink 收到的事件记在 events 里
    wait_until(lambda: harness.outputs[0].closed)

    harness.mux_error = None
    wait_until(lambda: harness.relay.status()["cam_head"]["state"] == STREAM_PUBLISHING)
    wait_until(lambda: len(harness.outputs[-1].packets) == 2)
    # 出错的输出不会被重用：清除故障之前，重试还会新建若干个同样出错的输出，两帧落在最后那个输出里
    counts = [len(output.packets) for output in harness.outputs]
    assert counts[0] == 0 and len(counts) > 1 and counts[-1] == 2
    harness.stop()
    assert TOKEN not in json.dumps([e.data for e in sent])         # 发出去的事件都不含令牌
    assert states(events)[-3:] == [STREAM_RECONNECTING, STREAM_PUBLISHING, STREAM_STOPPED]


def test_apply_and_stop_do_not_block_on_a_stuck_source():
    """帧源阻塞在取帧中且不提供 ``close()`` 时，``apply`` / ``stop`` 仍然按时返回。"""
    entered = threading.Event()
    stuck = threading.Event()

    class StuckSource:
        def __iter__(self):
            return self

        def __next__(self):
            entered.set()
            stuck.wait(10)                # 模拟取帧卡住且无法打断
            raise StopIteration

    relay = track(StreamRelay(lambda camera: StuckSource(), lambda camera: FakeOutput(), lambda event: None))
    started = time.monotonic()
    relay.apply(CAMERAS)
    try:
        wait_until(entered.is_set)
        relay.apply(())
        relay.stop(timeout=0.3)
        assert time.monotonic() - started < 3
        assert relay.status()["cam_head"]["state"] == STREAM_STOPPED
    finally:
        stuck.set()                       # 断言失败也要放行卡住的帧源，推流线程才会退出


# ---------- 与上传器、运行器的衔接 ----------


def test_uploader_hands_heartbeat_streams_to_the_relay():
    client = StreamClient(CAMERAS)
    harness = Harness([(1_000_000_000, KEYFRAME)])
    events, applied = [], []

    def on_heartbeat(cameras):
        applied.append(cameras)
        harness.relay.apply(cameras)

    uploader = BatchUploader(client, 7, "HDF5", events.append, heartbeat_interval=0.02, on_heartbeat=on_heartbeat)
    uploader.start()
    try:
        wait_until(lambda: harness.relay.status().get("cam_head", {}).get("state") == STREAM_PUBLISHING)
        beating = client.calls
        client.payload = None                                 # 心跳不再带 streams：保持当前推流
        wait_until(lambda: client.calls >= beating + 3)
        assert harness.relay.status()["cam_head"]["state"] == STREAM_PUBLISHING
        client.payload = ()                                   # 心跳下发空列表：停止全部推流
        wait_until(lambda: harness.relay.status()["cam_head"]["state"] == STREAM_STOPPED)
        assert len(harness.sources) == 1                    # 心跳反复到达，同一路相机只启动一次
        assert applied[-1] == () and None not in applied       # 未下发推流指令的心跳不调用处理函数
    finally:
        uploader.finish(2)
        harness.stop()
    assert [e.data["state"] for e in events if e.event == EVENT_WORKER_HEARTBEAT] == ["online"]
    assert harness.sources[0].closed


def test_first_heartbeat_is_sent_as_soon_as_the_uploader_starts():
    """采集开始后的第一次心跳立即发出，不等一个心跳间隔：推流指令随第一次心跳到达。"""
    client = StreamClient(CAMERAS)
    harness = Harness([(1_000_000_000, KEYFRAME)])
    uploader = BatchUploader(client, 7, "HDF5", lambda event: None, heartbeat_interval=3600,
                             on_heartbeat=harness.relay.apply)
    uploader.start()
    try:
        wait_until(lambda: harness.relay.status().get("cam_head", {}).get("state") == STREAM_PUBLISHING)
        assert client.calls == 1
    finally:
        uploader.finish(2)
        harness.stop()


def test_uploader_survives_a_broken_heartbeat_handler():
    def broken(result):
        raise RuntimeError("处理推流指令出错")

    events = []
    uploader = BatchUploader(StreamClient(CAMERAS), 7, "HDF5", events.append, heartbeat_interval=0.02,
                             on_heartbeat=broken)
    uploader.start()
    wait_until(lambda: [e.data["state"] for e in events if e.event == EVENT_WORKER_HEARTBEAT] == ["online"])
    uploader.finish(2)


class FakeRecorderManager:
    """模拟 ``VideoRecorderManager``：按 (相机名, 流类型) 登记录制器及其 WebSocket 端口。"""

    def __init__(self, ports):
        self.ports = ports
        self.asked = []

    def get_recorder(self, camera_name, stream_kind="color"):
        self.asked.append((camera_name, stream_kind))
        port = self.ports.get((camera_name, stream_kind))
        return None if port is None else type("Recorder", (), {"port": port})()


def test_runner_resolves_camera_port_through_public_recorder_api(camera_server, monkeypatch):
    port = camera_server
    outputs = []

    class RecordingOutputFactory:
        """替换 RTSP 输出：只记录推出去的帧，不连接媒体服务器。"""

        def __call__(self, camera):
            outputs.append(FakeOutput())
            return outputs[-1]

    monkeypatch.setattr("collection.runner.AvOutputFactory", RecordingOutputFactory)
    config = CollectionConfig.from_dict({
        "name": "legacy", "robot": "openloong", "mode": "teleop",
        "signals": {"observation": ["arm_joint_qpos"], "action": ["gripper_ctrl"], "cameras": ["head"]},
        "storage": {"format": "hdf5", "output_dir": "/tmp/legacy", "options": {}},
        "episodes": {"target_success": 5}, "scene": {"config": "example.yaml", "task": "pick_and_place"},
    })
    config.platform = PlatformConfig(task_id=7, format="HDF5", batch_size=20, credential_id="dev1")
    events = []
    runner = CollectionRunner(config, events.append, client=StreamClient(CAMERAS))
    uploader, _batches, streams = runner._start_upload("hdf5", "/tmp/legacy", None, None, "openloong", {}, {})
    manager = FakeRecorderManager({("cam_head", "color"): port, ("cam_head", "depth"): port + 1})
    try:
        streams.relay.apply(CAMERAS)                      # 相机尚未启动：解析不到端口，等待重试
        wait_until(lambda: STREAM_RECONNECTING in states(events))
        assert "视频流尚未就绪" in last_message(events)
        assert TOKEN not in json.dumps([e.data for e in events])

        streams.recorder_manager.append(manager)            # 主线程在相机启动后填入
        wait_until(lambda: outputs and len(outputs[0].packets) == 2)
        assert manager.asked[-1] == ("cam_head", "color")   # 只按彩色流解析
        assert [p.is_keyframe for p in outputs[0].packets] == [True, False]
        assert states(events)[-1] == STREAM_PUBLISHING
    finally:
        streams.relay.stop()
        uploader.finish(2)
    assert states(events)[-1] == STREAM_STOPPED


# ---------- 真实组件 ----------


@pytest.fixture
def camera_server():
    """本机 WebSocket 视频服务：每个连接上依次发送若干消息，之后保持连接直到对端关闭。"""
    websockets = pytest.importorskip("websockets")
    from websockets.sync.server import serve

    messages = [
        struct.pack("<Qi", 2_000_000_000, 10) + FRAME,
        struct.pack("<Qi", 2_033_366_666, 11) + KEYFRAME,
        struct.pack("<Qi", 2_067_333_333, 12) + FRAME,
        b"short",
    ]

    def handler(connection):
        try:
            for message in messages:
                connection.send(message)
            connection.recv(1024)                           # 没有新帧：等待对端关闭连接
        except websockets.exceptions.ConnectionClosed:
            pass

    server = serve(handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.socket.getsockname()[1]
    server.shutdown()


def test_websocket_frame_source_relays_frames_from_a_local_server(camera_server):
    port = camera_server
    events, outputs = [], []
    relay = track(StreamRelay(WebSocketFrameSourceFactory(lambda camera: port),
                              lambda camera: outputs.append(FakeOutput()) or outputs[-1], events.append))
    relay.apply(CAMERAS)
    try:
        wait_until(lambda: outputs and len(outputs[0].packets) == 2)
        assert [(p.pts_ns, p.is_keyframe) for p in outputs[0].packets] == [(0, True), (33_966_667, False)]
        assert states(events) == [STREAM_CONNECTING, STREAM_PUBLISHING]
    finally:
        relay.stop(timeout=5)
    assert states(events)[-1] == STREAM_STOPPED              # 停止打断阻塞中的 recv，线程按时退出
    assert not any(t.name == "streamer-cam_head" for t in threading.enumerate())


def test_av_output_writes_packets_without_reencoding(tmp_path):
    av = pytest.importorskip("av")
    source = tmp_path / "source.h264"
    with av.open(str(source), "w", format="h264") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "yuv420p"
        for index in range(4):
            for packet in stream.encode(av.VideoFrame(64, 48, "yuv420p")):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    with av.open(str(source)) as container:
        encoded = [bytes(packet) for packet in container.demux(video=0) if packet.size > 0]
    assert encoded

    planner = TimestampPlanner()
    relay_packets = [planner.plan(3_000_000_000 + index * 33_366_666, data) for index, data in enumerate(encoded)]
    target = tmp_path / "relay.mkv"
    output = AvOutput(str(target), format="matroska")
    for packet in relay_packets:
        output.mux(packet)
    output.close()

    with av.open(str(target)) as container:
        written = [p for p in container.demux(video=0) if p.size > 0]
    assert len(written) == len(relay_packets)
    assert [float(p.pts * p.time_base) for p in written] == pytest.approx([p.pts_ns / 1e9 for p in relay_packets], abs=1e-3)
    assert [bool(p.is_keyframe) for p in written] == [p.is_keyframe for p in relay_packets]


@pytest.fixture(scope="session")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def test_run_page_shows_a_status_line_per_camera(qapp, monkeypatch):
    pytest.importorskip("PySide6")
    from collection_ui.pages.run_page import RunPage

    page = RunPage()
    monkeypatch.setattr(page._process, "start", lambda config_path: None)
    page.start("/tmp/x.yaml", "x", True, has_platform=True)
    assert page._stream_state.text() == ""
    for camera, state, message in [
        ("cam_head", STREAM_PUBLISHING, ""),
        ("cam_wrist", STREAM_RECONNECTING, "ConnectionRefusedError: 视频流尚未就绪"),
        ("cam_left", STREAM_FAILED, "推流地址不合法"),
        ("cam_right", STREAM_STOPPED, "采集已结束"),
    ]:
        page._on_event(ProgressEvent(EVENT_STREAM, {"camera": camera, "state": state, "elapsed": 185 if
                                                    camera == "cam_head" else 0, "message": message}))
    text = page._stream_state.text()
    assert text.startswith("实时预览推流：")
    assert "cam_head 推流中（已推流 3 分 05 秒）" in text, text
    assert page._stream_tick.isActive(), "有相机在推流时每秒刷新已推时长"
    assert "cam_wrist 重连中：ConnectionRefusedError: 视频流尚未就绪" in text
    assert "cam_left 推流失败：推流地址不合法" in text
    assert "cam_right 已停止" in text and "采集已结束" not in text

    # 推流结束后停止计时
    page._on_event(ProgressEvent(EVENT_STREAM, {"camera": "cam_head", "state": STREAM_STOPPED, "elapsed": 0,
                                                "message": "采集已结束"}))
    assert not page._stream_tick.isActive()
    assert "已推流" not in page._stream_state.text()
    page._running = False                                      # 进程从未启动：无需等待退出
