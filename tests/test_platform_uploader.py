"""批次规划与批量上传的测试（假传输，不访问网络）。

运行方式::

    PYTHONPATH=src python -m pytest tests/test_platform_uploader.py -q
"""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from collection.batching import RunBatches  # noqa: E402
from collection.config import CollectionConfig, ConfigError, PlatformConfig  # noqa: E402
from collection.device_api import DeviceApiClient, DeviceApiError  # noqa: E402
from collection.platform_settings import Credential, PlatformSettings  # noqa: E402
from collection.progress import (  # noqa: E402
    EVENT_UPLOAD_DONE,
    EVENT_UPLOAD_FAILED,
    EVENT_UPLOAD_PENDING,
    EVENT_UPLOAD_PROGRESS,
    EVENT_UPLOAD_START,
    EVENT_WORKER_HEARTBEAT,
    ProgressCallback,
)
from collection.runner import CollectionRunner  # noqa: E402
from collection.uploader import BatchUploader, UploadBatch, UploadStats, collect_files  # noqa: E402

CREATE_PATH = "/api/v1/device/collect-tasks/7/uploads"
HEARTBEAT_PATH = "/api/v1/devices/heartbeat"


class FakeTransport:
    """记住每个请求；``fail`` 中的异常按路径依次抛出（列表元素为 None 表示这一次正常）。"""

    def __init__(self, part_size: int = 4):
        self.calls = []
        self.part_size = part_size
        self.duplicate = False
        self.fail = {}

    def send(self, method, path, body=None, headers=None):
        self.calls.append((method, path, body, dict(headers or {})))
        outcomes = self.fail.get(path)
        if outcomes:
            error = outcomes.pop(0)
            if error is not None:
                raise error
        data = None
        if method == "POST" and path == CREATE_PATH:
            files = json.loads(body)["files"]
            data = {"duplicate": self.duplicate, "uploads": [
                {"relativePath": f["relativePath"], "uploadId": f"u{i}", "partSize": self.part_size,
                 "maxConcurrency": 1} for i, f in enumerate(files)]}
        return 200, json.dumps({"code": 0, "message": "ok", "data": data}).encode("utf-8")

    def sequence(self):
        return [(method, path) for method, path, _body, _headers in self.calls]


def make_uploader(events: list, delays: list, part_size: int = 4, heartbeat_interval: float = 0):
    transport = FakeTransport(part_size)
    client = DeviceApiClient("secret-token", transport)
    uploader = BatchUploader(client, 7, "HDF5", events.append, heartbeat_interval=heartbeat_interval,
                             sleep=delays.append)
    uploader.start()
    return uploader, transport


def make_run_dir(tmp_path: Path, episodes: int = 1) -> Path:
    root = tmp_path / "run"
    for i in range(episodes):
        (root / f"ep{i}" / "record").mkdir(parents=True)
        (root / f"ep{i}" / "record" / "proprio_stats.hdf5").write_bytes(b"x" * (10 + i))
        (root / f"ep{i}" / "video").mkdir()
        (root / f"ep{i}" / "video" / "cam.mp4").write_bytes(b"y" * 7)
    return root


def names(events: list) -> list[str]:
    return [event.event for event in events]


def wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "等待条件超时"
        time.sleep(0.01)


# ---------- 批次规划 ----------


def test_hdf5_batches_every_n_episode_dirs(tmp_path):
    batches = []
    planner = RunBatches("hdf5", 3, str(tmp_path), lambda root, paths, n: batches.append((root, list(paths), n)))
    dirs = [str(tmp_path / f"ep{i}") for i in range(7)]
    for path in dirs[:7]:
        planner.note_saved(path)
    assert batches == [(str(tmp_path), dirs[0:3], 3), (str(tmp_path), dirs[3:6], 3)]
    planner.finish(complete=True)                       # 收尾时上传不满一批的剩余目录
    assert batches[-1] == (str(tmp_path), dirs[6:7], 1)
    planner.finish(complete=True)                       # 重复收尾不会重复上传
    assert len(batches) == 3


def test_lerobot_rotates_to_a_fresh_dataset_every_n_episodes(tmp_path):
    output = str(tmp_path / "run")
    writers = []

    class Writer:
        def __init__(self, root):
            self.root = root
            self.num_episodes = 0
            self.closed = False

        def __exit__(self, *exc):
            self.closed = True

    def open_dataset(path):
        Path(path).mkdir(parents=True)
        writers.append(Writer(path))
        return writers[-1]

    batches = []
    planner = RunBatches("lerobot", 2, output, lambda root, paths, n: batches.append((root, list(paths), n)),
                         open_dataset)
    assert planner.needs_dataset_rotation
    planner.open_first_dataset()
    first, second = os.path.join(output, "batch_001"), os.path.join(output, "batch_002")
    assert writers[0].root == first and batches == []
    for _ in range(2):                                  # 满 2 集：关闭当前数据集并打开下一个
        writers[-1].num_episodes += 1
        planner.note_saved()
    assert batches == [(first, [first], 2)]
    assert writers[0].closed and writers[1].root == second
    planner.note_saved()                                # 存储层没有真正写入的一集不计数
    assert batches == [(first, [first], 2)]
    writers[-1].num_episodes += 1
    planner.note_saved()
    planner.close_dataset()                             # 收尾：不满一批的数据集也作为一个批次
    assert batches[-1] == (second, [second], 1) and writers[1].closed


def test_lerobot_never_reuses_an_existing_dataset_dir(tmp_path):
    output = tmp_path / "run"
    (output / "batch_001").mkdir(parents=True)
    opened = []

    def open_dataset(path):
        opened.append(path)
        return SimpleNamespace(num_episodes=0)

    planner = RunBatches("lerobot", 2, str(output), lambda root, paths, n: None, open_dataset)
    planner.open_first_dataset()
    assert opened == [str(output / "batch_002")]


@pytest.mark.parametrize("format_id", ["rlds", "robomimic"])
def test_whole_run_formats_upload_once_after_close(tmp_path, format_id):
    def make(complete):
        batches = []
        planner = RunBatches(format_id, 2, str(tmp_path),
                             lambda root, paths, n: batches.append((root, list(paths), n)))
        for _ in range(5):
            planner.note_saved()
        assert batches == []                                # 运行过程中不上传
        planner.finish(complete=complete)
        planner.finish(complete=True)                      # 重复收尾不会重复登记
        return batches

    assert not RunBatches(format_id, 2, str(tmp_path), lambda root, paths, n: None).needs_dataset_rotation
    assert make(complete=False) == []                      # 收尾异常时数据不完整，不上传
    assert make(complete=True) == [(str(tmp_path), [str(tmp_path)], 5)]


def test_collect_files_uses_paths_relative_to_root(tmp_path):
    root = make_run_dir(tmp_path, episodes=2)
    files = collect_files(str(root), (str(root / "ep0"), str(root / "ep1" / "video")))
    assert [(f.relative_path, f.size) for f in files] == [
        ("ep0/record/proprio_stats.hdf5", 10), ("ep0/video/cam.mp4", 7), ("ep1/video/cam.mp4", 7)]
    assert all(f.md5 == hashlib.md5(body).hexdigest() for f, body in zip(
        files, [b"x" * 10, b"y" * 7, b"y" * 7]))
    (root / "ep0" / "link").symlink_to(root / "ep0" / "record" / "proprio_stats.hdf5")
    assert len(collect_files(str(root), (str(root / "ep0"),))) == 2       # 符号链接不计入
    single = collect_files(str(root), (str(root / "ep1" / "video" / "cam.mp4"),))
    assert [f.relative_path for f in single] == ["ep1/video/cam.mp4"]        # 单个文件也可以
    with pytest.raises(OSError):                                            # 路径不存在时如实报错
        collect_files(str(root), (str(root / "absent"),))


def test_runner_tracks_episode_dir_before_saving(tmp_path):
    class Storage:
        def __init__(self):
            self.unit = str(tmp_path / "ep1")
            self.save_data = self._save

        def _save(self):
            self.unit = str(tmp_path / "ep2")           # 保存后存储层切换到新的集目录

        def get_current_unit_path(self):
            return self.unit

    storage = Storage()
    events = []
    progress = ProgressCallback(events.append, 0, storage)
    batches = []
    planner = RunBatches("hdf5", 2, str(tmp_path), lambda root, paths, n: batches.append(list(paths)))
    CollectionRunner._count_saved(storage, progress, planner)
    storage.save_data()
    storage.save_data()
    assert batches == [[str(tmp_path / "ep1"), str(tmp_path / "ep2")]]
    assert progress.written == 2


# ---------- 上传器 ----------


def test_upload_success_uploads_all_parts_then_completes(tmp_path):
    root = make_run_dir(tmp_path)
    events, delays = [], []
    uploader, transport = make_uploader(events, delays)
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep0"),), "HDF5", 7, episodes=1))
    assert uploader.finish(5) == UploadStats(uploaded=1, failed=0, pending=0)
    assert delays == []

    method, path, body, _headers = transport.calls[0]
    assert (method, path) == ("POST", CREATE_PATH)
    payload = json.loads(body)
    assert re.fullmatch(r"\d{14}-\d{4}-[0-9a-f]{8}", payload.pop("batchKey"))   # 批次标识：时间戳-序号-摘要
    assert payload == {"format": "HDF5", "files": [
        {"relativePath": "ep0/record/proprio_stats.hdf5", "fileSize": 10, "md5": hashlib.md5(b"x" * 10).hexdigest()},
        {"relativePath": "ep0/video/cam.mp4", "fileSize": 7, "md5": hashlib.md5(b"y" * 7).hexdigest()}]}
    puts = [(path.split("/uploads/")[1], body) for method, path, body, _h in transport.calls if method == "PUT"]
    assert [part for part, _body in puts] == ["u0/parts/1", "u0/parts/2", "u0/parts/3", "u1/parts/1", "u1/parts/2"]
    assert [len(body) for _part, body in puts] == [4, 4, 2, 4, 3]          # 分片大小取服务端返回的 partSize
    for method, path, body, headers in transport.calls:
        if method == "PUT":
            assert headers["X-Part-Md5"] == hashlib.md5(body).hexdigest()  # 分片 md5，从 1 开始编号
            assert headers["X-Device-Credential"] == "secret-token"
    completes = [path for method, path, _b, _h in transport.calls if path.endswith("/complete")]
    assert [c.split("/uploads/")[1] for c in completes] == ["u0/complete", "u1/complete"]
    # 所有分片上传完成后才调用 complete
    last_put = max(i for i, call in enumerate(transport.calls) if call[0] == "PUT")
    first_complete = min(i for i, call in enumerate(transport.calls) if call[1].endswith("/complete"))
    assert last_put < first_complete

    assert names(events)[0] == EVENT_UPLOAD_PENDING and names(events)[1] == EVENT_UPLOAD_START
    assert names(events)[-1] == EVENT_UPLOAD_DONE and EVENT_UPLOAD_FAILED not in names(events)
    assert names(events).count(EVENT_UPLOAD_DONE) == 1
    start, done = events[1].data, events[-1].data
    assert start["files"] == 2 and start["bytes"] == 17 and start["pending"] == 1
    assert done["duplicate"] is False and done["files"] == 2 and done["batch_key"] == start["batch_key"]
    progress = [e.data for e in events if e.event == EVENT_UPLOAD_PROGRESS]
    assert progress[-1]["part"] == progress[-1]["parts"] == 2 and progress[-1]["sent"] == progress[-1]["total"] == 7
    assert len(progress) >= 2                                   # 每个文件至少上报一次进度
    assert events[0].data["pending"] == 1


def test_finish_without_batches_returns_immediately(tmp_path):
    events, delays = [], []
    uploader, transport = make_uploader(events, delays)
    assert uploader.finish(5) == UploadStats()
    assert transport.sequence() == [] and events == []


def test_duplicate_batch_is_skipped(tmp_path):
    root = make_run_dir(tmp_path)
    events, delays = [], []
    uploader, transport = make_uploader(events, delays)
    transport.duplicate = True
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep0"),), "HDF5", 7))
    assert uploader.finish(5).uploaded == 1
    assert transport.sequence() == [("POST", CREATE_PATH)]         # 服务端已有该批次：不再上传分片
    done = events[-1]
    assert done.event == EVENT_UPLOAD_DONE and done.data["duplicate"] is True


def test_part_failure_is_retried_then_succeeds(tmp_path):
    root = make_run_dir(tmp_path)
    events, delays = [], []
    uploader, transport = make_uploader(events, delays)
    transport.fail["/api/v1/device/uploads/u0/parts/2"] = [DeviceApiError(None, None, "无法连接数据平台")]
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep0"),), "HDF5", 7))
    assert uploader.finish(5) == UploadStats(uploaded=1, failed=0, pending=0)
    assert delays == [2.0]
    parts = [path for method, path, _b, _h in transport.calls if method == "PUT"]
    assert parts.count("/api/v1/device/uploads/u0/parts/2") == 2   # 失败的分片重传
    assert events[-1].event == EVENT_UPLOAD_DONE


def test_network_failure_retries_whole_batch_with_backoff(tmp_path):
    root = make_run_dir(tmp_path)
    events, delays = [], []
    uploader, transport = make_uploader(events, delays)
    transport.fail[CREATE_PATH] = [DeviceApiError(None, 502, "bad gateway")] * 3
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep0"),), "HDF5", 7))
    assert uploader.finish(10) == UploadStats(uploaded=0, failed=1, pending=0)
    assert delays == [2.0, 5.0]
    failed = events[-1]
    assert failed.event == EVENT_UPLOAD_FAILED and failed.data["fatal"] is False


def test_rejected_batch_is_not_retried_and_next_batch_continues(tmp_path):
    root = make_run_dir(tmp_path, episodes=2)
    events, delays = [], []
    uploader, transport = make_uploader(events, delays)
    transport.fail[CREATE_PATH] = [DeviceApiError(30001, 409, "任务状态不允许上传")]
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep0"),), "HDF5", 7))
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep1"),), "HDF5", 7))
    assert uploader.finish(5) == UploadStats(uploaded=1, failed=1, pending=0)
    assert delays == []                                            # 明确的业务拒绝不重试
    failed = next(e for e in events if e.event == EVENT_UPLOAD_FAILED)
    assert "30001" in failed.data["reason"] and "任务状态不允许上传" in failed.data["reason"]
    assert transport.sequence().count(("POST", CREATE_PATH)) == 2


def test_credential_invalid_stops_retrying(tmp_path):
    root = make_run_dir(tmp_path, episodes=2)
    events, delays = [], []
    uploader, transport = make_uploader(events, delays)
    transport.fail[CREATE_PATH] = [DeviceApiError(30005, 401, "设备凭证无效")]
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep0"),), "HDF5", 7))
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep1"),), "HDF5", 7))
    assert uploader.finish(5) == UploadStats(uploaded=0, failed=2, pending=0)
    assert delays == []
    assert transport.sequence() == [("POST", CREATE_PATH)]         # 凭证失效后不再发请求
    failures = [e.data for e in events if e.event == EVENT_UPLOAD_FAILED]
    assert len(failures) == 2 and all(f["fatal"] for f in failures)


def test_empty_batch_fails_without_network(tmp_path):
    (tmp_path / "empty").mkdir()
    events, delays = [], []
    uploader, transport = make_uploader(events, delays)
    uploader.enqueue(UploadBatch(str(tmp_path), (str(tmp_path / "empty"),), "HDF5", 7))
    assert uploader.finish(5) == UploadStats(uploaded=0, failed=1, pending=0)
    assert transport.sequence() == []
    assert "没有可上传的文件" in events[-1].data["reason"]


def test_worker_heartbeat_reports_state(tmp_path):
    events, delays = [], []
    uploader, transport = make_uploader(events, delays, heartbeat_interval=0.02)
    try:
        wait_until(lambda: transport.sequence().count(("POST", HEARTBEAT_PATH)) >= 2)
        wait_until(lambda: EVENT_WORKER_HEARTBEAT in names(events))
    finally:
        uploader.finish(5)
    beat = next(e for e in events if e.event == EVENT_WORKER_HEARTBEAT)
    assert beat.data == {"state": "online"} and events.index(beat) == 0   # 状态只在变化时上报


def test_worker_heartbeat_with_invalid_credential_stops_uploading(tmp_path):
    events, delays = [], []
    uploader, transport = make_uploader(events, delays, heartbeat_interval=0.01)
    transport.fail[HEARTBEAT_PATH] = [DeviceApiError(30005, 401, "设备凭证无效")]
    try:
        wait_until(lambda: any(e.data.get("state") == "invalid" for e in events if e.event == EVENT_WORKER_HEARTBEAT))
    finally:
        uploader.finish(5)
    uploader.enqueue(UploadBatch(str(tmp_path), (str(tmp_path),), "HDF5", 7))     # 心跳报告凭证失效后入队的批次
    assert uploader.finish(5) == UploadStats(uploaded=0, failed=1, pending=0)
    assert set(transport.sequence()) == {("POST", HEARTBEAT_PATH)}            # 被拒绝的批次不再访问平台
    assert events[-1].event == EVENT_UPLOAD_FAILED and events[-1].data["fatal"] is True


# ---------- 运行器 ----------


def legacy_config() -> CollectionConfig:
    return CollectionConfig.from_dict({
        "name": "legacy", "robot": "openloong", "mode": "teleop",
        "signals": {"observation": ["arm_joint_qpos"], "action": ["gripper_ctrl"], "cameras": ["head"]},
        "storage": {"format": "hdf5", "output_dir": "/tmp/legacy", "options": {}},
        "episodes": {"target_success": 5}, "scene": {"config": "example.yaml", "task": "pick_and_place"},
    })


def test_runner_without_platform_needs_no_platform_settings(monkeypatch):
    def unexpected():
        raise AssertionError("未绑定平台工单的运行不应读取平台设置")

    monkeypatch.setattr("collection.runner.load_settings", unexpected)
    runner = CollectionRunner(legacy_config(), lambda event: None)
    assert runner._client is None
    runner.request_stop()


def test_runner_with_platform_requires_platform_settings(monkeypatch):
    config = legacy_config()
    config.platform = PlatformConfig(task_id=7, format="HDF5", batch_size=20, credential_id="dev1")
    monkeypatch.setattr("collection.runner.load_credentials", lambda: [Credential("dev1", "一号机", "token")])
    monkeypatch.setattr("collection.runner.load_settings", lambda: PlatformSettings())
    with pytest.raises(ConfigError) as info:
        CollectionRunner(config, lambda event: None)
    assert "尚未配置数据平台" in str(info.value)
    monkeypatch.setattr("collection.runner.load_settings",
                        lambda: PlatformSettings(base_url="http://127.0.0.1:8080/"))
    runner = CollectionRunner(config, lambda event: None)
    assert runner._client is not None
    runner.request_stop()


def test_runner_rejects_credential_that_no_longer_exists(monkeypatch):
    config = legacy_config()
    config.platform = PlatformConfig(task_id=7, format="HDF5", batch_size=20, credential_id="dev9")
    monkeypatch.setattr("collection.runner.load_settings",
                        lambda: PlatformSettings(base_url="http://127.0.0.1:8080/"))
    monkeypatch.setattr("collection.runner.load_credentials", lambda: [Credential("dev1", "一号机", "token")])
    with pytest.raises(ConfigError) as info:
        CollectionRunner(config, lambda event: None)
    assert "设备凭证" in str(info.value)


def test_runner_rejects_settings_file_that_cannot_be_read(monkeypatch):
    config = legacy_config()
    config.platform = PlatformConfig(task_id=7, format="HDF5", batch_size=20, credential_id="dev1")
    from collection.platform_settings import PlatformSettingsError

    def broken():
        raise PlatformSettingsError("平台设置无法读取")

    monkeypatch.setattr("collection.runner.load_settings", broken)
    with pytest.raises(ConfigError) as info:
        CollectionRunner(config, lambda event: None)
    assert "平台设置无法读取" in str(info.value)


def test_batch_keys_are_unique_per_run(tmp_path):
    root = make_run_dir(tmp_path, episodes=2)
    events = []
    uploader, _transport = make_uploader(events, [])
    batch = UploadBatch(str(root), (str(root / "ep0"),), "HDF5", 7)
    uploader.enqueue(batch)
    uploader.enqueue(UploadBatch(str(root), (str(root / "ep1"),), "HDF5", 7))
    uploader.finish(5)
    keys = [e.data["batch_key"] for e in events if e.event == EVENT_UPLOAD_PENDING]
    assert len(set(keys)) == 2 and all(len(k) <= 64 for k in keys)
