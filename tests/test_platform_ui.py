"""平台工单界面的离屏 Qt 测试：心跳服务、设置对话框、工单页启动流程、运行页上传状态。

运行方式::

    PYTHONPATH=src python -m pytest tests/test_platform_ui.py -q
"""
import os
import sys
import time

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QWidget  # noqa: E402

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from collection import platform_settings  # noqa: E402
from collection.config import load_config, validate  # noqa: E402
from collection.device_api import DeviceApiError, HeartbeatResult, WorkOrder, WorkOrderSummary  # noqa: E402
from collection.platform_settings import PlatformSettings, load_settings  # noqa: E402
from collection.progress import ProgressEvent  # noqa: E402
from collection.registry import default_registries  # noqa: E402
from collection_ui import config_store  # noqa: E402
from collection_ui.app import MainWindow  # noqa: E402
from collection_ui.pages import precheck_dialog  # noqa: E402
from collection_ui.pages.platform_page import PlatformPage  # noqa: E402
from collection_ui.pages.platform_settings_dialog import PlatformSettingsDialog  # noqa: E402
from collection_ui.pages.precheck_dialog import PrecheckDialog  # noqa: E402
from collection_ui.pages.run_page import RunPage  # noqa: E402
from collection_ui.platform_service import PlatformService  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def flush() -> None:
    """处理挂起的事件：后台线程发出的排队信号在这一步送达界面。"""
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def wait_until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        flush()
        assert time.monotonic() < deadline, "等待条件超时"
        time.sleep(0.01)
    flush()


@pytest.fixture(autouse=True)
def _wait_for_check_threads():
    """测试结束后等仍在运行的启动前检查线程退出：进程退出时销毁运行中的 QThread 会让 Qt 中止进程。"""
    yield
    for thread in list(precheck_dialog._LINGERING):
        thread.wait(precheck_dialog.QUIT_WAIT_MS)
    flush()


class FakeClient:
    """按内存中的状态回应请求的假平台客户端。"""

    def __init__(self):
        self.heartbeats = 0
        self.list_calls = 0
        self.task_ids = [7]
        self.credential_invalid = False
        self.orders = [WorkOrderSummary(7, "搬运训练", "WORKING", 50, 20)]
        self.detail = make_order()

    def heartbeat(self):
        self.heartbeats += 1
        if self.credential_invalid:
            raise DeviceApiError(30005, 401, "设备凭证无效")
        return HeartbeatResult("2026-12-11T15:30:00", tuple(self.task_ids))

    def list_work_orders(self):
        self.list_calls += 1
        if getattr(self, "list_error", None) is not None:
            raise self.list_error
        return list(self.orders)

    def get_work_order(self, task_id):
        return self.detail


def make_order(**overrides) -> WorkOrder:
    data = dict(
        task_id=7, name="搬运训练", state="WORKING", trajectory_count=50, trajectory_ready_count=20,
        remaining_count=30,
        steps=({"order": 1, "text": "抓取货物", "checked": True}, {"order": 2, "text": "放到篮子里", "checked": False}),
        data_config={"action": {"actuatorNames": ["ee_target_position", "gripper_ctrl"]},
                     "state": {"jointNames": ["arm_joint_qpos"], "siteNames": ["ee_position"]},
                     "sensor": {"sensorNames": []}},
        camera_names=("camera_head", "wrist_l"),
        robot_model={"id": 3, "name": "openloong"},
        upload={"partSize": 8 * 1024 * 1024, "maxConcurrency": 1, "formats": ["HDF5", "LEROBOT"]},
    )
    data.update(overrides)
    return WorkOrder(**data)


@pytest.fixture
def settings(tmp_path) -> PlatformSettings:
    return PlatformSettings(
        base_url="http://127.0.0.1:8080", credential="secret-token", scene_config="example.yaml",
        scene_task="pick_and_place", mode="teleop", output_root=str(tmp_path / "orca_data"), batch_size=5,
        format="hdf5")


@pytest.fixture
def settings_file(tmp_path, monkeypatch, settings) -> str:
    """把平台设置文件重定向到临时目录并写入一份完整的设置。"""
    path = tmp_path / "platform.json"
    monkeypatch.setattr(platform_settings, "settings_path", lambda: path)
    platform_settings.save_settings(settings, path)
    return str(path)


# ---------- 心跳服务 ----------


def test_service_goes_online_and_refreshes_orders_on_each_beat(qapp):
    client = FakeClient()
    service = PlatformService(lambda: client, interval=0.02)
    states, orders = [], []
    service.state_changed.connect(lambda state, note: states.append((state, note)))
    service.work_orders_changed.connect(orders.append)
    service.start()
    try:
        wait_until(lambda: service.state()[0] == "online" and service.work_orders())
        assert [o.task_id for o in service.work_orders()] == [7]
        assert ("online", "") in states and orders[-1][0].name == "搬运训练"      # 后台线程 → 界面线程的排队信号

        # 每次心跳后都重新拉取工单列表：已完成的集数随上传变化，而工单 ID 集合并未变化
        wait_until(lambda: client.heartbeats >= 4 and client.list_calls == client.heartbeats)
    finally:
        service.stop()


def test_service_stays_online_when_order_list_fails(qapp):
    """心跳成功但工单列表请求失败：平台仍显示在线并保留上次的列表，只给出提示，下一次心跳恢复。"""
    client = FakeClient()
    service = PlatformService(lambda: client, interval=0.02)
    service.start()
    try:
        wait_until(lambda: service.work_orders())
        client.list_error = DeviceApiError(500, 502, "网关超时")
        wait_until(lambda: "网关超时" in service.state()[1])
        assert service.state()[0] == "online" and service.work_orders()
        client.list_error = None
        wait_until(lambda: service.state() == ("online", ""))
    finally:
        service.stop()


def test_service_is_paused_while_collection_runs(qapp):
    client = FakeClient()
    service = PlatformService(lambda: client, interval=0.01)
    service.start()
    try:
        wait_until(lambda: client.heartbeats >= 2)
        service.pause()
        beat = client.heartbeats
        time.sleep(0.1)
        assert client.heartbeats == beat                                             # 暂停期间不发心跳
        service.resume()
        wait_until(lambda: client.heartbeats > beat)
    finally:
        service.stop()
    beat = client.heartbeats
    time.sleep(0.05)
    assert client.heartbeats == beat                                                 # stop 之后线程退出


def test_service_reports_offline_and_invalid_credential(qapp):
    client = FakeClient()
    service = PlatformService(lambda: client, interval=0.01)
    service.start()
    try:
        wait_until(lambda: service.state()[0] == "online")
        client.credential_invalid = True
        wait_until(lambda: service.state()[0] == "invalid")
        assert "设备凭证无效" in service.state()[1]
    finally:
        service.stop()

    def unreachable():
        raise DeviceApiError(None, None, "无法连接数据平台（ConnectionError）")

    service = PlatformService(unreachable, interval=0.01)
    service.start()
    try:
        wait_until(lambda: service.state()[0] == "offline")
        assert "无法连接数据平台" in service.state()[1] and service.work_orders() == []
        time.sleep(0.05)
        assert service.state()[0] == "offline"                    # 离线不会让心跳线程退出
    finally:
        service.stop()


def test_service_without_settings_is_unconfigured(qapp):
    service = PlatformService(lambda: None, interval=0.01)
    orders = []
    service.work_orders_changed.connect(orders.append)
    service.start()
    assert service.state() == ("unconfigured", "") and orders == [[]]
    service.request_beat()
    time.sleep(0.05)
    assert service.state() == ("unconfigured", "") and orders == [[]]
    service.stop()


def test_default_client_reads_platform_settings(settings_file):
    from collection_ui.platform_service import default_client

    assert default_client() is not None


def test_default_client_is_none_without_settings(tmp_path, monkeypatch):
    from collection_ui.platform_service import default_client

    monkeypatch.setattr(platform_settings, "settings_path", lambda: tmp_path / "absent.json")
    assert default_client() is None
    (tmp_path / "absent.json").write_text("{broken", encoding="utf-8")
    assert default_client() is None                                              # 设置损坏时不上报已配置


# ---------- 设置对话框 ----------


def test_settings_dialog_round_trip(qapp, settings):
    robots, modes, formats, scenes = default_registries()
    dialog = PlatformSettingsDialog(settings, scenes, modes, formats)
    assert dialog.settings() == settings
    dialog._base_url.setText("http://10.0.0.5:8080/")
    dialog._credential.setText("")
    dialog._batch_size.setValue(12)
    assert dialog.settings().base_url == "http://10.0.0.5:8080"                     # 去掉末尾斜杠
    dialog.accept()                                                                # 凭证缺失：不能保存
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog._credential.setText("new-token")
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    saved = dialog.settings()
    assert saved.credential == "new-token" and saved.batch_size == 12
    assert saved.scene_config == "example.yaml" and saved.scene_task == "pick_and_place"
    assert saved.format == "hdf5" and saved.output_root == settings.output_root
    dialog.close()


# ---------- 工单页启动流程 ----------


@pytest.fixture
def page(qapp, settings_file, tmp_path, monkeypatch):
    monkeypatch.setattr(config_store, "CONFIG_DIR", str(tmp_path / "configs"))
    client = FakeClient()
    service = PlatformService(lambda: client, interval=0.02)
    page = PlatformPage(default_registries(), service)
    service.start()
    yield page, client
    service.stop()


def select_order(page: PlatformPage) -> None:
    page._list.setCurrentRow(0)
    wait_until(lambda: page._order is not None)


def test_page_lists_work_orders_and_shows_details(page):
    platform_page, _client = page
    wait_until(lambda: platform_page._list.count() == 1)
    select_order(platform_page)
    assert "搬运训练" in platform_page._list.item(0).text() and "进行中" in platform_page._list.item(0).text()
    assert "20/50" in platform_page._list.item(0).text()
    assert platform_page._order_title.text() == "搬运训练"
    assert platform_page._tile_ready._value.text() == "20"
    assert platform_page._tile_target._value.text() == "50"
    assert platform_page._tile_remaining._value.text() == "30"
    assert platform_page._actions.button("start").isEnabled()


def test_page_shows_updated_counts_after_upload(page):
    """上传成功后平台的已就绪集数增加：工单 ID 不变，列表与详情里的集数也要跟着更新。"""
    platform_page, client = page
    wait_until(lambda: platform_page._list.count() == 1)
    select_order(platform_page)
    client.orders = [WorkOrderSummary(7, "搬运训练", "WORKING", 50, 21)]
    client.detail = make_order(trajectory_ready_count=21, remaining_count=29)
    wait_until(lambda: platform_page._tile_ready._value.text() == "21")
    assert "21/50" in platform_page._list.item(0).text()
    assert platform_page._tile_remaining._value.text() == "29"


def test_start_collection_adapts_then_runs_precheck(page, monkeypatch):
    platform_page, _client = page
    wait_until(lambda: platform_page._list.count() == 1)
    select_order(platform_page)
    checked, started = [], []
    monkeypatch.setattr(PrecheckDialog, "exec",
                        lambda self: checked.append(self.windowTitle()) or QDialog.DialogCode.Accepted)
    platform_page.start_requested.connect(lambda path, resume: started.append((path, resume)))
    platform_page.start_collection()
    assert len(checked) == 1 and checked[0].startswith("启动采集：wo_7_")        # 走原有的启动前检查
    config = load_config(started[0][0])
    assert config.name.startswith("wo_7_") and config.platform.task_id == 7
    assert config.platform.batch_size == 5 and config.episodes.target_success == 30
    assert validate(config, *default_registries()) == []
    assert started[0][1] is True                                               # HDF5 支持续采


def test_start_collection_blocks_precheck_failure(page, monkeypatch):
    platform_page, _client = page
    wait_until(lambda: platform_page._list.count() == 1)
    select_order(platform_page)
    started = []
    monkeypatch.setattr(PrecheckDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
    platform_page.start_requested.connect(lambda path, resume: started.append(path))
    platform_page.start_collection()
    assert started == []


def test_start_collection_reports_validation_errors(page, monkeypatch):
    platform_page, client = page
    client.detail = make_order(data_config={"state": {"jointNames": ["left_hip"]},
                                           "action": {"actuatorNames": ["ee_target_position"]},
                                           "sensor": {"sensorNames": []}})
    wait_until(lambda: platform_page._list.count() == 1)
    select_order(platform_page)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[1:]))
    started = []
    platform_page.start_requested.connect(lambda path, resume: started.append(path))
    platform_page.start_collection()
    assert started == [] and len(warnings) == 1
    assert "未通过校验" in warnings[0][0] and "left_hip" in warnings[0][1]       # 未知的信号如实报出


def test_start_collection_reports_unregistered_robot(page, monkeypatch):
    platform_page, client = page
    client.detail = make_order(robot_model={"id": 9, "name": "ur5"})
    wait_until(lambda: platform_page._list.count() == 1)
    select_order(platform_page)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[1:]))
    platform_page.start_collection()
    assert len(warnings) == 1 and "ur5" in warnings[0][1]


def test_open_settings_saves_and_reloads_service(page, monkeypatch, settings):
    platform_page, _client = page
    reloaded = []
    monkeypatch.setattr(platform_page._service, "start", lambda: reloaded.append(True))

    class Dialog(PlatformSettingsDialog):
        def exec(self):
            return QDialog.DialogCode.Accepted

        def settings(self):
            return PlatformSettings(**{**settings.__dict__, "batch_size": 3})

    monkeypatch.setattr("collection_ui.pages.platform_page.PlatformSettingsDialog", Dialog)
    platform_page.open_settings()
    assert load_settings().batch_size == 3                                  # 保存到本地设置文件
    assert reloaded == [True]                                               # 并按新的设置重新加载心跳服务


def test_open_settings_reports_unreadable_file(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(platform_settings, "settings_path",
                        lambda: tmp_path / "platform.json")
    (tmp_path / "platform.json").write_text("{broken", encoding="utf-8")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[1:]))
    page = PlatformPage(default_registries(), PlatformService(lambda: None, interval=10))
    page.open_settings()
    assert len(warnings) == 1 and "无法读取" in warnings[0][0]
    page._service.stop()


# ---------- 运行页与主窗口 ----------


def test_run_page_shows_upload_state(qapp):
    page = RunPage()
    page.start("/tmp/x.yaml", "x", True, has_platform=True)
    try:                                                # 断言失败也要结束子进程，否则进程随界面被回收时可能崩溃
        assert not page._upload_panel.isHidden()
        for event, data in [
            ("upload_pending", {"batch_key": "b1", "pending": 1}),
            ("upload_start", {"batch_key": "b1", "files": 3}),
            ("upload_done", {"batch_key": "b1", "duplicate": False}),
            ("upload_failed", {"batch_key": "b2", "reason": "网络错误"}),
            # pending 含新排队的批次本身（见 uploader.enqueue）：b1 已完成、b2 已失败，排队中只剩 b3
            ("upload_pending", {"batch_key": "b3", "pending": 1}),
        ]:
            page._on_event(ProgressEvent(event, data))
            if event == "upload_failed":
                assert "网络错误" in page._platform_state.text()    # 状态行显示失败原因
        assert (page._tile_uploaded._value.text(), page._tile_upload_failed._value.text(),
                page._tile_upload_waiting._value.text()) == ("1", "1", "1")
        page._on_event(ProgressEvent("run_end", {"reason": "target_reached", "uploaded_batches": 2,
                                                 "failed_batches": 1, "pending_batches": 1}))
        assert (page._tile_uploaded._value.text(), page._tile_upload_failed._value.text(),
                page._tile_upload_waiting._value.text()) == ("2", "1", "1")
    finally:
        page.shutdown()


def test_run_page_without_platform_hides_upload_state(qapp):
    page = RunPage()
    page.start("/tmp/x.yaml", "x", True)
    try:
        assert page._upload_panel.isHidden()
        page._on_event(ProgressEvent("upload_done", {"batch_key": "b1", "duplicate": False}))
    finally:
        page.shutdown()


def test_main_window_registers_platform_page(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(config_store, "CONFIG_DIR", str(tmp_path / "configs"))
    monkeypatch.setattr("collection_ui.platform_service.default_client", lambda: None)
    window = MainWindow()
    try:
        assert [spec.id for spec in window.registry.specs()] == ["home", "platform", "run"]
        assert window._nav_rows == ["home", "platform"]
        assert [window._sidebar.nav.item(i).text() for i in range(window._sidebar.nav.count())] == ["数据采集", "平台工单"]
        assert window.platform_service.state() == ("unconfigured", "")
        window.show_page("platform")
        window._start_collection("/tmp/wo.yaml", True)                            # 采集期间界面心跳暂停
        assert window.platform_service._paused.is_set()
        window._back_to_home()
        assert not window.platform_service._paused.is_set()
    finally:
        window.platform_service.stop()
        window.run_page.shutdown()
        window.close()


def test_home_page_lists_platform_binding(qapp, tmp_path, monkeypatch):
    from collection.config import CollectionConfig, PlatformConfig
    from collection_ui.pages.home_page import HomePage

    monkeypatch.setattr(config_store, "CONFIG_DIR", str(tmp_path / "configs"))
    page = HomePage(default_registries())
    config = CollectionConfig.from_dict({
        "name": "wo_7_x", "robot": "openloong", "mode": "teleop",
        "signals": {"observation": ["arm_joint_qpos"], "action": ["gripper_ctrl"], "cameras": ["head"]},
        "storage": {"format": "hdf5", "output_dir": str(tmp_path), "options": {}},
        "episodes": {"target_success": 5}, "scene": {"config": "example.yaml", "task": "pick_and_place"},
        "platform": {"task_id": 7, "format": "HDF5", "batch_size": 20},
    })
    page._show_config(config)
    labels = [page._details.itemAt(i).widget().text() for i in range(page._details.count())]
    assert "07 平台工单" in labels and "工单 #7 · 服务端格式 HDF5 · 每批 20 集" in labels
    assert config.platform == PlatformConfig(task_id=7, format="HDF5", batch_size=20)
