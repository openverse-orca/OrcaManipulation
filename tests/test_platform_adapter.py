"""平台工单适配、平台设置与设备端 API 客户端的测试（不访问网络）。

运行方式::

    PYTHONPATH=src python -m pytest tests/test_platform_adapter.py -q
"""
import json
import os
import stat
import sys
from datetime import datetime

import pytest
import yaml

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from collection.config import (  # noqa: E402
    SERVER_FORMATS,
    CollectionConfig,
    PlatformConfig,
    load_config,
    save_config,
    validate,
)
from collection.device_api import (  # noqa: E402
    CREDENTIAL_HEADER,
    DEFAULT_PART_SIZE,
    PART_MD5_HEADER,
    DeviceApiClient,
    DeviceApiError,
    RequestsTransport,
    UploadFile,
    WorkOrder,  # noqa: E402
)
from collection import platform_settings  # noqa: E402
from collection.platform_settings import (  # noqa: E402
    Credential,
    OrderSettings,
    PlatformSettings,
    PlatformSettingsError,
    credentials_path,
    load_credentials,
    load_orders,
    load_settings,
    save_credentials,
    save_orders,
    save_settings,
)
from collection.registry import default_registries  # noqa: E402
from collection.work_order_adapter import (  # noqa: E402
    WorkOrderError,
    build_config,
    platform_hints,
    remaining_count,
    suggest_scene,
)


@pytest.fixture(scope="module")
def registries():
    return default_registries()


@pytest.fixture(scope="module")
def robots(registries):
    return registries[0]


def make_order(**overrides) -> WorkOrder:
    data = dict(
        task_id=7,
        name="搬运训练",
        state="WORKING",
        trajectory_count=50,
        trajectory_ready_count=20,
        remaining_count=30,
        steps=({"order": 1, "text": "抓取货物", "checked": True},
               {"order": 2, "text": "放到篮子里", "checked": False}),
        data_config={
            # 平台按部件名列出要采集的项（型号里的关节 / 执行器 / site / 传感器名）
            "action": {"actuatorNames": ["P_arm_l_01", "l_fingers_actuator"]},
            "state": {"jointNames": ["J_arm_l_01"], "siteNames": ["ee_center_site"]},
            "sensor": {"sensorNames": ["ee_center_site"]},
        },
        camera_names=("camera_head", "wrist_l"),
        robot_model={"id": 3, "name": "openloong"},
        upload={"partSize": DEFAULT_PART_SIZE, "maxConcurrency": 1, "formats": ["HDF5", "LEROBOT"]},
    )
    data.update(overrides)
    return WorkOrder(**data)


def make_run(tmp_path, **overrides) -> OrderSettings:
    """一份工单运行参数。"""
    data = dict(
        scene_config="example.yaml",
        scene_task="pick_and_place",
        mode="teleop",
        orcagym_addr="localhost:50051",
        pico_port=8001,
        output_root=str(tmp_path / "orca_data"),
        batch_size=20,
        format="hdf5",
    )
    data.update(overrides)
    return OrderSettings(**data)


# ---------- 适配 ----------


def test_adapter_happy_path(tmp_path, robots, registries):
    settings = make_run(tmp_path)
    config = build_config(make_order(), "dev1", settings, robots, now=datetime(2026, 12, 11, 15, 30, 0))
    assert config.name == "wo_7_20261211_153000"
    assert config.robot == "openloong"
    robot = robots.get("openloong")
    # 部件名归入所属信号：关节 → arm_joint_qpos；site → 位置与姿态两路；重复出现的部件去重；
    # 顺序与既有数据集的列顺序一致
    assert config.signals.observation == robot.ordered(
        "observation", ["arm_joint_qpos", "ee_position", "ee_orientation"])
    assert config.signals.action == robot.ordered("action", ["arm_position_ctrl", "gripper_ctrl"])
    assert config.signals.cameras == ["head", "wrist_l"]                         # 去掉 camera_ 前缀
    assert config.episodes.target_success == 30                                   # max(0, 50 - 20)
    assert config.platform == PlatformConfig(task_id=7, format="HDF5", batch_size=20, credential_id="dev1")
    assert config.storage.format == "hdf5"
    assert config.storage.output_dir == os.path.join(settings.output_root, config.name)
    assert config.scene.config == "example.yaml" and config.scene.task == "pick_and_place"
    assert config.pico_port == 8001 and config.orcagym_addr == "localhost:50051"
    assert validate(config, *registries) == []


def test_adapter_writes_loadable_yaml(tmp_path, robots, registries):
    config = build_config(make_order(), "dev1", make_run(tmp_path), robots)
    path = str(tmp_path / "wo.yaml")
    save_config(config, path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    assert raw["platform"] == {"task_id": 7, "format": "HDF5", "batch_size": 20, "credential_id": "dev1"}
    loaded = load_config(path)
    assert loaded.platform == config.platform
    assert validate(loaded, *registries) == []


def test_adapter_keeps_unknown_signal_as_validation_error(tmp_path, robots, registries):
    order = make_order(data_config={"state": {"jointNames": ["left_hip"]},
                                    "action": {"actuatorNames": ["ee_target_position"]},
                                    "sensor": {"sensorNames": []}})
    config = build_config(order, "dev1", make_run(tmp_path), robots)
    assert config.signals.observation == ["left_hip"]          # 不悄悄丢弃
    errors = validate(config, *registries)
    assert [e.field for e in errors] == ["signals.observation[0]"]
    assert "left_hip" in errors[0].message


def test_adapter_reports_part_listed_under_wrong_role(tmp_path, robots, registries):
    """部件名机器人认识，但列在了它的信号不具备的角色下：不悄悄丢弃，同样报校验错误。"""
    order = make_order(data_config={"action": {"actuatorNames": ["J_arm_l_01"]},
                                    "state": {"jointNames": ["J_arm_l_01"]}})
    config = build_config(order, "dev1", make_run(tmp_path), robots)
    assert config.signals.observation == ["arm_joint_qpos"]
    assert config.signals.action == ["J_arm_l_01"]
    errors = validate(config, *registries)
    assert [(e.field, ) for e in errors] == [("signals.action[0]",)]


def test_adapter_unknown_camera_is_reported(tmp_path, robots, registries):
    config = build_config(make_order(camera_names=("camera_zed",)), "dev1", make_run(tmp_path), robots)
    errors = validate(config, *registries)
    assert any(e.field == "signals.cameras" and "zed" in e.message for e in errors)


@pytest.mark.parametrize("robot_model", [{"id": 9, "name": "ur5"}, None, {"id": 0, "name": ""}])
def test_adapter_unknown_robot(tmp_path, robots, robot_model):
    with pytest.raises(WorkOrderError) as info:
        build_config(make_order(robot_model=robot_model), "dev1", make_run(tmp_path), robots)
    assert "机器人型号" in str(info.value)


@pytest.mark.parametrize("model_name", ["openloong_2f85_fix_base", "openloong_fix_base"])
def test_adapter_maps_platform_model_name_to_local_robot(tmp_path, registries, model_name):
    """平台型号名与本地机器人名不同：转换成本地 id，采集配置里用的是本地 id。"""
    config = build_config(make_order(robot_model={"id": 3, "name": model_name}), "dev1", make_run(tmp_path), registries[0])
    assert config.robot == "openloong"
    assert validate(config, *registries) == []


def test_adapter_null_trajectory_count_means_manual_stop(tmp_path, robots):
    order = make_order(trajectory_count=None)
    assert remaining_count(order) == 0
    config = build_config(order, "dev1", make_run(tmp_path), robots)
    assert config.episodes.target_success == 0
    assert build_config(make_order(trajectory_count=5, trajectory_ready_count=8),
                        "dev1", make_run(tmp_path), robots).episodes.target_success == 0


def test_adapter_keeps_preferred_format_when_allowed(tmp_path, robots):
    config = build_config(make_order(), "dev1", make_run(tmp_path, format="lerobot"), robots)
    assert (config.storage.format, config.platform.format) == ("lerobot", "LEROBOT")


def test_adapter_follows_task_format(tmp_path, robots):
    """任务指定了数据格式时工单只允许该格式：首选格式不在范围内就换成对应格式，与任务保持一致。"""
    for local_format, server_format in (("hdf5", "HDF5"), ("lerobot", "LEROBOT"), ("rlds", "RLDS")):
        order = make_order(upload={"partSize": 1024, "maxConcurrency": 1, "formats": [server_format]})
        # 本机首选 RLDS（HDF5 / LEROBOT 的工单）或 HDF5（RLDS 的工单），均不在允许范围内
        preferred = "rlds" if server_format != "RLDS" else "hdf5"
        config = build_config(order, "dev1", make_run(tmp_path, format=preferred), robots)
        assert (config.storage.format, config.platform.format) == (local_format, server_format)


def test_adapter_rejects_formats_none_of_which_are_supported(tmp_path, robots):
    order = make_order(upload={"partSize": 1024, "maxConcurrency": 1, "formats": []})
    with pytest.raises(WorkOrderError) as info:
        build_config(order, "dev1", make_run(tmp_path), robots)
    assert "无法开始采集" in str(info.value)


def test_platform_hints_are_optional():
    assert platform_hints(make_order(data_config={"format": "HDF5", "scene": "桌面抓取", "taskType": "抓取放置"})) \
        == ("桌面抓取", "抓取放置")
    assert platform_hints(make_order(data_config=None)) == ("", "")


def test_server_format_mapping():
    assert SERVER_FORMATS == {"hdf5": "HDF5", "robomimic": "HDF5", "lerobot": "LEROBOT", "rlds": "RLDS"}


# ---------- 配置模型 ----------


def legacy_data() -> dict:
    return {
        "name": "legacy", "robot": "openloong", "mode": "teleop",
        "signals": {"observation": ["arm_joint_qpos"], "action": ["gripper_ctrl"], "cameras": ["head"]},
        "storage": {"format": "hdf5", "output_dir": "/tmp/legacy", "options": {}},
        "episodes": {"target_success": 5}, "scene": {"config": "example.yaml", "task": "pick_and_place"},
        "frame_skip": 20, "time_step": 0.001, "orcagym_addr": "localhost:50051", "pico_port": 8001,
        "mjc_agent_prefix": "", "created_at": "", "updated_at": "", "version": 1,
    }


def test_yaml_without_platform_loads_identically(tmp_path):
    path = str(tmp_path / "legacy.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(legacy_data(), f, allow_unicode=True, sort_keys=False)
    config = load_config(path)
    assert config.platform is None
    assert config.to_dict() == legacy_data()                       # 不多出 platform 键
    save_config(config, path)
    with open(path, "r", encoding="utf-8") as f:
        after = yaml.safe_load(f)
    # save_config 只会补上时间戳；其余内容与键顺序都不变，也没有 platform 键
    keys = ("created_at", "updated_at")
    for key in keys:
        assert after.pop(key)
    legacy = {k: v for k, v in legacy_data().items() if k not in keys}
    assert list(after) == list(legacy) and after == legacy


def test_platform_section_round_trip(tmp_path, registries):
    path = str(tmp_path / "bound.yaml")
    data = legacy_data()
    data["name"] = "wo_7_20261211_153000"
    data["platform"] = {"task_id": 7, "format": "HDF5", "batch_size": 10, "credential_id": "dev1"}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    config = load_config(path)
    assert config.platform == PlatformConfig(task_id=7, format="HDF5", batch_size=10, credential_id="dev1")
    assert validate(config, *registries) == []
    assert config.to_dict()["platform"] == {"task_id": 7, "format": "HDF5", "batch_size": 10,
                                            "credential_id": "dev1"}


@pytest.mark.parametrize("section", ["x", 7, []])
def test_platform_section_must_be_mapping(tmp_path, section):
    path = str(tmp_path / "bad.yaml")
    data = legacy_data()
    data["platform"] = section
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)
    with pytest.raises(Exception) as info:
        load_config(path)
    assert "platform" in str(info.value)


def test_platform_validation_rules(tmp_path, registries):
    config = CollectionConfig.from_dict({**legacy_data(), "platform": {"task_id": 7, "format": "LEROBOT",
                                                                     "batch_size": 20, "credential_id": "dev1"}})
    errors = {(e.field, e.message) for e in validate(config, *registries)}
    assert [e.field for e in validate(config, *registries)] == ["platform.format"]
    assert any("HDF5" in message for field, message in errors)
    bad = CollectionConfig.from_dict({**legacy_data(), "platform": {"task_id": 0, "format": "HDF5", "batch_size": 0,
                                                                   "credential_id": "dev1"}})
    assert [e.field for e in validate(bad, *registries)] == ["platform.task_id", "platform.batch_size"]
    legacy = CollectionConfig.from_dict({**legacy_data(), "platform": {"task_id": 7, "format": "HDF5",
                                                                       "batch_size": 5}})
    assert [e.message for e in validate(legacy, *registries)] == ["未指定设备凭证"]     # 旧配置没有记录设备凭证


def test_platform_lerobot_ignores_foreign_output_dir(tmp_path, registries):
    output = tmp_path / "shared"
    output.mkdir()
    (output / "stale.txt").write_text("x", encoding="utf-8")
    base = {**legacy_data(), "storage": {"format": "lerobot", "output_dir": str(output), "options": {}}}
    errors = validate(CollectionConfig.from_dict(base), *registries)
    assert [e.field for e in errors] == ["storage.output_dir"]
    bound = {**base, "platform": {"task_id": 7, "format": "LEROBOT", "batch_size": 5, "credential_id": "dev1"}}
    assert [e.field for e in validate(CollectionConfig.from_dict(bound), *registries)] == []


# ---------- 平台设置、设备凭证与工单运行参数 ----------


def test_settings_round_trip(tmp_path):
    path = tmp_path / "platform.json"
    assert save_settings(PlatformSettings(base_url="http://127.0.0.1:8080"), path) == path
    assert load_settings(path) == PlatformSettings(base_url="http://127.0.0.1:8080")
    assert json.loads(path.read_text(encoding="utf-8")) == {"base_url": "http://127.0.0.1:8080", "version": 2}


def test_legacy_settings_are_migrated(tmp_path, monkeypatch):
    """旧版设置里的设备凭证迁入凭证列表；服务器地址保留，运行参数没有对应的工单，不保留。"""
    monkeypatch.setattr(platform_settings, "settings_path", lambda: tmp_path / "platform.json")
    legacy = {"base_url": "http://127.0.0.1:8080", "credential": "secret-token",
              "scene_config": "example.yaml", "version": 1}
    (tmp_path / "platform.json").write_text(json.dumps(legacy), encoding="utf-8")
    assert load_settings() == PlatformSettings(base_url="http://127.0.0.1:8080")
    assert load_credentials() == [Credential("dev1", "", "secret-token")]
    assert stat.S_IMODE(os.stat(credentials_path()).st_mode) == 0o600
    assert json.loads((tmp_path / "platform.json").read_text(encoding="utf-8")) == {
        "base_url": "http://127.0.0.1:8080", "version": 2}
    save_credentials([Credential("dev1", "一号机", "secret-token")])           # 设备名称由心跳下发后保存
    load_settings()                                                # 已迁移的设置不会被再次迁移
    assert load_credentials() == [Credential("dev1", "一号机", "secret-token")]


def test_credentials_round_trip(tmp_path):
    path = tmp_path / "credentials.json"
    items = [Credential("dev1", "一号机", "token-a"), Credential("dev2", "二号机", "token-b")]
    assert save_credentials(items, path) == path
    assert load_credentials(path) == items
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert platform_settings.new_credential_id(items) == "dev3"
    assert platform_settings.new_credential_id([Credential("dev3", "x", "y")]) == "dev2"


def test_orders_are_stored_per_credential_and_work_order(tmp_path):
    path = tmp_path / "work_orders.json"
    orders = {"dev1": {"7": OrderSettings(scene_config="example.yaml", output_root="/data/a")},
              "dev2": {"7": OrderSettings(scene_config="other.yaml", output_root="/data/b")}}
    assert save_orders(orders, path) == path
    assert load_orders(path) == orders                              # 同一工单在不同凭证下各有一份
    assert load_orders(tmp_path / "absent.json") == {}
    path.write_text('{"orders": []}', encoding="utf-8")
    with pytest.raises(PlatformSettingsError):
        load_orders(path)


def test_settings_missing_file_gives_defaults(tmp_path):
    assert load_settings(tmp_path / "absent.json") == PlatformSettings()


def test_settings_invalid_content_is_reported(tmp_path):
    path = tmp_path / "platform.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(PlatformSettingsError):
        load_settings(path)
    orders = tmp_path / "work_orders.json"
    orders.write_text('{"orders": {"dev1": {"7": {"pico_port": "8001"}}}}', encoding="utf-8")
    with pytest.raises(PlatformSettingsError) as info:
        load_orders(orders)
    assert "pico_port" in str(info.value)
    for broken in ('{"base_url": 5}', "[]"):
        path.write_text(broken, encoding="utf-8")
        with pytest.raises(PlatformSettingsError):
            load_settings(path)


def test_settings_repr_hides_credential():
    assert "secret-token" not in repr(Credential("dev1", "一号机", "secret-token"))


def test_config_bound_to_platform_needs_a_credential(tmp_path, registries):
    config = build_config(make_order(), "dev1", make_run(tmp_path), registries[0])
    config.platform.credential_id = ""
    assert [e.message for e in validate(config, *registries) if e.field == "platform.credential_id"] == ["未指定设备凭证"]


def test_suggested_scene_follows_platform_hint(registries):
    """平台填写的场景名与本地场景的标题一致时预选该场景；任务类型对得上时一并预选。"""
    scenes = registries[3]
    scene = scenes.scenes()[0]
    task = scenes.tasks(scene.id)[0]
    hinted = make_order(data_config={"scene": scene.title, "taskType": task})
    assert suggest_scene(hinted, scenes) == (scene.id, task)
    unknown = make_order(data_config={"scene": "不存在的场景", "taskType": "抓取"})
    assert suggest_scene(unknown, scenes) == ("", "")


# ---------- 设备端 API 客户端 ----------


class FakeTransport:
    """按 (方法, 路径) 给出预设响应的假传输。"""

    def __init__(self):
        self.calls = []
        self.responses = {}

    def send(self, method, path, body=None, headers=None):
        self.calls.append((method, path, body, dict(headers or {})))
        response = self.responses.get((method, path))
        if response is None:
            raise AssertionError(f"未预设的请求: {method} {path}")
        if isinstance(response, Exception):
            raise response
        status, payload = response
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        return status, body

    def paths(self):
        return [(method, path) for method, path, _body, _headers in self.calls]


def envelope(data=None, code=0, message="ok"):
    return 200, {"code": code, "message": message, "data": data}


@pytest.fixture
def fake():
    return FakeTransport()


@pytest.fixture
def client(fake):
    return DeviceApiClient("secret-token", fake)


def test_heartbeat(client, fake):
    fake.responses[("POST", "/api/v1/devices/heartbeat")] = envelope(
        {"serverTime": "2026-12-11T15:30:00", "collectTaskIds": [7, 3], "streams": []})
    result = client.heartbeat()
    assert result.collect_task_ids == (7, 3) and result.server_time == "2026-12-11T15:30:00"
    method, path, body, headers = fake.calls[0]
    assert (method, path) == ("POST", "/api/v1/devices/heartbeat")
    assert json.loads(body) == {}                                   # 空心跳体，带 JSON 类型
    assert headers == {CREDENTIAL_HEADER: "secret-token", "Content-Type": "application/json"}


def test_list_and_get_work_orders(client, fake):
    fake.responses[("GET", "/api/v1/device/collect-tasks")] = envelope([
        # 平台把 long 型 ID 序列化为字符串（避免 JS 精度丢失）
        {"taskId": "7", "name": "搬运", "state": "WORKING", "trajectoryCount": 50, "trajectoryReadyCount": 20},
        {"taskId": 8, "name": "抓取", "state": "PENDING", "trajectoryCount": None, "trajectoryReadyCount": 4},
    ])
    orders = client.list_work_orders()
    assert [(o.task_id, o.trajectory_count, o.trajectory_ready_count) for o in orders] == [(7, 50, 20), (8, None, 4)]

    fake.responses[("GET", "/api/v1/device/collect-tasks/7")] = envelope({
        "taskId": "2131583443628130305", "name": "搬运", "state": "WORKING", "trajectoryCount": 50, "trajectoryReadyCount": 20,
        "remainingTrajectoryCount": 30,
        "dataConfig": {"action": {"actuatorNames": ["gripper_ctrl"]}, "state": {"jointNames": ["arm_joint_qpos"],
                              "siteNames": [], "sensor": {"sensorNames": []}},
                              "camera": {"cameraNames": ["camera_head"]}},
        "robotModel": {"id": 3, "name": "openloong"},
        "upload": {"partSize": 1024, "maxConcurrency": 2, "formats": ["HDF5"]},
    })
    order = client.get_work_order(7)
    assert order.task_id == 2131583443628130305 and order.remaining_count == 30
    assert order.data_config["action"]["actuatorNames"] == ["gripper_ctrl"]
    assert order.camera_names == ("camera_head",)
    assert order.robot_model["name"] == "openloong" and order.upload["partSize"] == 1024


def test_upload_calls(client, fake):
    files = [UploadFile("a.mp4", 10, "0" * 32)]
    fake.responses[("POST", "/api/v1/device/collect-tasks/7/uploads")] = envelope(
        {"duplicate": False, "uploads": [{"relativePath": "a.mp4", "uploadId": "u1", "partSize": 4,
                                          "maxConcurrency": 2}]})
    for number in (1, 2):
        fake.responses[("PUT", f"/api/v1/device/uploads/u1/parts/{number}")] = envelope()
    fake.responses[("POST", "/api/v1/device/uploads/u1/complete")] = envelope()
    plan = client.create_batch(7, "batch-1", "HDF5", files)
    assert plan.duplicate is False
    assert plan.uploads[0].upload_id == "u1" and plan.uploads[0].part_size == 4
    method, path, body, _headers = fake.calls[0]
    assert (method, path) == ("POST", "/api/v1/device/collect-tasks/7/uploads")
    assert json.loads(body) == {"batchKey": "batch-1", "format": "HDF5",
                                "files": [{"relativePath": "a.mp4", "fileSize": 10, "md5": "0" * 32}]}

    client.upload_part("u1", 1, b"abcd", "ff")
    client.upload_part("u1", 2, b"efgh", "00")
    client.complete("u1")
    method, path, body, headers = fake.calls[1]
    assert (method, path, body) == ("PUT", "/api/v1/device/uploads/u1/parts/1", b"abcd")
    assert headers[PART_MD5_HEADER] == "ff" and headers[CREDENTIAL_HEADER] == "secret-token"
    assert fake.calls[2][:3] == ("PUT", "/api/v1/device/uploads/u1/parts/2", b"efgh")
    assert fake.calls[3][:3] == ("POST", "/api/v1/device/uploads/u1/complete", None)


def test_error_decoding(client, fake):
    fake.responses[("POST", "/api/v1/devices/heartbeat")] = (401, {"code": 30005, "message": "凭证无效", "data": None})
    with pytest.raises(DeviceApiError) as info:
        client.heartbeat()
    assert info.value.credential_invalid and info.value.code == 30005 and info.value.http_status == 401
    assert str(info.value) == "凭证无效"

    fake.responses[("GET", "/api/v1/device/collect-tasks")] = (409, {"code": 30001, "message": "状态不允许"})
    with pytest.raises(DeviceApiError) as info:
        client.list_work_orders()
    assert info.value.code == 30001 and not info.value.credential_invalid


@pytest.mark.parametrize("raw", [b"", b"<html>502</html>", b'{"data": 1}', b'{"code": "0"}'])
def test_undecodable_response_has_no_code(client, fake, raw):
    fake.responses[("GET", "/api/v1/device/collect-tasks")] = (502, raw)
    with pytest.raises(DeviceApiError) as info:
        client.list_work_orders()
    assert info.value.code is None and info.value.http_status == 502


def test_transport_failures_carry_no_code(client, fake):
    fake.responses[("GET", "/api/v1/device/collect-tasks")] = DeviceApiError(None, None, "无法连接数据平台")
    with pytest.raises(DeviceApiError) as info:
        client.list_work_orders()
    assert info.value.code is None

    class BrokenTransport:
        def send(self, method, path, body=None, headers=None):
            raise OSError("socket closed")

    client = DeviceApiClient("secret-token", BrokenTransport())
    with pytest.raises(DeviceApiError) as info:
        client.list_work_orders()
    assert info.value.code is None and "socket closed" not in str(info.value)


def test_client_rejects_empty_credential():
    with pytest.raises(ValueError):
        DeviceApiClient("", FakeTransport())


def test_requests_transport_hides_details(monkeypatch):
    import requests

    def fail(self, *args, **kwargs):
        raise requests.exceptions.ConnectionError("http://user:pass@host/secret")

    monkeypatch.setattr(requests.Session, "request", fail)
    with pytest.raises(DeviceApiError) as info:
        RequestsTransport("http://127.0.0.1:8080/").send("GET", "/api/v1/device/collect-tasks")
    assert "ConnectionError" in str(info.value) and "pass" not in str(info.value)


def test_base_url_normalization():
    from collection.device_api import normalize_base_url

    assert normalize_base_url("http://h:8080/") == "http://h:8080"
    assert normalize_base_url(" http://h:8080/api/v1 ") == "http://h:8080"
