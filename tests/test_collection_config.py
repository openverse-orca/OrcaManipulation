"""采集内核（collection 包）的一致性测试。

运行方式::

    PYTHONPATH=src python -m pytest tests/test_collection_config.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from collection.config import (  # noqa: E402
    CollectionConfig,
    ConfigError,
    SceneConfig,
    SignalSelection,
    StorageConfig,
    load_config,
    save_config,
    validate,
)
from collection.progress import ProgressCallback, ProgressEvent  # noqa: E402
from collection.robot_config import RobotConfig, build_signal_catalog, camera_short_name  # noqa: E402
from collection.robot_profile import ConfigurableRobotProfile  # noqa: E402
from collection.runtime_paths import ensure_runtime_paths  # noqa: E402

# 下面的对比对象依赖 orca_gym，须先补好搜索路径再导入
ensure_runtime_paths()

from collection.pico_check import check_pico  # noqa: E402
from collection.registry import default_registries  # noqa: E402
from collection.runner import CollectionRunner  # noqa: E402
from dataStorage.openloong_data_storage import OpenLoongRobotProfile  # noqa: E402

ROBOTS, MODES, FORMATS, SCENES = default_registries()
LEGACY_KEYS = [
    "state/joint/position", "/action/joint/position", "/action/joint/motor", "/action/effector/position",
    "/action/effector/motor", "/action/end/position", "/action/end/orientation",
]


def make_config(**overrides) -> CollectionConfig:
    robot = ROBOTS.get("openloong")
    config = CollectionConfig(
        name="demo",
        signals=SignalSelection(
            observation=robot.default_observation, action=robot.default_action,
            cameras=[c.short for c in ROBOTS.cameras("openloong")],
        ),
        storage=StorageConfig(format="hdf5", output_dir="/tmp/collection_demo", options={"video_fps": 30}),
        scene=SceneConfig(config="example.yaml", task="pick_and_place"),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def sample_obs(profile):
    """按机器人信号目录构造一份 obs 与控制器命令快照。"""
    rng = np.random.default_rng(0)
    obs = {s.key: rng.random((len(s.names), len(s.components))) for s in ROBOTS.signals("openloong")
           if not s.is_command}
    obs["/action/effector/motor"] = np.array([[120.0], [255.0]], dtype=np.float32)
    targets = {s.key: rng.random((len(s.names), len(s.components)))
               for s in ROBOTS.signals("openloong") if s.is_command}
    return obs, targets


class TestDefaultProfileMatchesLegacy:
    def test_state_and_action_layout(self):
        robot = ROBOTS.get("openloong")
        profile = ConfigurableRobotProfile(robot, robot.default_observation, robot.default_action)
        obs, targets = sample_obs(profile)
        state, action = profile.build_state(obs), profile.build_action(obs, targets)
        assert state.shape == (30,) and state.dtype == np.float32
        assert action.shape == (16,) and action.dtype == np.float32
        assert profile.state_dim == 30 and profile.action_dim == 16
        assert profile.state_names == OpenLoongRobotProfile().state_names
        assert profile.action_names == OpenLoongRobotProfile().action_names
        obs, targets = sample_obs(profile)
        legacy = OpenLoongRobotProfile()
        assert np.allclose(state, legacy.build_state(obs))
        assert np.allclose(action, legacy.build_action(obs, targets))
        assert profile.obs_keys == LEGACY_KEYS

    def test_gripper_normalized_to_unit_range(self):
        robot = ROBOTS.get("openloong")
        profile = ConfigurableRobotProfile(robot, robot.default_observation, robot.default_action)
        obs, targets = sample_obs(profile)
        np.testing.assert_allclose(profile.build_state(obs)[-2:], [120.0 / 255, 1.0], rtol=1e-5)
        np.testing.assert_allclose(profile.build_action(obs, targets)[-2:], [120.0 / 255, 1.0], rtol=1e-5)

    def test_placeholder_shapes_follow_signal_definitions(self):
        robot = ROBOTS.get("openloong")
        profile = ConfigurableRobotProfile(robot, robot.default_observation, robot.default_action)
        assert {k: v.shape for k, v in profile.placeholder_obs().items()} == {
            # 夹爪：每个夹爪 1 个驱动关节 + 5 个连杆随动关节
            "state/joint/position": (14,), "/action/joint/position": (14,), "/action/joint/motor": (14,),
            "/action/effector/position": (12,), "/action/effector/motor": (2,),
            "/action/end/position": (6,), "/action/end/orientation": (8,),
        }

    def test_dataset_attrs_cover_legacy_keys(self):
        robot = ROBOTS.get("openloong")
        attrs = ConfigurableRobotProfile(robot, robot.default_observation, robot.default_action).dataset_attrs
        for key in LEGACY_KEYS:
            assert key in attrs, key
        assert attrs["/action/end/orientation"]["quat_order"] == "xyzw"
        assert attrs["state/joint/position"]["unit"] == "rad"


class TestCustomSelection:
    def test_dimensions_follow_selection(self):
        robot = ROBOTS.get("openloong")
        profile = ConfigurableRobotProfile(robot, ["ee_position", "arm_joint_qpos"], ["gripper_ctrl"])
        assert profile.state_names[:6] == ["l_pos_x", "l_pos_y", "l_pos_z", "r_pos_x", "r_pos_y", "r_pos_z"]
        assert profile.state_dim == 20 and profile.action_dim == 2

    def test_same_entity_signals_interleave_per_entity(self):
        robot = ROBOTS.get("openloong")
        profile = ConfigurableRobotProfile(robot, ["ee_orientation", "ee_position"], ["gripper_ctrl"])
        assert profile.state_names[:4] == ["l_quat_x", "l_quat_y", "l_quat_z", "l_quat_w"]
        assert profile.state_names[4:7] == ["l_pos_x", "l_pos_y", "l_pos_z"]
        assert profile.state_names[7:11] == ["r_quat_x", "r_quat_y", "r_quat_z", "r_quat_w"]

    def test_unknown_signal_raises(self):
        robot = ROBOTS.get("openloong")
        with pytest.raises(KeyError):
            ConfigurableRobotProfile(robot, ["no_such_signal"], ["gripper_ctrl"])

    def test_command_selected_as_observation(self):
        """末端目标位姿可选为观测；默认选择不变。"""
        robot = ROBOTS.get("openloong")
        observation = robot.ordered("observation", [*robot.default_observation, "ee_target_position"])
        config = make_config(signals=SignalSelection(
            observation=observation, action=robot.default_action,
            cameras=[c.short for c in robot.camera_infos]))
        validate(config, ROBOTS, MODES, FORMATS, SCENES)
        profile = ConfigurableRobotProfile(robot, observation, robot.default_action)
        assert profile.command_observation_keys == ["/action/end/target_position"]
        assert profile.state_names[-6:] == [f"{s}_target_pos_{c}" for s in ("l", "r") for c in "xyz"]
        assert profile.state_dim == 36
        obs, targets = sample_obs(profile)
        obs.update({k: targets[k] for k in profile.command_observation_keys})
        assert np.allclose(profile.build_state(obs)[-6:], targets["/action/end/target_position"].reshape(-1))

    def test_runner_feeds_command_snapshot_into_observation(self):
        """被选为观测的命令由运行器并入观测字典；HDF5 原始格式不并入。"""
        robot = ROBOTS.get("openloong")
        profile = ConfigurableRobotProfile(robot, [*robot.default_observation, "ee_target_position"],
                                           robot.default_action)

        class FakeStorage:
            def __init__(self):
                self.calls = []

            def collection_data(self, data, env, command_targets=None, **kwargs):
                self.calls.append((data, command_targets, kwargs))

            def save_data(self):
                return None

        storage = FakeStorage()
        CollectionRunner._feed_command_observation(storage, profile, "lerobot")
        obs, targets = sample_obs(profile)
        storage.collection_data(obs, object(), simulate_index=3, command_targets=targets)
        data, seen_targets, kwargs = storage.calls[0]
        assert data["/action/end/target_position"] is targets["/action/end/target_position"]
        assert len(data) == len(obs) + 1 and seen_targets is targets and kwargs == {"simulate_index": 3}
        assert "/action/end/target_position" not in obs            # 不修改调用方的字典

        raw = FakeStorage()
        CollectionRunner._feed_command_observation(raw, profile, "hdf5")
        raw.collection_data(obs, object(), command_targets=targets)
        assert raw.calls[0][0] is obs


class TestConfig:
    def test_roundtrip(self, tmp_path):
        config = make_config()
        path = str(tmp_path / "demo.yaml")
        save_config(config, path)
        loaded = load_config(path)
        assert loaded == config
        assert loaded.created_at and loaded.updated_at

    def test_unknown_field_rejected(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("name: x\nnope: 1\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(str(path))

    def test_missing_file(self):
        with pytest.raises(ConfigError):
            load_config("/no/such/config.yaml")

    def test_default_config_validates(self):
        assert validate(make_config(), ROBOTS, MODES, FORMATS, SCENES) == []

    def test_all_errors_reported(self):
        config = make_config()
        config.robot = "no_robot"
        config.mode = "no_mode"
        config.storage.format = "no_format"
        config.storage.output_dir = ""
        config.scene.config = "no_scene.yaml"
        config.episodes.target_success = -1
        fields = {e.field for e in validate(config, ROBOTS, MODES, FORMATS, SCENES)}
        assert {"robot", "mode", "storage.format", "storage.output_dir", "scene.config",
                "episodes.target_success"} <= fields

    def test_signal_camera_and_option_errors(self):
        config = make_config()
        config.signals.observation.append("no_signal")
        config.signals.cameras.append("no_camera")
        config.storage.options["no_option"] = 1
        fields = {e.field for e in validate(config, ROBOTS, MODES, FORMATS, SCENES)}
        assert "signals.observation[4]" in fields and "signals.cameras" in fields
        assert "storage.options.no_option" in fields

    def test_scene_task_must_be_supported(self):
        config = make_config()
        config.scene.config, config.scene.task = "pose.yaml", "pick_and_place"
        errors = validate(config, ROBOTS, MODES, FORMATS, SCENES)
        assert [e.field for e in errors] == ["scene.task"]

    def test_every_format_validates_with_defaults(self, tmp_path):
        for spec in FORMATS.specs():
            config = make_config()
            config.storage.format = spec.id
            config.storage.options = {}
            config.storage.output_dir = str(tmp_path / spec.id)
            assert validate(config, ROBOTS, MODES, FORMATS, SCENES) == [], spec.id

    def test_wrong_scalar_types_are_reported_per_field(self):
        config = make_config()
        config.episodes.target_success = "50"
        config.frame_skip = 1.5
        config.time_step = None
        config.pico_port = "8001"
        fields = {e.field for e in validate(config, ROBOTS, MODES, FORMATS, SCENES)}
        assert {"episodes.target_success", "frame_skip", "time_step", "pico_port"} <= fields

    def test_duplicate_signal_is_rejected(self):
        config = make_config()
        index = len(config.signals.observation)
        config.signals.observation.append("ee_position")
        errors = validate(config, ROBOTS, MODES, FORMATS, SCENES)
        assert [e.field for e in errors] == [f"signals.observation[{index}]"]

    def test_option_ranges_and_patterns_are_checked_before_run(self):
        cases = {
            "lerobot": {"fps": 0, "repo_id": "no-slash"},
            "rlds": {"max_pending_episodes": 0, "dataset_name": "Bad-Name"},
        }
        for format_id, options in cases.items():
            config = make_config()
            config.storage.format, config.storage.output_dir = format_id, "/tmp/does_not_exist_collection"
            config.storage.options = options
            fields = {e.field for e in validate(config, ROBOTS, MODES, FORMATS, SCENES)}
            assert fields == {f"storage.options.{key}" for key in options}, format_id

    def test_lerobot_refuses_to_wipe_a_non_dataset_directory(self, tmp_path):
        def lerobot_config(output_dir):
            config = make_config()
            config.storage.format, config.storage.output_dir = "lerobot", str(output_dir)
            config.storage.options = {"repo_id": "local/demo", "fps": 30, "task": "t", "resume": True}
            return config

        foreign = tmp_path / "old_hdf5_output"
        foreign.mkdir()
        (foreign / "record.hdf5").write_bytes(b"x")
        errors = validate(lerobot_config(foreign), ROBOTS, MODES, FORMATS, SCENES)
        assert [e.field for e in errors] == ["storage.output_dir"]

        empty = tmp_path / "empty"
        empty.mkdir()
        dataset = tmp_path / "dataset"
        (dataset / "meta").mkdir(parents=True)
        (dataset / "meta" / "info.json").write_text("{}", encoding="utf-8")
        for output_dir in (empty, dataset, tmp_path / "not_created_yet"):
            assert validate(lerobot_config(output_dir), ROBOTS, MODES, FORMATS, SCENES) == []

    def test_hdf5_render_rate_follows_video_fps_option(self):
        spec = FORMATS.get("hdf5")
        assert spec.render_fps(spec.fill_options({"video_fps": 60})) == 60

    def test_camera_short_names_do_not_depend_on_prefix(self):
        robot = ROBOTS.get("openloong")
        unprefixed = RobotConfig(
            id=robot.id, title=robot.title, description=robot.description, arms=robot.arms,
            grippers=robot.grippers, base_body=robot.base_body, positions_group=robot.positions_group,
            cameras={"head_cam": {"width": 640, "height": 480}, "camera_wrist": {"width": 320, "height": 240}},
        )
        assert [c.short for c in unprefixed.camera_infos] == ["head_cam", "wrist"]
        assert list(unprefixed.filter_cameras(["head_cam"])) == ["head_cam"]
        assert camera_short_name("camera_head") == "head"

    def test_definition_sensors_become_observation_signals(self):
        robot = ROBOTS.get("openloong")
        catalog = build_signal_catalog(
            robot.arms, robot.grippers, robot.base_body,
            sensors=({"id": "force", "title": "末端力传感器", "names": ["l_force", "r_force"]},))
        sensor = catalog[-1]
        assert (sensor.id, sensor.key, sensor.kind, sensor.columns) == (
            "sensor_force", "sensor/force", "sensor", ["l_force", "r_force"])
        assert sensor.roles == ("observation",)
        with_sensor = RobotConfig(
            id=robot.id, title=robot.title, description=robot.description, arms=robot.arms,
            grippers=robot.grippers, base_body=robot.base_body, positions_group=robot.positions_group,
            signals=catalog)
        profile = ConfigurableRobotProfile(
            with_sensor, robot.default_observation + ["sensor_force"], robot.default_action)
        env = SimpleNamespace(
            model=SimpleNamespace(actuator_name2id=lambda name: 0), ctrl=[0.0], actuator=lambda name: name,
            joint=lambda name: name, query_joint_qpos=lambda names: {n: 0.1 for n in names},
            site=lambda name: name, body=lambda name: name,
            query_site_pos_and_quat_B=lambda names, bodies: {
                n: {"xpos": np.zeros(3), "xquat": np.zeros(4)} for n in names},
            sensor=lambda name: name,
            query_sensor_data=lambda objects: {"l_force": [1.5, 9.0], "r_force": [2.5]},
        )
        obs = profile.obs_callback(env)
        assert obs["sensor/force"].tolist() == [1.5, 2.5]
        assert profile.build_state(obs).shape == (32,)
        assert profile.state_names[-2:] == ["l_force", "r_force"]


class TestRegistries:
    def test_robot_shares_definition_with_conf_module(self):
        """机器人定义只有一份 YAML：注册表与 conf 模块读出的内容一致。"""
        from conf import openloong_conf
        from conf.robot_loader import load_robot_definition

        robot = ROBOTS.get("openloong")
        assert robot.id == "openloong" and robot.title == "OpenLoong"
        definition = load_robot_definition("openloong")
        assert [(a.side, a.title, a.teleop_key) for a in robot.arms] == [
            ("l", "左臂", "L_TRANSFORM"), ("r", "右臂", "R_TRANSFORM")]
        assert [(g.side, g.teleop_keys) for g in robot.grippers] == [
            ("l", ("X", "Y", "L_TRIGGER")), ("r", ("A", "B", "R_TRIGGER"))]
        for arm, name in zip(robot.arms, ("l_arm", "r_arm")):
            assert arm.params == definition[name] == getattr(openloong_conf, name)
        for gripper, name in zip(robot.grippers, ("gripper_l", "gripper_r")):
            assert gripper.params == definition[name] == getattr(openloong_conf, name)
        assert openloong_conf.base_body == robot.base_body == "base_link"
        assert openloong_conf.positions_group == robot.positions_group == 1
        assert openloong_conf.motors_group == 0
        assert robot.cameras == openloong_conf.cameras_conf
        assert list(robot.cameras) == ["camera_wrist_l", "camera_wrist_r", "camera_head"]
        # 既有脚本依赖的关节与量程
        assert openloong_conf.l_arm["joint_names"][0] == "J_arm_l_01"
        assert openloong_conf.l_arm["motors_ranges"][0] == [-80, 80]
        assert openloong_conf.gripper_l["actuator_ranges"][0] == [0, 255]
        with pytest.raises(FileNotFoundError):
            load_robot_definition("no_such_robot")
    def test_unknown_ids_raise(self):
        with pytest.raises(KeyError):
            ROBOTS.get("no_robot")
        with pytest.raises(KeyError):
            MODES.get("no_mode")
        with pytest.raises(KeyError):
            FORMATS.get("no_format")
        with pytest.raises(KeyError):
            SCENES.load("../outside.yaml")

    def test_builtin_registrations(self):
        assert ROBOTS.ids() == ["openloong"]
        assert [s.id for s in MODES.specs()] == ["teleop"]
        assert MODES.get("teleop").requires_pico
        assert {f.id for f in FORMATS.specs()} == {"hdf5", "lerobot", "robomimic", "rlds"}

    def test_scenes_and_tasks(self):
        scenes = {s.id: s for s in SCENES.scenes()}
        assert "example.yaml" in scenes
        assert SCENES.tasks("example.yaml")[0] == "pick_and_place"
        assert scenes["pose.yaml"].task_types == ["collect_only"]

    def test_camera_filter_keeps_original_order(self):
        robot = ROBOTS.get("openloong")
        assert list(robot.filter_cameras(["head", "wrist_l"])) == ["camera_wrist_l", "camera_head"]

    def test_hdf5_storage_builds_from_config(self):
        robot = ROBOTS.get("openloong")
        profile = ConfigurableRobotProfile(robot, robot.default_observation, robot.default_action)
        storage = FORMATS.build("hdf5", profile, "/tmp/collection_demo", {})
        assert storage.video_fps == 30
        assert storage.dataset_path == "/tmp/collection_demo"


class TestPicoCheck:
    @staticmethod
    def fake_runner(responses):
        calls = []

        def run(command, timeout):
            calls.append(command)
            return responses[command[1]]

        return run, calls

    def test_three_checks_in_order_when_connected(self):
        run, calls = self.fake_runner({
            "version": (True, "Android Debug Bridge version 1.0.41"),
            "devices": (True, "List of devices attached\n2616JXCdevice device\n"),
            "reverse": (True, "8001\n"),
        })
        results = check_pico(8001, runner=run)
        assert [r.name for r in results] == ["adb 可用", "Pico 已连接", "端口转发"]
        assert all(r.passed for r in results)
        assert calls[2] == ["adb", "reverse", "tcp:8001", "tcp:8001"]

    def test_unauthorized_device_reports_hint(self):
        run, _ = self.fake_runner({
            "version": (True, "Android Debug Bridge version 1.0.41"),
            "devices": (True, "List of devices attached\nABC unauthorized\n"),
            "reverse": (False, "error: closed"),
        })
        results = check_pico(runner=run)
        assert [r.passed for r in results] == [True, False, False]
        assert "unauthorized" in results[1].detail and results[1].hint

    def test_missing_adb_does_not_raise(self):
        run, _ = self.fake_runner({"version": (False, "No such file"), "devices": (False, ""), "reverse": (False, "")})
        assert len(check_pico(runner=run)) == 3

    def test_adb_startup_banner_is_not_a_device_state(self):
        run, _ = self.fake_runner({
            "version": (True, "Android Debug Bridge version 1.0.41"),
            "devices": (True, "* daemon not running; starting now at tcp:5037\n"
                               "* daemon started successfully\nList of devices attached\n\n"),
            "reverse": (False, ""),
        })
        results = check_pico(runner=run)
        assert results[1].detail == "未检测到设备"


class TestProgressProtocol:
    def test_line_roundtrip(self):
        event = ProgressEvent("episode_end", {"episode": 3, "success": True, "frames": 120})
        line = event.to_line()
        assert "\n" not in line and line.startswith("[COLLECT] ")
        assert ProgressEvent.parse_line(line) == event

    def test_non_status_lines_ignored(self):
        assert ProgressEvent.parse_line("2026-01-01 INFO something happened") is None
        assert ProgressEvent.parse_line("[COLLECT] not json") is None

    def test_stop_is_requested_only_after_target_episode_is_saved(self):
        """管理器主循环先查停止标志再存盘：成功回调里不能停，最后一集存盘后才停。"""
        requests = []
        progress = ProgressCallback(lambda event: None, target_success=2)
        progress.request_shutdown = lambda: requests.append(progress.written)

        progress.on_episode_end(task_is_success=True)
        assert requests == []
        progress.note_saved()
        assert requests == []

        progress.on_episode_end(task_is_success=True)
        assert requests == []  # 第 2 集成功但还没写入
        progress.note_saved()
        assert requests == [2]  # 写入第 2 集后才请求停止

    def test_target_still_reached_when_a_success_is_discarded(self):
        requests = []
        progress = ProgressCallback(lambda event: None, target_success=1)
        progress.request_shutdown = lambda: requests.append(progress.written)
        progress.on_episode_end(task_is_success=True)  # 帧数不足被管理器丢弃，不会 note_saved
        assert requests == []
        progress.on_episode_end(task_is_success=True)
        progress.note_saved()
        assert requests == [1]
