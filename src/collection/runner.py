"""按配置装配并运行一次采集。装配顺序与既有采集脚本一致：
设备 → 场景管理器 → 存储 → 管理器 → 控制器 → 任务 → 回调 → ``run()``。
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Callable

from collection.config import CollectionConfig, ConfigError, SceneConfig, validate
from collection.progress import PHASE_INIT, ProgressCallback, ProgressEvent
from collection.registry import FormatContext, ModeContext, default_registries, make_close_callback
from collection.robot_profile import ConfigurableRobotProfile

logger = logging.getLogger("collection")

REASON_TARGET = "target_reached"
REASON_USER_STOP = "user_stop"
REASON_ERROR = "error"
REASON_ENGINE_LOST = "engine_lost"

# 与既有采集脚本一致的环境入口
ENTRY_POINT = "envs.dataCollection.dataCollection_env:DataCollectionEnv"


@dataclass
class RunSummary:
    episodes: int
    success_total: int
    target: int
    reason: str
    output_path: str
    incomplete: bool = False
    message: str = ""


class CollectionRunner:
    """读取一份配置，装配全部组件并运行到结束。

    Args:
        config: 采集配置。
        event_sink: 进度事件接收函数，每个事件调用一次。
        registries: （机器人、模式、格式、场景）注册表；缺省使用内置注册表。
    """

    def __init__(self, config: CollectionConfig, event_sink: Callable[[ProgressEvent], None], registries=None):
        self._robots, self._modes, self._formats, self._scenes = registries or default_registries()
        errors = validate(config, self._robots, self._modes, self._formats, self._scenes)
        if errors:
            raise ConfigError("配置校验失败: " + "; ".join(f"{e.field}: {e.message}" for e in errors))
        self._config = config
        self._sink = event_sink
        self._stop_lock = threading.Lock()
        self._stop_requested = False
        self._shutdown_manager: Callable[[], None] = lambda: None

    def request_stop(self) -> None:
        """请求优雅停止：主循环在当前操作结束后退出。幂等，可从任意线程调用。"""
        with self._stop_lock:
            self._stop_requested = True
        self._shutdown_manager()

    def _stop_received(self) -> bool:
        with self._stop_lock:
            return self._stop_requested

    def run(self) -> RunSummary:
        """运行一次采集。须在进程主线程调用（管理器在构造时注册 SIGINT 处理器）。"""
        config = self._config
        self._sink(ProgressEvent("phase", {"phase": PHASE_INIT}))
        robot = self._robots.get(config.robot)
        mode = self._modes.get(config.mode)
        fmt = self._formats.get(config.storage.format)
        options = fmt.fill_options(config.storage.options)
        output_dir = os.path.abspath(os.path.expanduser(config.storage.output_dir))
        cameras_conf = robot.filter_cameras(config.signals.cameras)
        scene_yaml = self._scenes.load(config.scene.config)
        profile = ConfigurableRobotProfile(robot, config.signals.observation, config.signals.action)
        default_joint_values = {
            joint: value
            for arm in robot.arms
            for joint, value in zip(arm.params["joint_names"], arm.params["neutral_joint_values"])
        }

        from scene.scene_manager import SceneManager

        device = mode.create_device(config.pico_port)
        scene_manager = SceneManager(config.orcagym_addr, config=scene_yaml)
        storage = self._formats.build(fmt.id, profile, output_dir, options)
        progress = ProgressCallback(self._sink, config.episodes.target_success, storage)
        self._count_saved(storage, progress)
        self._feed_command_observation(storage, profile, fmt.id)
        manager = self._build_manager(robot, profile, storage, device, scene_manager, default_joint_values)
        close_format: Callable[[], None] | None = None
        run_entered = False
        result = RunSummary(0, 0, config.episodes.target_success, REASON_USER_STOP, storage.dataset_path)

        try:
            scene_manager.show_ui_message(1, "开始仿真程序，请按左右摇杆进行操作", "0xffff00", showtime=10)
            scene_manager.get_scene_data("collection.worker", "beginscene")
            env = manager.env
            env.reset()
            manager.render_fps = fmt.render_fps(options)
            manager.set_disable_actuator_group([robot.positions_group])
            mode.setup(ModeContext(robot, manager, env))
            manager.set_task(self._create_task(env, scene_yaml, config.scene))
            storage.setup_cameras(env, cameras_conf, show_viewer=fmt.show_viewer)
            close_format = fmt.prepare(FormatContext(env, robot.id, cameras_conf, options), storage) or (lambda: None)
            manager.save_video = fmt.id == "hdf5"
            manager.register_episode_callback(progress)
            manager.register_episode_callback(make_close_callback(close_format))
            self._shutdown_manager = manager.request_shutdown
            if self._stop_received():
                result.reason = REASON_USER_STOP
            else:
                run_entered = True
                manager.run()
                result.reason = self._final_reason(manager, progress)
        except Exception as e:
            logger.exception("采集运行异常")
            result.reason = REASON_ERROR
            result.message = str(e)
        finally:
            if not run_entered and close_format is not None:
                close_format()
            try:
                self._shutdown_manager = lambda: None
                manager.env.close()
            except Exception:
                logger.exception("关闭仿真环境失败")
            try:
                scene_manager.cleanup_spawned()
            except Exception:
                logger.exception("清理场景失败")

        result.episodes = progress.episodes
        result.success_total = progress.success_total
        result.incomplete = progress.success_total > progress.written
        return result

    def _build_manager(self, robot, profile, storage, device, scene_manager, default_joint_values):
        from dataCollectionManager.data_collection_manager import DataCollectionManager

        def obs_callback(env) -> dict:
            if env.model.nu == 0:
                return profile.placeholder_obs()
            return profile.obs_callback(env)

        return DataCollectionManager(
            agent_name=robot.id,
            env_name="DataCollection",
            entry_point=ENTRY_POINT,
            default_joint_values=default_joint_values,
            obs_callback=obs_callback,
            env_index=0,
            device=device,
            scene_manager=scene_manager,
            data_storage=storage,
            frame_skip=self._config.frame_skip,
            time_step=self._config.time_step,
            mjc_agent_prefix=self._config.mjc_agent_prefix,
        )

    @staticmethod
    def _count_saved(storage, progress: ProgressCallback) -> None:
        """统计实际写入的集数：``save_data`` 正常返回才计数。"""
        original = storage.save_data

        def counted(*args, **kwargs):
            result = original(*args, **kwargs)
            progress.note_saved()
            return result

        storage.save_data = counted

    @staticmethod
    def _feed_command_observation(storage, profile, format_id: str) -> None:
        """把被选为观测的控制器命令并入传给存储层的观测字典。

        命令快照不在环境观测里，而是每步由数采管理器单独收集；存储层用观测字典构造 state，
        所以这里把同一步的命令快照补进观测字典。HDF5 原始格式按键逐条写入并对命令键有自己的
        移位规则，并入会破坏行数，因此不处理（它本来就单独记录命令键）。
        """
        keys = profile.command_observation_keys
        if not keys or format_id == "hdf5":
            return
        original = storage.collection_data

        def fed(data, env, command_targets=None, *args, **kwargs):
            if command_targets:
                data = {**data, **{key: command_targets[key] for key in keys if key in command_targets}}
            return original(data, env, command_targets=command_targets, *args, **kwargs)

        storage.collection_data = fed

    def _final_reason(self, manager, progress: ProgressCallback) -> str:
        target = self._config.episodes.target_success
        if self._stop_received():
            return REASON_USER_STOP
        if not manager.shutdown_requested:
            # 主循环未被请求停止却结束了（如场景无法更新）
            return REASON_ERROR
        if target > 0 and progress.success_total >= target:
            return REASON_TARGET
        return REASON_ENGINE_LOST

    @staticmethod
    def _create_task(env, scene_yaml: dict, scene: SceneConfig) -> object:
        """任务创建规则对四种格式一致：抓取任务 → ``PickPlaceTask``，否则 ``EmptyTask``。"""
        from scene.scene_config_util import should_use_empty_task
        from task.abstract_task import EmptyTask
        from task.pick_place_task import PickPlaceTask

        if scene.task == "pick_and_place" and not should_use_empty_task(scene_yaml, scene.config):
            return PickPlaceTask(env)
        return EmptyTask(env)
