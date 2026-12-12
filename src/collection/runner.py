"""按配置装配并运行一次采集。装配顺序与既有采集脚本一致：
设备 → 场景管理器 → 存储 → 管理器 → 控制器 → 任务 → 回调 → ``run()``。
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Callable

from collection.batching import RunBatches
from collection.config import CollectionConfig, ConfigError, SceneConfig, validate
from collection.device_api import DeviceApiClient, RequestsTransport
from collection.platform_settings import PlatformSettingsError, load_credentials, load_settings
from collection.progress import PHASE_INIT, ProgressCallback, ProgressEvent
from collection.registry import (
    FormatContext,
    ModeContext,
    default_registries,
    make_close_callback,
    open_lerobot_batch,
)
from collection.robot_profile import ConfigurableRobotProfile
from collection.streamer import AvOutputFactory, StreamRelay, WebSocketFrameSourceFactory
from collection.uploader import DRAIN_TIMEOUT, BatchUploader, UploadBatch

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
    uploaded_batches: int = 0      # 以下三项仅在配置绑定平台工单时有意义
    failed_batches: int = 0        # 上传失败的批次数
    pending_batches: int = 0      # 运行结束时仍未上传完的批次数


@dataclass
class LiveStreams:
    """采集期间的相机实时预览推流。

    ``recorder_manager`` 由主线程在相机启动后填入，供推流线程解析各相机的视频流端口；填入之前
    无法解析端口，推流线程会按退避间隔重试。
    """
    relay: StreamRelay
    recorder_manager: list = field(default_factory=list)


class CollectionRunner:
    """读取一份配置，装配全部组件并运行到结束。

    Args:
        config: 采集配置。
        event_sink: 进度事件接收函数，每个事件调用一次。绑定平台工单时还会收到上传线程发出的事件，
            因此须保证线程安全。
        registries: （机器人、模式、格式、场景）注册表；缺省使用内置注册表。
        client: 平台设备端 API 客户端；配置绑定平台工单时使用，缺省根据本地平台设置创建。
    """

    def __init__(self, config: CollectionConfig, event_sink: Callable[[ProgressEvent], None], registries=None,
                 client: DeviceApiClient | None = None):
        self._robots, self._modes, self._formats, self._scenes = registries or default_registries()
        errors = validate(config, self._robots, self._modes, self._formats, self._scenes)
        if errors:
            raise ConfigError("配置校验失败: " + "; ".join(f"{e.field}: {e.message}" for e in errors))
        self._config = config
        self._sink = event_sink
        self._stop_lock = threading.Lock()
        self._stop_requested = False
        self._shutdown_manager: Callable[[], None] = lambda: None
        self._client = client
        if config.platform is not None and client is None:
            self._client = self._platform_client(config.platform.credential_id)

    @staticmethod
    def _platform_client(credential_id: str) -> DeviceApiClient:
        """绑定平台工单的运行需要服务器地址与设备凭证：地址取自平台设置，凭证按配置里记录的
        设备凭证 id 从本地凭证列表读取。"""
        try:
            settings = load_settings()
            credentials = load_credentials()
        except PlatformSettingsError as e:
            raise ConfigError(str(e)) from e
        if not settings.base_url:
            raise ConfigError("尚未配置数据平台：请在“平台工单”页的平台设置中填写服务器地址")
        credential = next((item for item in credentials if item.id == credential_id), None)
        if credential is None:
            raise ConfigError("本次采集使用的设备凭证已不存在：请在“平台工单”页重新选择设备凭证后再开始采集")
        try:
            return DeviceApiClient(credential.credential, RequestsTransport(settings.base_url))
        except ValueError as e:                  # 凭证为空等无效取值
            raise ConfigError(f"设备凭证无效：{e}") from e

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
        manager = self._build_manager(robot, profile, storage, device, scene_manager, default_joint_values)
        uploader, batches, streams = self._start_upload(fmt.id, output_dir, storage, manager.env, robot.id,
                                                        cameras_conf, options)
        self._count_saved(storage, progress, batches)
        self._feed_command_observation(storage, profile, fmt.id)
        close_format: Callable[[], None] | None = None
        closed = False
        run_entered = False
        result = RunSummary(0, 0, config.episodes.target_success, REASON_USER_STOP, storage.dataset_path)

        def run_close() -> None:
            """收尾回调：执行格式收尾。收尾正常完成时，整场数据才算完整。"""
            nonlocal closed
            if close_format is not None:
                close_format()
                closed = True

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
            if streams is not None:
                # 相机已启动：把录制管理器交给推流线程解析端口（管理器只能在主线程创建）
                streams.recorder_manager.append(env.get_recorder_manager())
            context = FormatContext(env, robot.id, cameras_conf, options)
            if batches is not None and batches.needs_dataset_rotation:
                batches.open_first_dataset()
                close_format = batches.close_dataset
            else:
                close_format = fmt.prepare(context, storage) or (lambda: None)
            manager.save_video = fmt.id == "hdf5"
            manager.register_episode_callback(progress)
            manager.register_episode_callback(make_close_callback(run_close))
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
            if not run_entered:
                run_close()
            if batches is not None:
                batches.finish(complete=closed)
            if streams is not None:
                try:
                    streams.relay.stop()      # 先停推流，再关闭仿真环境（相机视频流随之中断）
                except Exception:
                    logger.exception("停止相机推流失败")
            try:
                self._shutdown_manager = lambda: None
                manager.env.close()
            except Exception:
                logger.exception("关闭仿真环境失败")
            try:
                scene_manager.cleanup_spawned()
            except Exception:
                logger.exception("清理场景失败")
            if uploader is not None:
                stats = uploader.finish(DRAIN_TIMEOUT)
                result.uploaded_batches = stats.uploaded
                result.failed_batches = stats.failed
                result.pending_batches = stats.pending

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

    def _start_upload(self, format_id: str, output_dir: str, storage, env, robot_id: str, cameras_conf: dict,
                      options: dict):
        """绑定平台工单时启动后台上传线程和相机推流并创建批次规划；否则返回 ``(None, None, None)``。

        推流指令随心跳响应下发（见 ``collection.streamer``）。推流线程通过公共接口
        ``env.get_recorder_manager().get_recorder(相机名).port`` 解析相机视频流的端口。
        """
        platform = self._config.platform
        if platform is None:
            return None, None, None

        recorder_manager: list = []      # 主线程在相机启动后填入，推流线程只读

        def resolve_port(camera_name: str) -> int | None:
            """按相机名解析视频流的 WebSocket 端口；相机尚未启动时返回 ``None``，推流线程稍后重试。"""
            if not recorder_manager:
                return None
            recorder = recorder_manager[0].get_recorder(camera_name)
            return None if recorder is None else recorder.port

        streams = LiveStreams(
            StreamRelay(WebSocketFrameSourceFactory(resolve_port), AvOutputFactory(), self._sink), recorder_manager)
        uploader = BatchUploader(self._client, platform.task_id, platform.format, self._sink,
                                 on_heartbeat=streams.relay.apply)
        uploader.start()

        def enqueue(root: str, paths: list[str], episodes: int) -> None:
            uploader.enqueue(UploadBatch(root, tuple(paths), platform.format, platform.task_id, episodes))

        batches = RunBatches(
            format_id, platform.batch_size, output_dir, enqueue,
            open_dataset=lambda path: open_lerobot_batch(
                FormatContext(env, robot_id, cameras_conf, options), storage, path))
        return uploader, batches, streams

    @staticmethod
    def _count_saved(storage, progress: ProgressCallback, batches: RunBatches | None = None) -> None:
        """统计实际写入的集数：``save_data`` 正常返回才计数；绑定平台工单时同时登记一个批次。"""
        original = storage.save_data
        # HDF5 保存后存储层会切换到新的集目录，所以要在保存前记下当前集目录
        track_dir = batches is not None and hasattr(storage, "get_current_unit_path")

        def counted(*args, **kwargs):
            episode_dir = storage.get_current_unit_path() if track_dir else None
            result = original(*args, **kwargs)
            progress.note_saved()
            if batches is not None:
                batches.note_saved(episode_dir)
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
