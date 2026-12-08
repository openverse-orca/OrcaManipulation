import abc
import json
import logging
import os
import shutil
import warnings
import h5py
from orca_gym.environment.orca_gym_local_env import OrcaGymLocalEnv
import uuid
import numpy as np

from dataStorage.robot_profile import RobotProfile

_logger = logging.getLogger(__name__)

# cameras_conf 传感器开关 → 流类型（用于 viewer 显示与 episode 视频保存）
_CAMERA_TYPE_BY_CAPTURE_PROP: dict[str, str] = {
    "capture_rgb": "color",
    "capture_depth": "depth",
    "capture_normal": "normal",
    "capture_object_color": "object_color",
}


class AbstractDataStorage(metaclass=abc.ABCMeta):
    """数据存储抽象基类（格式无关）。

    持有 ``RobotProfile`` 实例，把 ``obs_callback`` 委托给 profile。
    负责格式无关的通用逻辑：路径管理、相机生命周期、episode 录制起止索引。

    子类需实现格式相关的 ``collection_data`` / ``save_data`` / ``clear_data``。

    Attributes:
        dataset_path: 数据集保存根目录。
        robot_profile: 机器人型号 profile（提供 ``obs_callback`` / ``build_state``
            / ``state_dim`` / ``state_names``）。
        video_fps: 保存视频时的固定帧率。``None``（默认）按每帧实际时间戳写
            PTS（可变帧率）；设为正数时按固定帧间隔写 PTS（恒定帧率）。
    """

    def __init__(
        self,
        dataset_path: str,
        robot_profile: RobotProfile,
        video_path: str | None = None,
        metadata_path: str | None = None,
    ):
        """初始化数据存储。

        Args:
            dataset_path: 数据集保存根目录。
            robot_profile: 机器人型号 profile 实例。
            video_path: 视频文件保存目录（相对 unit_path，HDF5 子类使用）。
            metadata_path: 元数据文件路径。
        """
        if not os.path.exists(dataset_path):
            os.makedirs(dataset_path)

        self.dataset_path = dataset_path
        self._robot_profile = robot_profile
        self.video_path = video_path
        self.metadata_path = metadata_path
        self.data: dict = {}

        # 保存视频时写 PTS 的固定帧率；None 表示按每帧实际时间戳写（可变帧率）
        self.video_fps: float | None = None

        # 相机配置：由子类或外部脚本通过 ``setup_cameras`` 注入。
        # 格式：{camera_name: {属性键值对}}，例如
        #   {"camera_wrist_l": {"Width": 1080, "Height": 720, "UseNvenc": True,
        #                       "capture_rgb": True, "capture_depth": True}}
        # 为 None 时表示未配置相机，``setup_cameras`` / ``start_recording`` 等相机
        # 相关方法将为 no-op。
        self._cameras_conf: dict | None = None

    def begin_save_video(self, env: OrcaGymLocalEnv):
        """[Deprecated] 开始保存视频（引擎侧 MP4 录制已废弃）。

        .. deprecated::
            引擎侧 MP4 录制已被客户端 PyAV remux 录制取代。请使用
            ``setup_cameras`` + ``start_episode_recording`` +
            ``stop_episode_recording`` 三段式接口。本方法为 no-op 并发出
            ``DeprecationWarning``。
        """
        warnings.warn(
            "begin_save_video is deprecated. Use setup_cameras + "
            "start_episode_recording + stop_episode_recording instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    def stop_save_video(self, env: OrcaGymLocalEnv):
        """[Deprecated] 停止保存视频（引擎侧 MP4 录制已废弃）。

        .. deprecated::
            引擎侧 MP4 录制已被客户端 PyAV remux 录制取代。本方法为 no-op
            并发出 ``DeprecationWarning``。
        """
        warnings.warn(
            "stop_save_video is deprecated. Use stop_episode_recording instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    # --- 相机生命周期接口（基于 OrcaGym 客户端 PyAV remux 录制） ---

    def setup_cameras(self, env: OrcaGymLocalEnv, cameras_conf: dict, show_viewer: bool = False) -> None:
        """注入相机配置并启动串流（在 run() 主循环前调用）。

        本方法将 ``cameras_conf`` 保存到 ``self._cameras_conf``，并对每个相机
        调用 ``env.start_streaming`` 配置相机属性、开启推流和录制器。若
        ``show_viewer=True``，还会根据每个相机的 ``capture_rgb`` /
        ``capture_depth`` / ``capture_normal`` / ``capture_object_color`` 配置
        调用 ``env.show_camera`` 启动 viewer 显示。

        Args:
            env: OrcaGym 环境。
            cameras_conf: 相机配置字典，格式为
                ``{camera_name: {属性键值对}}``，例如
                ``{"camera_wrist_l": {"Width": 1080, "Height": 720,
                "UseNvenc": True, "capture_rgb": True, "capture_depth": True}}``。
                鱼眼相机可附加 ``camera_model=2`` 及 ``fisheye_*`` 参数（经
                gRPC 下发，鱼眼流复用 color 通道推流与录制）。
            show_viewer: 是否启动 viewer 显示窗口。默认 ``True``。仅对配置中
                ``capture_rgb=True`` 的相机显示 color 流，``capture_depth=True``
                的相机显示 depth 流，``capture_normal=True`` 显示 normal 流，
                ``capture_object_color=True`` 显示 object_color 流。
        """
        self._cameras_conf = dict(cameras_conf)
        for camera_name, props in self._cameras_conf.items():
            env.start_streaming(camera_name, **props)
            if show_viewer:
                for prop_key, camera_type in _CAMERA_TYPE_BY_CAPTURE_PROP.items():
                    if props.get(prop_key, False):
                        env.show_camera(camera_name, camera_type=camera_type)

    def start_episode_recording(self, env: OrcaGymLocalEnv, episode_index: int, start_simulate_index: int) -> None:
        """记录 episode 起始仿真步索引（在 episode 开始时调用）。

        本方法仅记录 ``self._episode_start_sim_idx`` 和 ``self._episode_index``，
        不调用任何录制接口。实际的视频保存在 ``save_data`` 中通过
        ``_save_episode_videos`` 执行（任务成功时才保存，避免任务失败时
        浪费 remux 性能）。

        Args:
            env: OrcaGym 环境（保留用于子类扩展，基类未使用）。
            episode_index: 当前 episode 索引（用于生成输出文件名）。
            start_simulate_index: episode 起始仿真步索引。
        """
        self._episode_start_sim_idx = start_simulate_index
        self._episode_index = episode_index
        self._episode_end_sim_idx = None  # 重置结束索引，等待 stop_episode_recording 设置

    def stop_episode_recording(self, env: OrcaGymLocalEnv, end_simulate_index: int) -> None:
        """记录 episode 结束仿真步索引（在 episode 结束时调用）。

        本方法仅记录 ``self._episode_end_sim_idx``，不调用 ``save_streaming``。
        实际的视频保存在 ``save_data`` 中通过 ``_save_episode_videos`` 执行。

        任务失败时 ``clear_data`` 会重置 episode 索引，不会触发视频保存。

        Args:
            env: OrcaGym 环境（保留用于子类扩展，基类未使用）。
            end_simulate_index: episode 结束仿真步索引。
        """
        self._episode_end_sim_idx = end_simulate_index

    def _save_episode_videos(self, env: OrcaGymLocalEnv) -> dict:
        """保存 episode 区间的视频流为 MP4（在 ``save_data`` 中调用）。

        对每个已配置的相机，根据其 ``capture_rgb`` / ``capture_depth`` /
        ``capture_normal`` / ``capture_object_color`` 配置
        调用 ``env.save_streaming``，将 ``[episode_start_sim_idx,
        episode_end_sim_idx]`` 区间保存为独立 MP4 文件。视频 PTS 的帧率由
        ``self.video_fps`` 决定：``None`` 按实际时间戳，正数则固定帧率。

        本方法为内部方法，由 ``save_data`` 在任务成功保存数据时调用。
        若未通过 ``setup_cameras`` 配置相机，或未通过
        ``start/stop_episode_recording`` 设置起止索引，本方法为 no-op。

        Args:
            env: OrcaGym 环境。

        Returns:
            保存结果字典 ``{camera_name: {camera_type: RemuxResult}}``。
        """
        if self._cameras_conf is None:
            return {}

        start_sim_idx = getattr(self, "_episode_start_sim_idx", None)
        end_sim_idx = getattr(self, "_episode_end_sim_idx", None)

        if start_sim_idx is None or end_sim_idx is None:
            # episode 未完整录制（未调用 start/stop），跳过
            return {}

        video_dir = self.get_video_absolute_path()
        os.makedirs(video_dir, exist_ok=True)

        results: dict[str, dict[str, object]] = {}
        for camera_name, props in self._cameras_conf.items():
            cam_results: dict[str, object] = {}
            # 根据 capture_* 开关决定保存哪些流类型
            cam_types_to_save = [
                camera_type
                for prop_key, camera_type in _CAMERA_TYPE_BY_CAPTURE_PROP.items()
                if props.get(prop_key, False)
            ]

            for cam_type in cam_types_to_save:
                # 每个 episode 有独立的 unit 目录，文件名无需再带 episode 序号
                file_name = f"{camera_name}_{cam_type}.mp4"
                file_path = os.path.join(video_dir, file_name)
                try:
                    future = env.save_streaming(
                        camera_name=camera_name,
                        camera_type=cam_type,
                        file_path=file_path,
                        start_simulate_index=start_sim_idx,
                        end_simulate_index=end_sim_idx,
                        fps=self.video_fps,
                    )
                    result = future.result()
                    cam_results[cam_type] = result
                    _logger.info(
                        f"Video saved: camera={camera_name} type={cam_type} "
                        f"frames={result.frame_count} path={result.file_path}"
                    )
                except Exception as e:
                    # 失败时记录 None，让外层能区分"无此流类型"与"保存失败"
                    cam_results[cam_type] = None
                    _logger.error(
                        f"Video save failed: camera={camera_name} "
                        f"type={cam_type} error={e}"
                    )
            if cam_results:
                results[camera_name] = cam_results
        return results

    # --- RobotProfile 委托 ---

    def obs_callback(self, env: OrcaGymLocalEnv) -> dict:
        """采集观测数据（委托给 ``RobotProfile.obs_callback``）。

        HDF5 与 LeRobot 格式共用此入口：调用方通过
        ``data_storage.obs_callback(env)`` 获取观测，内部委托给 profile。
        """
        return self._robot_profile.obs_callback(env)

    def get_collected_frame_count(self) -> int:
        """当前 episode 已采集帧数（在 save_data / clear_data 之前读取）。

        用于保存前的最短帧数校验，过滤误触发产生的截断单元。
        """
        return len(self.data.get("time_step", []))

    # --- 格式相关接口（子类必须实现） ---

    @abc.abstractmethod
    def collection_data(self, data: dict, env: OrcaGymLocalEnv, **kwargs):
        """收集数据（格式相关，子类实现）。"""
        ...

    @abc.abstractmethod
    def save_data(self, env: OrcaGymLocalEnv | None = None, **kwargs):
        """保存数据（格式相关，子类实现）。"""
        ...

    @abc.abstractmethod
    def clear_data(self):
        """清空暂存数据（格式相关，子类实现）。"""
        ...


def _align_steps_to_video_frames(
    step_sim_indices: list[int],
    frame_sim_indices: list[int],
    primer_count: int = 0,
) -> np.ndarray:
    """计算每个控制步对应的 MP4 帧号。

    取 ``simulate_index`` 不晚于该控制步的最后一帧（因果对齐，有同索引
    帧时即为该帧）。早于视频首帧的控制步对齐到首帧。

    Args:
        step_sim_indices: 每个控制步的仿真步索引（按采集顺序）。
        frame_sim_indices: MP4 各帧的仿真步索引（按写入顺序，升序）。
        primer_count: MP4 开头不计入 ``frame_sim_indices`` 的 primer 帧数。

    Returns:
        长度与 ``step_sim_indices`` 相同的 MP4 帧号数组。
    """
    frames = np.asarray(frame_sim_indices, dtype=np.int64)
    steps = np.asarray(step_sim_indices, dtype=np.int64)
    # side="right" - 1：最后一个 simulate_index <= 当前步的帧；早于首帧时裁剪到首帧
    pos = np.clip(np.searchsorted(frames, steps, side="right") - 1, 0, len(frames) - 1)
    return pos + primer_count


# 公开别名：供 Robomimic 等其他存储实现复用同一套「控制步 ↔ 视频帧」对齐规则
align_steps_to_video_frames = _align_steps_to_video_frames


class Hdf5DataStorage(AbstractDataStorage):
    """HDF5 格式数据存储中间类。

    提供 HDF5 特有的通用逻辑：
        - ``set_hdf5_path`` / ``get_hdf5_absolute_path``：HDF5 文件路径管理
        - ``create_dataset``：HDF5 数据集创建（支持嵌套 group 路径）
        - ``collection_data``：按 key 追加到 ``self.data[key]`` 列表，追加
          ``env.data.time`` 到 ``time_step``
        - ``save_data``：模板方法（写 HDF5 + task/scene_info + 视频 +
          每步对应的视频帧号 ``video_frame_index/<camera>/<type>``）
        - ``_save_data``：遍历 ``self.data`` 调 ``create_dataset``
        - ``clear_data``：清空 data，删 unit_path，重置

    叶子类（如 ``OpenLoongDataStorage`` / ``Tiangong2DataStorage``）只需
    在 ``__init__`` 中传入对应的 ``RobotProfile``，无需重写 HDF5 逻辑。
    """

    def __init__(
        self,
        dataset_path: str,
        robot_profile: RobotProfile,
        hdf5_path: str | None = None,
        video_path: str | None = None,
        metadata_path: str | None = None,
    ):
        super().__init__(
            dataset_path=dataset_path,
            robot_profile=robot_profile,
            video_path=video_path,
            metadata_path=metadata_path,
        )
        self.hdf5_path = hdf5_path
        self.data["time_step"] = []
        # 每个控制步的仿真步索引，仅用于保存时对齐视频帧号，不落盘
        self._step_sim_indices: list[int] = []
        # 末行的命令位是否还在等待下一步命令回填（见 collection_data 行契约）
        self._command_row_pending = False
        # HDF5 per-episode UUID 目录管理（LeRobot 不需要这套路径逻辑）
        self.current_unit_path: str | None = None
        self.get_next_unit_path()

    def get_next_unit_path(self) -> str:
        """获取下一个单元数据路径，生成一个 uuid 作为单元数据路径。"""
        unit_id = str(uuid.uuid4())
        self.current_unit_path = os.path.join(self.dataset_path, unit_id)
        return self.current_unit_path

    def get_current_unit_path(self) -> str:
        """获取当前单元数据路径。"""
        return self.current_unit_path if self.current_unit_path else self.get_next_unit_path()

    def set_video_path(self, video_path: str):
        """设置视频文件的保存目录（相对 unit_path）。"""
        self.video_path = video_path

    def get_video_absolute_path(self) -> str:
        """获取视频文件的保存目录绝对路径。"""
        return os.path.join(self.get_current_unit_path(), self.video_path)

    def set_hdf5_path(self, hdf5_path: str):
        """设置 hdf5 文件的保存目录（相对 unit_path）。"""
        self.hdf5_path = hdf5_path

    def get_hdf5_absolute_path(self) -> str:
        """获取 hdf5 文件的保存目录绝对路径。"""
        return os.path.join(self.get_current_unit_path(), self.hdf5_path)

    def create_dataset(self, f: h5py.File, dataset_path: str, data: np.ndarray, **kwargs):
        """创建数据集（支持嵌套 group 路径，如 ``a/b/c``）。"""
        parts = dataset_path.strip('/').split('/')
        dataset_name = parts[-1]
        group_path = parts[:-1]

        group = f
        for group_name in group_path:
            if group_name not in group:
                group = group.create_group(group_name)
            else:
                group = group[group_name]

        return group.create_dataset(dataset_name, data=data, **kwargs)

    def collection_data(self, data: dict, env: OrcaGymLocalEnv,
                        command_targets: dict | None = None, **kwargs):
        """按 key 追加到 ``self.data[key]`` 列表，追加 ``env.data.time``。

        行契约：第 i 行 = (obs_i, command_{i+1})，与 LeRobot / RLDS / Robomimic
        的 ``action[i] = command[i+1]`` 移位一致。第 i 步的 ``command_targets``
        是数采管理器在 run_controllers 后采集的命令快照（键为数据集路径，如
        ``/action/end/target_position``），它是产生 obs_i 的命令；这里把它回填到
        上一行，本行的命令位留空，由下一步调用回填。末行没有下一步命令，
        ``save_data`` 时整行丢弃。

        ``simulate_index`` 为当前控制步的仿真步索引，与 ``time_step`` 同帧
        记到 ``self._step_sim_indices``（不落盘），``save_data`` 时用它把每个
        控制步对齐到 MP4 帧号。
        """
        simulate_index = kwargs.get("simulate_index")
        if command_targets:
            for key, value in command_targets.items():
                rows = self.data.setdefault(key, [])
                if rows:
                    rows[-1] = value  # 回填：上一行 obs 配上下一步命令
                rows.append(None)     # 本行命令位，待下一步回填
            self._command_row_pending = True
        for key, value in data.items():
            if key not in self.data:
                self.data[key] = []
            self.data[key].append(value)
        self.data["time_step"].append(env.data.time)
        if simulate_index is not None:
            self._step_sim_indices.append(simulate_index)

    def _drop_pending_command_row(self) -> None:
        """丢弃最后一行：它没有下一步命令可配（与 LeRobot / RLDS 丢弃末帧行一致）。"""
        if not self._command_row_pending:
            return
        for rows in self.data.values():
            rows.pop()
        if self._step_sim_indices:
            self._step_sim_indices.pop()
        self._command_row_pending = False

    def save_data(self, env: OrcaGymLocalEnv | None = None, **kwargs):
        """保存数据（含视频流）。

        先调用 ``_save_data`` 写 HDF5，再保存 episode 区间的视频流为 MP4
        （帧率由 ``video_fps`` 决定），最后写入 task/scene 元信息和每个控制步
        对应的视频帧号。

        视频帧号写在 ``video_frame_index/<camera_name>/<cam_type>``，长度与
        ``time_step`` 相同：第 i 行是第 i 个控制步对应的 MP4 帧号。控制频率
        高于视频帧率时，对齐到不晚于该步的最后一个视频帧，即多个控制步共用
        一帧。

        若 ``env`` 为 ``None``、未配置相机（通过 ``setup_cameras``）或未开启
        视频录制，则不写 ``video_frame_index``。

        任务失败时不应调用本方法，而应调用 ``clear_data`` 重置数据。

        Args:
            env: OrcaGym 环境，用于视频流保存。为 ``None`` 时跳过视频保存。
            **kwargs: 可含 ``task_info`` / ``scene_info`` /
                ``task_description`` 等。
        """
        self._drop_pending_command_row()
        self._save_data(**kwargs)

        # 任务成功保存数据后，保存 episode 区间的视频流为 MP4
        video_results = self._save_episode_videos(env) if env is not None else {}

        with h5py.File(self.get_hdf5_absolute_path(), 'r+') as f:
            task_info = kwargs.get("task_info", {})
            scene_info = kwargs.get("scene_info", {})
            task_info_str = json.dumps(task_info)
            scene_info_str = json.dumps(scene_info)
            f.create_dataset("task_info", data=task_info_str)
            f.create_dataset("scene_info", data=scene_info_str)
            self._write_video_frame_index(f, video_results)

        self.data = {"time_step": []}
        self._step_sim_indices = []
        self.get_next_unit_path()

    def _write_video_frame_index(self, f: h5py.File, video_results: dict) -> None:
        """把每个控制步对应的 MP4 帧号写入 HDF5（在 ``save_data`` 中调用）。

        Args:
            f: 已写好的 HDF5 文件（``r+`` 模式）。
            video_results: ``_save_episode_videos`` 的返回值，形如
                ``{camera_name: {cam_type: RemuxResult}}``。没有视频帧的流
                跳过。
        """
        step_sim_indices = self._step_sim_indices
        if not step_sim_indices or len(step_sim_indices) != len(self.data["time_step"]):
            return

        for camera_name, cam_results in video_results.items():
            for cam_type, result in cam_results.items():
                if result is None or not result.frame_indices:
                    continue
                # 首帧非关键帧时 MP4 最前面会多一个 primer 帧，不计入 frame_indices
                primer_count = result.frame_count - len(result.frame_indices)
                frame_index = _align_steps_to_video_frames(
                    step_sim_indices, result.frame_indices, primer_count
                )
                self.create_dataset(
                    f, f"video_frame_index/{camera_name}/{cam_type}", data=frame_index
                )
                _logger.info(
                    f"Video frame index written: camera={camera_name} type={cam_type} "
                    f"steps={len(frame_index)} frames={len(result.frame_indices)}"
                )

    def _save_data(self, **kwargs):
        """写 HDF5：遍历 ``self.data`` 调 ``create_dataset``。"""
        os.makedirs(self.get_current_unit_path(), exist_ok=True)

        hdf5_path = self.get_hdf5_absolute_path()
        os.makedirs(os.path.dirname(hdf5_path), exist_ok=True)

        with h5py.File(hdf5_path, 'w') as f:
            dataset_attrs = self._robot_profile.dataset_attrs
            for key, value in self.data.items():
                ds = self.create_dataset(
                    f, key, data=np.array(value),
                    compression="gzip", compression_opts=4,
                )
                # 列名等属性由 profile 声明（如每列对应的关节 / actuator 名）
                if key in dataset_attrs:
                    ds.attrs.update(dataset_attrs[key])

    def clear_data(self):
        """清空 data，删 unit_path，重置。"""
        self.data = {"time_step": []}
        self._step_sim_indices = []
        self._command_row_pending = False
        # 重置 episode 录制索引，避免下次 save_data 误用上一集的区间
        self._episode_start_sim_idx = None
        self._episode_end_sim_idx = None
        if os.path.exists(self.get_current_unit_path()):
            shutil.rmtree(self.get_current_unit_path())
        self.get_next_unit_path()
