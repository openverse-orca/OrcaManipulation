"""LeRobot v3.0 格式数据存储层。

设计要点（多相机同步 + 回调直接 add_frame 真实图像）：
    默认主时钟 = 仿真时间（由 ``collection_data`` 的调用方传入 simulate_index）。
    ``collection_data`` 在每个控制步被调用，用"上一步"的 ``simulate_index`` 提交
    ``SingleFrameTask``（每个相机一个，目标 sim_idx 相同）：
        - manager 在 env.step(k) 之后、render(k) 之前调用，第 k 帧画面是 state_k；
          一步 = (state_i, 帧_i, action=command_{i+1})，所以取帧要用上一步的 sim_idx。
        - 各 recorder 的 save_worker 内部 FIFO 保证 ``DecodeTask`` 先于
          ``SingleFrameTask`` 执行，因此每个 ``SingleFrameTask`` 的 future
          result 就是该相机在该 sim_idx 的解码帧（由持久 CodecContext 解码）。
        - 主相机的 ``on_frame`` 回调内等待所有副相机 future 完成，收集各相机
          decoded_frame，合并成 ``images`` 字典后调用 ``add_frame``。
        - 副相机的 ``on_frame`` 为 no-op（结果通过 future 由主相机收集）。
        - 最后一帧（无下一步命令作 action）不会提交，``save_data`` 时无末帧可丢弃。
    episode 成功后 ``save_data`` 调用 ``flush_episode``（同步 ``save_episode``，
    LeRobot 内部完成 parquet + meta + ffmpeg 编码）。

多相机并发安全（修复跨 recorder 读共享状态问题）：
    旧方案在主相机回调内通过 ``manager.get_last_decoded_frame`` 读副相机的
    ``_last_decoded_frame``，存在跨线程无锁访问 + sim_idx 不可控（读到"过新"
    或"过旧"帧）问题。新方案对每个相机提交独立 ``SingleFrameTask``，通过
    future 同步保证 sim_idx 严格对齐，且不跨 recorder 读共享状态。

线程职责：
    T0（主线程）：控制→物理→渲染→提交 SingleFrameTask（每个相机一个，非阻塞）
    T-recv（各 recorder 接收线程）：收帧，提交 DecodeTask，触发 SingleFrameTask
    T-save（各 recorder save_worker 线程）：执行 DecodeTask（解码）+
        SingleFrameTask 回调（主相机回调内等待副相机 future + add_frame）
    T0（主线程，episode 结束）：flush_episode（同步 save_episode）

State/action 布局（各机器人不同，由 RobotProfile.build_state() / build_action() 决定）：
    openloong state (30 维)：l_arm_q(7) + r_arm_q(7) + l_pos(3) + l_quat_xyzw(4) + r_pos(3)
        + r_quat_xyzw(4) + l_grip(1) + r_grip(1)
    openloong action (16 维)：l_target_pos(3) + l_target_quat_xyzw(4) + r_target_pos(3)
        + r_target_quat_xyzw(4) + l_grip(1) + r_grip(1)
    tiangong2 (38 维)：state = l_pos(3) + l_quat_xyzw(4) + r_pos(3) + r_quat_xyzw(4) + effector_motor_norm(24)
        action = 末端目标(14) + effector_motor_norm(24)

action 是控制器命令（臂控制器命令快照 + 夹爪 ctrl），action[i] = command[i+1]
（next-step 移位：第 i 步的控制值是产生 state_i 的命令，操作者在看到 state_i 之后
下发的命令是第 i+1 步的控制值）。

运行环境：
    本模块依赖 lerobot>=0.3.0 + orca_gym 26.6.x + av。导入本模块即要求
    环境已安装 lerobot（缺失时在 import 阶段直接报错）。
    其他开发人员如果不需要 LeRobot 数据格式功能，可忽略本模块。
"""
from __future__ import annotations

import logging
import shutil
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import VideoEncodingManager
from orca_gym.recorder import SingleFrameTask

from dataStorage.abstract_data_storage import AbstractDataStorage
from dataStorage.robot_profile import RobotProfile

if TYPE_CHECKING:
    from orca_gym.environment.orca_gym_local_env import OrcaGymLocalEnv
    from orca_gym.recorder import FrameEntry

# 模块级 logger，避免使用 root logger（与项目 orca_logger 风格一致）
_logger = logging.getLogger(__name__)


# cameras_conf 传感器开关 → (stream_kind, image key 后缀)；空后缀表示 image key 为相机名本身
_STREAM_BY_CAPTURE_PROP: dict[str, tuple[str, str]] = {
    "capture_rgb": ("color", ""),
    "capture_depth": ("depth", "_depth"),
    "capture_normal": ("normal", "_normal"),
    "capture_object_color": ("object_color", "_object_color"),
}


def _collect_image_keys(cameras_conf: dict) -> list[str]:
    """从 cameras_conf 推导 LeRobot image feature key 列表。

    ``capture_rgb=True`` 的相机 → ``{camera_name}``，
    ``capture_depth=True`` → ``{camera_name}_depth``，
    ``capture_normal=True`` → ``{camera_name}_normal``，
    ``capture_object_color=True`` → ``{camera_name}_object_color``。
    """
    keys: list[str] = []
    for cam_name, props in cameras_conf.items():
        for prop_key, (_stream_kind, suffix) in _STREAM_BY_CAPTURE_PROP.items():
            if props.get(prop_key, False):
                keys.append(f"{cam_name}{suffix}")
    return keys


def _validate_dataset_root(root: str) -> None:
    """校验 LeRobot 数据集根目录 ``root`` 的安全性。

    在非 resume 模式下，``LeRobotDatasetWriter.create`` 会执行
    ``shutil.rmtree(root)`` 清空旧目录。若 ``root`` 指向当前工作目录或其
    祖先目录，会误删用户的工作目录（含脚本自身、源码、.git 等）。

    本函数拒绝以下危险 ``root``：
        - 空字符串或 None
        - ``"."`` / ``".."`` 或解析后为当前目录
        - 当前工作目录（cwd）本身或其任意祖先目录
        - 用户 home 目录

    Args:
        root: LeRobot 数据集根目录路径（相对或绝对）。

    Raises:
        ValueError: ``root`` 不安全时抛出，含明确的修复建议。
    """
    if not root or not root.strip():
        raise ValueError(
            "LeRobot 数据集 root 为空。请用 --lerobot_out 指定一个专用的数据集输出"
            "子目录（如 ./lerobot_out/my_dataset），不要用当前目录 '.'。"
        )

    root_path = Path(root).resolve()
    cwd = Path.cwd().resolve()
    home = Path.home().resolve()

    def _is_ancestor(maybe_ancestor: Path, descendant: Path) -> bool:
        """``maybe_ancestor`` 是否是 ``descendant`` 的祖先（含自身）。"""
        try:
            descendant.relative_to(maybe_ancestor)
            return True
        except ValueError:
            return False

    # 拒绝 root 是 cwd 本身或其祖先（会删光 cwd 及其全部内容）
    if _is_ancestor(root_path, cwd):
        raise ValueError(
            f"LeRobot 数据集 root {root_path} 是当前工作目录 {cwd} 本身或其祖先目录！"
            f"非 --resume 模式下会执行 shutil.rmtree 清空该目录，"
            f"导致脚本自身和源码被删除。请用 --lerobot_out 指定一个专用的"
            f"子目录（如 ./lerobot_out/my_dataset），不要用 '.' 或 '..'。"
        )

    # 拒绝 root == home（删光整个 home 目录）
    if root_path == home:
        raise ValueError(
            f"LeRobot 数据集 root 指向用户 home 目录 {home}！"
            f"shutil.rmtree 会删除 home 下全部文件，极其危险。"
            f"请用 --lerobot_out 指定一个专用的子目录。"
        )


# ---------------------------------------------------------------------------
# LeRobotDatasetWriter：封装 LeRobotDataset 的创建/写入/生命周期
# ---------------------------------------------------------------------------

class LeRobotDatasetWriter:
    """封装 LeRobotDataset 的创建、流式帧写入与 episode 存盘生命周期。

    使用流式编码（``streaming_encoding=True``）：``add_frame`` 时立即送入
    编码线程（不写 PNG 临时文件），``save_episode`` 时只需 flush 编码器
    （近瞬时），适合实时采集。

    ``add_frame_with_timestamp``：供 ``SingleFrameTask`` 回调使用，
    显式传入 timestamp（来自 ``FrameEntry.timestamp_ns / 1e9``）。

    使用方式：
        writer = LeRobotDatasetWriter.create(...)
        with writer:
            ...  # 若干集采集，调用 add_frame_with_timestamp() / flush_episode() / discard_episode()
        # with 块退出后 close() 自动停写图线程 + VEM 清理残留资源
    """

    def __init__(self, dataset) -> None:
        self._dataset = dataset
        self._vem_ctx = None
        # 下一个待采集 episode 的 index（主线程独占写）
        self._next_ep_idx: int = dataset.num_episodes

    # -- 工厂方法 --

    @classmethod
    def create(
        cls,
        repo_id: str,
        root: str,
        fps: int,
        cameras_conf: dict,
        state_dim: int,
        state_names: list[str],
        action_dim: int,
        action_names: list[str],
        resume: bool = False,
        robot_type: str = "humanoid",
    ) -> "LeRobotDatasetWriter":
        """创建（或恢复）一个 LeRobotDataset，返回已包装的 writer。

        从 ``cameras_conf`` 自动推导 LeRobot image features：
        ``capture_rgb=True`` 的相机 → ``observation.images.{camera_name}``，
        ``capture_depth=True`` 的相机 → ``observation.images.{camera_name}_depth``。

        图像 shape 从 ``cameras_conf`` 的 ``height``/``width`` 推导（取第一个相机的
        配置），假设所有相机分辨率一致。
        """
        _validate_dataset_root(root)
        image_keys = _collect_image_keys(cameras_conf)

        # 只有目录里已有数据集元数据才算恢复；目录存在但为空（或不是数据集）时按新建处理，
        # 否则 LeRobotDataset.resume 读不到元数据会去 Hub 查找仓库并报 RepositoryNotFound
        if resume and (Path(root) / "meta" / "info.json").is_file():
            # lerobot>=0.6：resume 工厂方法自动创建 writer + 启动 image writer，
            # 无需手动 start_image_writer / create_episode_buffer（旧版 0.3 的写法）。
            dataset = LeRobotDataset.resume(
                repo_id=repo_id,
                root=root,
                tolerance_s=0.0001,
                streaming_encoding=True,
                image_writer_threads=4 * len(image_keys),
            )
            _logger.info(
                f"[resume] 已加载 {dataset.num_episodes} 集 / "
                f"{dataset.num_frames} 帧 (root={root})"
            )
        else:
            # 新建数据集要求目录不存在
            if Path(root).exists():
                shutil.rmtree(root)

            first_cam_props = next(iter(cameras_conf.values()))
            cam_shape = (
                3,
                int(first_cam_props.get("height", 720)),
                int(first_cam_props.get("width", 1080)),
            )

            features: dict = {
                "observation.state": {
                    "dtype": "float32",
                    "shape": (state_dim,),
                    "names": state_names,
                },
                "action": {
                    "dtype": "float32",
                    "shape": (action_dim,),
                    "names": action_names,
                },
            }
            for key in image_keys:
                features[f"observation.images.{key}"] = {
                    "dtype": "video",
                    "shape": cam_shape,
                    "names": ["channels", "height", "width"],
                }

            dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=int(fps),
                robot_type=robot_type,
                features=features,
                root=root,
                use_videos=True,
                tolerance_s=0.0001,
                image_writer_processes=0,
                image_writer_threads=4 * len(image_keys),
                streaming_encoding=True,
                # 每集 parquet 独立成文件：极小阈值让 lerobot 在新集开始时
                # 自动 close 上一 writer（写 footer）+ 推进 file_idx，配合
                # flush_episode 末尾的 close_writer，保证每集结束即文件完整可读，
                # 进程崩溃不丢已采集集的数据。
                data_files_size_in_mb=0.001,
            )

        return cls(dataset)

    # -- context manager（管理 VideoEncodingManager 生命周期）--

    def __enter__(self) -> "LeRobotDatasetWriter":
        self._vem_ctx = VideoEncodingManager(self._dataset)
        self._vem_ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close(exc_type, exc_val, exc_tb)
        return False

    def close(self, exc_type=None, exc_val=None, exc_tb=None) -> None:
        """有序关闭：停写图线程 → VEM 清理 → finalize 写 parquet footer。

        幂等：多次调用安全（image_writer / VEM / finalize 均有内部保护）。
        退出清理顺序：
            1. stop_image_writer()：发 None 令牌停写图线程
            2. VEM.__exit__()：清理残留 PNG 目录（异常中断时）+ 批编码剩余 episode
            3. dataset.finalize()：关闭 parquet writer，写入 footer
               （不调 finalize 会导致 parquet 文件缺少 footer，无法读取）

        Note:
            ``finalize`` 失败时仅记录日志不抛出（``close`` 常在 ``finally`` 中
            调用，抛出会掩盖原始异常）。但 finalize 失败会导致 parquet 文件
            缺少 footer、数据集可能损坏，调用方应检查日志确认关闭成功。
        """
        try:
            self.stop_image_writer()
        finally:
            if self._vem_ctx is not None:
                self._vem_ctx.__exit__(exc_type, exc_val, exc_tb)
            try:
                self._dataset.finalize()
            except Exception:
                _logger.exception("[LeRobot] finalize 异常")

    # -- 流式写帧（SingleFrameTask 回调内调用）--

    def add_frame(
        self,
        state: np.ndarray,
        action: np.ndarray,
        images: dict,
        task: str,
    ) -> None:
        """流式写入一帧（timestamp 由 LeRobot 自动维护）。

        供 ``SingleFrameTask.on_frame`` 回调使用：真实图像进 ``add_frame``，
        LeRobot 自动计算 ``timestamp = frame_index / fps``（从 0 开始的相对
        时间，float32 精度足够），视频编码与 parquet 行 1:1 对应。

        之所以不用引擎系统时间戳：LeRobot ``timestamp`` 的 dtype 是
        ``float32``（7 位有效数字），而系统时间戳约 ``1.78e9`` 秒，float32
        精度约 128 秒——相邻帧间隔 0.033 秒会被完全丢失，导致同一集内所有
        帧的 timestamp 相同。用相对时间 ``frame_index / fps`` 才适合 float32。

        Args:
            state: ``observation.state``（float32 向量）。
            action: ``action``（float32 向量，next-step 移位）。
            images: ``{cam_key: np.ndarray}``，每个值是真实图像（与 cam_shape 一致）。
                cam_key 是 LeRobot feature key 后缀（如 ``"cam_head"``），
                内部自动拼成 ``observation.images.<cam_key>``。
            task: 任务描述字符串。
        """
        frame: dict = {
            "observation.state": state.astype(np.float32),
            "action": action.astype(np.float32),
            "task": task,
        }
        for cam_key, img in images.items():
            frame[f"observation.images.{cam_key}"] = img
        self._dataset.add_frame(frame)

    # -- episode 生命周期管理 --

    def flush_episode(self) -> int:
        """同步保存本集（``save_episode``），返回本集 episode_index。

        使用流式编码时，``add_frame`` 已实时编码到临时 MP4，``save_episode``
        只需 flush 编码器并收集结果（近瞬时），不阻塞主线程。

        Returns:
            本集 episode_index（供日志使用）。
        """
        ep_idx = self._next_ep_idx
        self._dataset.save_episode()
        # 每集后立即 close parquet writer 写 footer，确保该集 parquet 文件
        # 完整可读（不依赖 finalize）。配合 create 时的 data_files_size_in_mb
        # 极小阈值，下一集 save_episode 时 lerobot 会推进 file_idx 写新文件，
        # 不覆盖本集文件。进程崩溃仅丢最后一集，已采集集全部可用。
        try:
            writer = getattr(self._dataset, "writer", None)
            if writer is not None:
                writer.close_writer()
        except Exception:
            _logger.exception("[LeRobot] flush_episode close_writer 异常")
        self._next_ep_idx += 1
        return ep_idx

    def discard_episode(self) -> None:
        """丢弃本集缓存（任务失败时调用）。

        ``clear_episode_buffer`` 会调用 ``_streaming_encoder.cancel_episode()``
        删除临时 MP4 + 清空内存队列 + 重置 episode_buffer。
        ``_next_ep_idx`` 不递增（下次重试同一 episode_index）。
        """
        # lerobot>=0.6：clear_episode_buffer 委托给 writer，内部用
        # meta.total_episodes 作 episode_index 重置 buffer。由于 discard
        # 不递增 _next_ep_idx 且 save_episode 未执行时 meta 未更新，
        # meta.total_episodes == _next_ep_idx 恒成立，无需手动重建 buffer。
        self._dataset.clear_episode_buffer()

    def stop_image_writer(self) -> None:
        """停止 AsyncImageWriter 线程池（发 None 令牌）。"""
        try:
            # lerobot>=0.6：image_writer / stop_image_writer 移到 writer 上。
            writer = getattr(self._dataset, "writer", None)
            if writer is not None and getattr(writer, "image_writer", None) is not None:
                writer.stop_image_writer()
        except Exception:
            _logger.exception("[LeRobot] stop_image_writer 异常")

    @property
    def features(self) -> dict:
        """LeRobot 数据集 features 定义（含 dtype / shape / names）。

        用于查询各 feature 的 shape（如黑屏占位图 shape）。
        """
        return self._dataset.features

    @property
    def num_episodes(self) -> int:
        return self._dataset.num_episodes

    @property
    def num_frames(self) -> int:
        return self._dataset.num_frames

    @property
    def episode_frame_count(self) -> int:
        """当前 episode buffer 中已写入的帧数。

        从 LeRobot ``episode_buffer["timestamp"]`` 的长度获取，反映实际
        ``add_frame`` 成功的次数（被 ``SingleFrameTask`` 丢弃的帧不计入）。
        """
        # lerobot>=0.6：episode_buffer 移到 writer 上。
        writer = getattr(self._dataset, "writer", None)
        if writer is None:
            return 0
        buf = writer.episode_buffer
        if buf is None:
            return 0
        ts = buf.get("timestamp")
        return len(ts) if ts is not None else 0


# ---------------------------------------------------------------------------
# LerobotDataStorage（取代 LeRobotSimSyncMixin）
# ---------------------------------------------------------------------------

class LerobotDataStorage(AbstractDataStorage):
    """LeRobot v3.0 格式数据存储中间类。

    继承 ``AbstractDataStorage``，委托 ``RobotProfile`` 的
    ``build_state`` / ``state_dim`` / ``state_names``。

    流程（每集）：
        1. 外部调用 ``configure_lerobot`` 注入 fps / env / cameras_conf / writer 等
        2. ``start_episode_recording`` 记录起始 sim_idx
        3. 每步 ``collection_data(obs, env, simulate_index=...)``：
           - 对每个相机提交 ``SingleFrameTask``（目标 sim_idx 相同，各 recorder
             内部 FIFO 保证 DecodeTask 先于 SingleFrameTask 执行，future result
             为该相机在该 sim_idx 的解码帧）
           - 主相机 ``on_frame`` 回调等待所有副相机 future，合并图像后 add_frame
        4. ``stop_episode_recording`` 记录结束 sim_idx
        5. 任务成功 → ``save_data``：
           - ``flush_episode`` 同步 ``save_episode``（LeRobot 内部完成
             parquet + meta + ffmpeg 编码真实视频）
        6. 任务失败 → ``clear_data``：``discard_episode`` + 重置状态

    真实图像策略：
        - 各 recorder 的 save_worker 维护持久 CodecContext，``DecodeTask`` 实时
          解码每帧 NAL 并更新 ``_last_decoded_frame``（P 帧无需回溯到 IDR）
        - ``SingleFrameTask.execute`` 从 ``last_decoded_frame`` 取解码帧，
          作为 future result 返回（主相机回调内等待副相机 future 收集图像）
        - 直接 ``add_frame`` 传真实图像给 LeRobot，由 LeRobot API 负责编码
          视频和写 parquet，无需事后替换
    """

    def __init__(
        self,
        dataset_path: str,
        robot_profile: RobotProfile,
    ):
        super().__init__(dataset_path=dataset_path, robot_profile=robot_profile)
        self._lr_writer: LeRobotDatasetWriter | None = None
        self._lr_env: OrcaGymLocalEnv | None = None
        self._lr_task: str = "robot manipulation"
        self._lr_cameras_conf: dict = {}
        self._lr_primary_camera: str | None = None
        self._lr_ep_start_sim_idx: int | None = None
        self._lr_ep_end_sim_idx: int | None = None
        self._lr_pending_futures: list[Future] = []
        self._reset_episode()

    # -- RobotProfile 委托（LeRobot 特有）--

    def build_state(self, obs: dict) -> np.ndarray:
        """从 obs 组装 LeRobot state 向量（委托给 profile）。"""
        return self._robot_profile.build_state(obs)

    @property
    def state_dim(self) -> int:
        """LeRobot state 维度（委托给 profile）。"""
        return self._robot_profile.state_dim

    @property
    def state_names(self) -> list[str]:
        """LeRobot state 列名（委托给 profile）。"""
        return self._robot_profile.state_names

    def build_action(self, obs: dict, command_targets: dict | None) -> np.ndarray:
        """从控制器命令快照组装 action 向量（委托给 profile）。"""
        if command_targets is None:
            raise ValueError(
                "command_targets 为 None：没有控制器提供命令快照，无法组装 action"
            )
        return self._robot_profile.build_action(obs, command_targets)

    @property
    def action_dim(self) -> int:
        """action 维度（委托给 profile）。"""
        return self._robot_profile.action_dim

    @property
    def action_names(self) -> list[str]:
        """action 列名（委托给 profile）。"""
        return self._robot_profile.action_names

    @property
    def buffered_frame_count(self) -> int:
        """当前集已写帧数（从 LeRobot episode_buffer 实时读取）。

        反映实际 ``add_frame`` 成功的次数（被 ``SingleFrameTask`` 丢弃的帧
        不计入）。在 ``save_data`` / ``clear_data``（会清空状态）之前读取。

        会先等待所有已提交的异步 ``SingleFrameTask`` 完成，确保计数准确
        （``on_episode_end`` 在 ``save_data`` 之前调用时，可能还有任务未落地）。
        """
        self._wait_pending_frames()
        if self._lr_writer is not None:
            return self._lr_writer.episode_frame_count
        return 0

    def get_collected_frame_count(self) -> int:
        """当前集已采集帧数（LeRobot 从 episode_buffer 实时计数）。"""
        return self.buffered_frame_count

    # -- 配置注入 --

    def configure_lerobot(
        self,
        env: OrcaGymLocalEnv,
        cameras_conf: dict,
        writer: LeRobotDatasetWriter,
        task: str = "robot manipulation",
    ) -> None:
        """在 __init__ 完成后、run() 开始前调用，注入 LeRobot 相关依赖。

        相机配置直接复用 ``setup_cameras`` 已注入的 ``cameras_conf``，
        image key 由相机名 + 流类型推导（color: ``{camera_name}``，
        depth: ``{camera_name}_depth``），无需额外映射表。

        Args:
            env: OrcaGym 环境（用于 ``get_recorder_manager``）。
            cameras_conf: 相机配置（由 ``setup_cameras`` 注入到 env）。
            writer: ``LeRobotDatasetWriter`` 实例。
            task: 任务描述字符串。
        Raises:
            ValueError: 没有任何相机开启 RGB 流。
        """
        self._lr_env = env
        self._lr_cameras_conf = dict(cameras_conf)
        self._lr_writer = writer
        self._lr_task = task
        # 开启哪些相机/流由配置里的 capture_* 决定；排在前面但所有流都关闭的
        # 相机不会启动录制器，不能当主相机
        self._lr_primary_camera = None
        for cam_name, props in self._lr_cameras_conf.items():
            if props.get("capture_rgb", False):
                self._lr_primary_camera = cam_name
                break
        if self._lr_primary_camera is None:
            raise ValueError(
                "cameras_conf 中没有任何 capture_rgb=True 的相机；"
                "LeRobot 采集需要一个开启 RGB 流的相机作为主相机"
            )

    # -- 覆盖 AbstractDataStorage 的接口 --

    def collection_data(self, data: dict, env: OrcaGymLocalEnv, **kwargs) -> None:
        """直接提交 SingleFrameTask 回调写帧（回调内解码真实图像 + add_frame）。

        每个控制步用"上一步"的 ``simulate_index`` 提交 ``SingleFrameTask``，
        由 WebSocket 接收线程在帧到达时触发，worker 线程执行回调。
        若帧不存在（渲染跳号），``SingleFrameTask.execute`` 自动丢弃。

        不需要主线程做降频门控查询——``simulate_index`` 与渲染帧 1:1 对应
        （每个控制步都会 ``env.render(simulate_index)``），上一步的帧此时已经渲染，
        ``SingleFrameTask`` 的触发条件 ``current_simulate_index >= task.simulate_index``
        正好匹配"帧到达后触发"的语义。

        Args:
            data: ``obs_callback`` 返回的观测字典。
            env: OrcaGym 环境。
            **kwargs: 必须含 ``simulate_index``（当前物理仿真步索引）和
                ``command_targets``（控制器命令快照）。
        """
        if self._lr_writer is None or self._lr_env is None or self._lr_primary_camera is None:
            return
        simulate_index = kwargs.get("simulate_index")
        if simulate_index is None:
            return

        state_cur = self.build_state(data)
        action_cur = self.build_action(data, kwargs.get("command_targets"))

        # 帧配对契约：manager 在 env.step(k) 之后、render(k) 之前调用本方法，
        # 第 k 帧画面对应 state_k。一步 = (state_i, 帧_i, action=command_{i+1})，
        # 取帧必须用"上一步"的 simulate_index；用当前值会让图像领先 state 一帧。
        # 第一帧没有 prev_state（无 action 可移位），只缓存不提交
        if self._lr_prev_state is not None:
            self._submit_frame_task(
                self._lr_prev_state, action_cur, self._lr_prev_sim_idx
            )
        self._lr_prev_state = state_cur
        self._lr_prev_sim_idx = simulate_index

    def _submit_frame_task(
        self,
        state_prev: np.ndarray,
        action: np.ndarray,
        simulate_index: int,
    ) -> None:
        """对每个相机提交 SingleFrameTask，主相机回调等待所有副相机 future
        后合并图像并 ``add_frame``。**非阻塞**。

        遍历 ``cameras_conf``：``capture_rgb=True`` 的相机提交 color task
        （image key = ``{camera_name}``），``capture_depth=True`` 的相机提交
        depth task（image key = ``{camera_name}_depth``），``capture_normal=True``
        提交 normal task（``{camera_name}_normal``），``capture_object_color=True``
        提交 object_color task（``{camera_name}_object_color``），目标
        ``simulate_index`` 相同。各 recorder 内部 save_worker FIFO 保证
        ``DecodeTask`` 先于同帧的 ``SingleFrameTask`` 执行，因此每个 future
        的 result 就是该相机在该 sim_idx 的解码帧。主相机 color task 作为
        协调者，其 ``on_frame`` 回调等待所有其他 future 完成，合并图像后
        ``add_frame``。若某相机解码失败，该帧被丢弃。

        Args:
            state_prev: 上一帧的 state（作为 ``observation.state``）。
            action: 当前步的控制器命令（作为 ``action``，与 ``state_prev`` 配对，
                即 action[i] = command[i+1]）。
            simulate_index: 目标帧的 simulate_index。
        """
        writer = self._lr_writer
        cameras_conf = self._lr_cameras_conf
        task_desc = self._lr_task
        env = self._lr_env
        primary_cam = self._lr_primary_camera
        manager = env.get_recorder_manager()

        # 主相机 color 作为协调者，单独提交。
        sub_tasks: list[tuple[str, str, str]] = []  # (env_cam, stream_kind, image_key)
        for env_cam, props in cameras_conf.items():
            for prop_key, (stream_kind, suffix) in _STREAM_BY_CAPTURE_PROP.items():
                if not props.get(prop_key, False):
                    continue
                # 主相机 color 作为协调者单独提交，不放入 sub_tasks
                if env_cam == primary_cam and stream_kind == "color":
                    continue
                sub_tasks.append((env_cam, stream_kind, f"{env_cam}{suffix}"))

        sub_futures: dict[tuple[str, str], Future] = {}
        for env_cam, stream_kind, _key in sub_tasks:
            task = SingleFrameTask(
                simulate_index=simulate_index,
                on_frame=lambda _entry, decoded: decoded,
            )
            sub_futures[(env_cam, stream_kind)] = manager.submit_task(env_cam, task, stream_kind)

        def on_frame(frame_entry: FrameEntry, decoded_frame) -> None:
            """主相机回调：等待所有副 future，合并图像后 add_frame。"""
            if decoded_frame is None:
                _logger.warning(
                    f"[LeRobot] 主相机解码帧为 None "
                    f"(cam={primary_cam}, sim_idx={simulate_index})，丢弃该帧"
                )
                return
            images: dict = {primary_cam: decoded_frame}
            for env_cam, stream_kind, image_key in sub_tasks:
                fut = sub_futures[(env_cam, stream_kind)]
                try:
                    decoded = fut.result()
                except Exception as e:
                    _logger.warning(
                        f"[LeRobot] {stream_kind} future 异常 "
                        f"(cam={env_cam}, sim_idx={simulate_index}): {e}，丢弃该帧"
                    )
                    return
                if decoded is None:
                    _logger.warning(
                        f"[LeRobot] {stream_kind} 解码帧为 None "
                        f"(cam={env_cam}, sim_idx={simulate_index})，丢弃该帧"
                    )
                    return
                images[image_key] = decoded
            writer.add_frame(
                state=state_prev,
                action=action,
                images=images,
                task=task_desc,
            )

        primary_task = SingleFrameTask(simulate_index=simulate_index, on_frame=on_frame)
        primary_future = manager.submit_task(primary_cam, primary_task, "color")
        self._lr_pending_futures.append(primary_future)

    def save_data(self, env: OrcaGymLocalEnv | None = None, **kwargs) -> None:
        """任务成功：flush_episode（同步 save_episode，LeRobot 内部完成编码）。

        使用流式编码（``streaming_encoding=True``）时，``add_frame`` 已实时
        编码到临时 MP4，``save_episode`` 只需 flush 编码器并收集结果（近瞬时）。

        Args:
            env: OrcaGym 环境（保留参数，与基类签名一致）。
            **kwargs: 保留（与基类签名一致，LeRobot 不使用 task_info / scene_info）。
        """
        if self._lr_writer is None:
            return
        # 等待异步回调 add_frame 全部落地
        self._wait_pending_frames()
        # episode_frame_count 不含被丢弃的帧
        actual_frames = self._lr_writer.episode_frame_count
        if actual_frames < 1:
            _logger.warning(
                f"[LeRobot] 帧数不足（{actual_frames}），丢弃本集"
            )
            self._lr_writer.discard_episode()
            self._reset_episode()
            return

        # flush_episode：LeRobot 内部完成 parquet + meta + 视频编码
        ep_idx = self._lr_writer.flush_episode()
        _logger.info(
            f"[LeRobot] ✓ Episode {ep_idx} flush 完成（{actual_frames} 帧，流式编码）"
        )

        self._reset_episode()

    def clear_data(self) -> None:
        """任务失败：等待未完成任务落地，丢弃帧缓存，重置 episode 状态。"""
        # 等待已提交的 SingleFrameTask 完成（避免 discard_episode 时回调仍在执行）
        self._wait_pending_frames()
        if self._lr_writer is not None:
            self._lr_writer.discard_episode()
        self._reset_episode()

    def start_episode_recording(
        self, env: OrcaGymLocalEnv, episode_index: int, start_simulate_index: int
    ) -> None:
        """记录 episode 起始 sim_idx（供 save_data 时 save_streaming 用）。"""
        super().start_episode_recording(env, episode_index, start_simulate_index)
        self._lr_ep_start_sim_idx = start_simulate_index

    def stop_episode_recording(
        self, env: OrcaGymLocalEnv, end_simulate_index: int
    ) -> None:
        """记录 episode 结束 sim_idx（供 save_data 时 save_streaming 用）。"""
        super().stop_episode_recording(env, end_simulate_index)
        self._lr_ep_end_sim_idx = end_simulate_index

    def _save_episode_videos(self, env: OrcaGymLocalEnv) -> dict:
        """LeRobot 不用基类的 _save_episode_videos（由 save_data 内部处理）。"""
        return {}

    def _reset_episode(self) -> None:
        """重置本集所有流式状态。"""
        self._lr_prev_state: np.ndarray | None = None
        self._lr_prev_sim_idx: int | None = None
        self._lr_ep_start_sim_idx: int | None = None
        self._lr_ep_end_sim_idx: int | None = None
        self._lr_pending_futures: list[Future] = []

    def _wait_pending_frames(self) -> None:
        """等待所有已提交的主相机 SingleFrameTask 完成。

        ``_lr_pending_futures`` 只跟踪主相机 future（副相机 future 由主相机
        ``on_frame`` 回调内部等待）。主相机 future 完成意味着副相机 future 也
        已完成，``add_frame`` 已全部执行（或已丢弃）。
        """
        for fut in self._lr_pending_futures:
            try:
                fut.result()
            except Exception as e:
                _logger.warning(f"[LeRobot] SingleFrameTask 异常: {e}")
        self._lr_pending_futures = []


# ---------------------------------------------------------------------------
# 具体子类已分离到独立模块：
#   - lerobot_openloong_storage.py  → OpenLoongLeRobotStorage
#   - lerobot_tiangong_storage.py  → Tiangong2LeRobotStorage
#
# 继承结构（组合形式，避免 MRO 陷阱）：
#   OpenLoongLeRobotStorage(LerobotDataStorage)
#       __init__ 内部自动创建 OpenLoongRobotProfile()
#   Tiangong2LeRobotStorage(LerobotDataStorage)
#       __init__ 内部自动创建 Tiangong2RobotProfile()
#
#   RobotProfile 提供 obs_callback / build_state / state_dim / state_names，
#   LerobotDataStorage 提供 collection_data / save_data / clear_data
#   （格式相关写入逻辑）。两者通过组合注入，职责正交。
# ---------------------------------------------------------------------------
