"""Robomimic 风格数据存储层（单 HDF5 文件多集）。

与现有自定义风格 ``Hdf5DataStorage``（每集一个 UUID 目录 + 单 HDF5）的区别：
    - 所有集写在同一个 HDF5 文件：``data/demo_<N>/``，robomimic 加载器可直接读取
    - ``actions``：臂控制器命令快照 ``/action/end/target_position`` +
      ``/action/end/target_orientation`` 沿末维展平拼接（双臂 14 维），
      构造参数 ``action_keys`` 可改
    - ``obs/``：``obs_callback`` 返回的 key 原样写入，``/`` 换 ``_``
      （如 ``obs/action_joint_position``）
    - 图像：每个 RGB 相机的视频帧解码后嵌入 ``obs/<camera>_image``
      ``(T, H, W, 3)`` uint8，不另存 MP4

行对齐：第 i 行 = (obs_i, actions=command_{i+1})，与自定义 HDF5 / LeRobot / RLDS
的 ``action[i] = command[i+1]`` 移位一致：第 i 步的 command_targets 是产生 obs_i
的命令，操作者看到 obs_i 之后下发的命令是第 i+1 步的命令。每集首行 obs 只缓存
不成行，末行没有下一步命令，也不成行。

数据流（与自定义 HDF5 一样，视频帧不逐帧进内存、采集期间没有文件 IO）：
    1. ``collection_data`` 只把数值行和仿真步号留在内存（每行几百字节）
    2. 任务成功 ``save_data``：
       - 对每个 RGB 相机调 ``recorder_manager.save_streaming``，把本集区间
         ``[首个步号, 末个步号]`` remux 成 MP4（recorder 的 worker 线程执行）
       - 数值行写入 job 目录 ``payload.npz``
       - job 入队后立即返回，采集不阻塞
    3. 后台保存线程逐个处理 job：等 MP4 就绪 → PyAV 解码 → 按仿真步号对齐取帧
       → 写进主 HDF5 → flush + fsync → 删 job 目录
    4. 任务失败 ``clear_data``：只清内存，没有磁盘 IO

帧对齐：第 i 行取「simulate_index 不晚于第 i 步的最后一帧」（因果对齐，与自定义
HDF5 的 ``video_frame_index`` 同一规则）。``env.render`` 按渲染帧率限频时，未渲染
的物理步没有帧，复用上一帧图像；早于视频首帧的步对齐到首帧。

落盘安全：
    - 主文件只由后台保存线程打开；写入中的组先命名为 ``demo_<N>__writing``，
      写完后原子改名，主文件不会出现半截 demo（下次 configure 清理残留）
    - 单个 job 失败（视频区间无帧、续采 schema 不一致等）只影响该集：
      job 目录（payload + MP4 + meta）保留供人工挽救，主文件完好，后续 job 继续
    - ``close()`` 等后台队列写完并打印汇总

续采校验：
    robomimic 用 ``data/demo_0`` 推断 action 维度和 obs 形状，所以续采时校验新集
    与 ``demo_0`` 的 obs key 集合 / 形状 / dtype / action 维度一致，不一致则该集
    保存失败。N 从文件内已有 demo 最大序号 +1 继续。同一主文件只允许一个进程写
    （``<hdf5>.lock`` 文件，PID 存活检测处理残留锁）。

``env_args``：默认 ``{"env_name": "DataCollection", "type": 4, "env_kwargs": {}}``,
``4`` 即 robomimic 的 ``EnvType.ORCA_GYM_TYPE``（已有 ``EnvOrcaGym``）。本模块不
import robomimic，用字面量加注释；构造参数 ``env_args`` 可整体覆盖。
"""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import threading
import time
from concurrent.futures import Future
from typing import TYPE_CHECKING

import av
import h5py
import numpy as np

from dataStorage.abstract_data_storage import AbstractDataStorage, align_steps_to_video_frames
from dataStorage.robot_profile import RobotProfile

if TYPE_CHECKING:
    from orca_gym.environment.orca_gym_local_env import OrcaGymLocalEnv

# 模块级 logger，避免使用 root logger（与项目 orca_logger 风格一致）
_logger = logging.getLogger(__name__)

# robomimic 文件布局约定
_DATA_GROUP = "data"
_DEMO_PREFIX = "demo_"
_WRITING_SUFFIX = "__writing"
_ACTIONS_NAME = "actions"
_OBS_GROUP = "obs"
_IMAGE_SUFFIX = "_image"

# job 目录布局
_PENDING_PREFIX = ".robomimic_pending_"
_PAYLOAD_NAME = "payload.npz"
_META_NAME = "meta.json"
_PAYLOAD_OBS_PREFIX = "obs__"
_STEP_INDICES_NAME = "step_sim_indices"
_ATTR_NAMES = ("task_description", "task_info", "scene_info")

_CLOSE_LOG_INTERVAL = 30.0

# vendored robomimic 的 EnvType.ORCA_GYM_TYPE（本模块不 import robomimic）
_ORCA_GYM_ENV_TYPE = 4

_DEFAULT_ENV_ARGS: dict = {
    "env_name": "DataCollection",
    "type": _ORCA_GYM_ENV_TYPE,
    "env_kwargs": {},
}


def _flatten_key(key: str) -> str:
    """obs key 映射为 HDF5 数据集名：去掉首尾 ``/``，``/`` 换 ``_``。"""
    return key.strip("/").replace("/", "_")


def _demo_index(name: str) -> int | None:
    """解析 ``demo_<N>`` 的序号，非 demo 组返回 None。"""
    if not name.startswith(_DEMO_PREFIX):
        return None
    try:
        return int(name[len(_DEMO_PREFIX):])
    except ValueError:
        return None


def _json_attr(value) -> str | None:
    """把 task_description / task_info / scene_info 序列化为 JSON 字符串。"""
    if value is None:
        return None
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return json.dumps(str(value), ensure_ascii=False)


def _pid_alive(pid: int) -> bool:
    """进程是否存活（仅用于判断残留锁）。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        # PermissionError 等：进程存在但无权限发信号
        return True
    return True


class _SaveJob:
    """一个待写入主文件的集（数值 payload + 各相机视频 remux 的 future）。"""

    __slots__ = ("demo_index", "demo_name", "job_dir", "futures", "image_keys", "attr_texts", "num_samples")

    def __init__(
        self,
        demo_index: int,
        job_dir: str,
        futures: dict[str, Future],
        image_keys: list[str],
        attr_texts: dict[str, str | None],
    ) -> None:
        self.demo_index = demo_index
        self.demo_name = f"{_DEMO_PREFIX}{demo_index}"
        self.job_dir = job_dir
        self.futures = futures
        self.image_keys = image_keys
        self.attr_texts = attr_texts
        self.num_samples = 0


class RobomimicDataStorage(AbstractDataStorage):
    """Robomimic 风格数据存储中间类（单 HDF5 文件多集）。

    流程（每集）：
        1. 外部调用 ``configure_robomimic`` 注入 env / cameras_conf（run() 前），
           同时获取文件锁、启动后台保存线程
        2. 每步 ``collection_data(obs, env, simulate_index=k, command_targets=...)``：
           只把数值行和 k 留在内存，不做任何 IO
        3. 任务成功 → ``save_data``：提交各相机视频区间 remux → 数值行落
           ``payload.npz`` → job 入队 → 立即返回 ``"demo_<N>"``，清空内存
        4. 任务失败 → ``clear_data``：只清内存

    线程职责：
        T0（主线程）：控制 → 物理 → collection_data（纯内存）→ render
        T-rec（各 recorder save_worker）：区间 remux 成 MP4
        T-save（本类专职保存线程）：等 MP4 → 解码 → 写主 HDF5

    主文件的所有 HDF5 访问都在 T-save（或在未启动 T-save 时由主线程只读 / 初始化）。
    """

    DEFAULT_ACTION_KEYS = ("/action/end/target_position", "/action/end/target_orientation")
    # vendored robomimic 的 EnvType.ORCA_GYM_TYPE（已有 EnvOrcaGym）
    ORCA_GYM_ENV_TYPE = _ORCA_GYM_ENV_TYPE

    @classmethod
    def default_env_args(cls, env_name: str = "DataCollection") -> dict:
        """构造默认 ``env_args``：``{"env_name", "type", "env_kwargs"}``。"""
        return {"env_name": env_name, "type": cls.ORCA_GYM_ENV_TYPE, "env_kwargs": {}}

    def __init__(
        self,
        dataset_path: str,
        robot_profile: RobotProfile,
        hdf5_path: str = "demo.hdf5",
        *,
        action_keys=DEFAULT_ACTION_KEYS,
        env_args: dict | None = None,
        image_compression: str | None = "gzip",  # "gzip" | "lzf" | None
    ) -> None:
        """初始化 Robomimic 存储。

        Args:
            dataset_path: 数据集保存根目录（主 HDF5 与 job 目录所在目录）。
            robot_profile: 机器人型号 profile 实例。
            hdf5_path: 主 HDF5 文件名（相对 dataset_path，可含子目录）。
            action_keys: 拼接 ``actions`` 的命令快照 key，按顺序沿末维展平拼接。
            env_args: 写入 ``data.attrs["env_args"]`` 的环境元信息，None 用默认值。
            image_compression: 图像数据集的 HDF5 压缩方式，``"gzip"`` / ``"lzf"`` /
                ``None``。
        """
        if image_compression not in ("gzip", "lzf", None):
            raise ValueError(
                f"image_compression 只支持 'gzip' / 'lzf' / None，收到 {image_compression!r}"
            )
        if not action_keys:
            raise ValueError("action_keys 不能为空")

        super().__init__(dataset_path=dataset_path, robot_profile=robot_profile)
        self.hdf5_path = hdf5_path
        self._rb_action_keys: tuple[str, ...] = tuple(action_keys)
        self._rb_env_args: dict = dict(_DEFAULT_ENV_ARGS if env_args is None else env_args)
        self._rb_compression = image_compression

        self._rb_env: OrcaGymLocalEnv | None = None
        self._rb_cameras_conf: dict = {}
        self._rb_lock_path: str | None = None
        self._rb_closed = False

        # 后台保存线程与队列（configure_robomimic 时启动）
        self._rb_save_thread: threading.Thread | None = None
        self._rb_save_queue: queue.Queue = queue.Queue()
        self._rb_result_lock = threading.Lock()
        self._rb_index_lock = threading.Lock()
        self._rb_next_demo_index = 0
        self._rb_saved: list[str] = []
        self._rb_failed: list[tuple[str, str]] = []
        # 已入队、后台尚未处理完的 job 数（含正在写的那集），用于 close() 的进度提示
        self._rb_pending_count = 0
        # 等待 recorder remux 完成的兜底超时（秒），超时按 job 失败处理
        self._rb_remux_timeout = 300.0

        self._reset_episode()

    # -- 路径 / 计数 --

    @property
    def hdf5_absolute_path(self) -> str:
        """主 HDF5 文件绝对路径。"""
        return os.path.join(self.dataset_path, self.hdf5_path)

    @property
    def num_demos(self) -> int:
        """主文件的 demo 数（采集期间含已入队、后台尚未写完的集）。"""
        if self._rb_lock_path is None:
            return self._count_main_demos()
        return self._rb_next_demo_index

    @property
    def saved_demos(self) -> list[str]:
        """后台已成功写入主文件的 demo 名（本进程内）。"""
        with self._rb_result_lock:
            return list(self._rb_saved)

    @property
    def failed_demos(self) -> list[tuple[str, str]]:
        """后台保存失败的 ``(demo 名, 错误信息)`` 列表（本进程内）。"""
        with self._rb_result_lock:
            return list(self._rb_failed)

    @property
    def image_keys(self) -> list[str]:
        """图像 obs key 列表（``<camera>_image``）。"""
        return [f"{cam}{_IMAGE_SUFFIX}" for cam in self._rb_rgb_cameras()]

    # -- 配置注入 --

    def configure_robomimic(self, env: OrcaGymLocalEnv, cameras_conf: dict) -> None:
        """在 run() 开始前调用，注入 env 与相机配置。

        仅 ``capture_rgb=True`` 的相机嵌入图像。同一主文件只允许一个进程写，
        此处获取文件锁；随后扫描主文件得到下一个 demo 序号、清理上次异常退出
        残留的 ``__writing`` 组，并启动后台保存线程。重复调用幂等。

        Args:
            env: OrcaGym 环境（用于 ``get_recorder_manager``）。
            cameras_conf: 相机配置（与 ``setup_cameras`` 注入的一致）。

        Raises:
            ValueError: 没有任何相机开启 RGB 流。
            RuntimeError: 同一主文件已被其他进程写入，或 ``close`` 后再次配置。
        """
        if self._rb_closed:
            raise RuntimeError("[Robomimic] storage 已 close，不能再次 configure_robomimic")
        self._rb_env = env
        self._rb_cameras_conf = dict(cameras_conf)
        if not self._rb_rgb_cameras():
            raise ValueError(
                "cameras_conf 中没有任何 capture_rgb=True 的相机；"
                "Robomimic 采集需要一个开启 RGB 流的相机作为主相机"
            )
        if self._rb_lock_path is None:
            self._acquire_lock()
            self._rb_next_demo_index = self._scan_main_file()
            self._warn_stale_pending()

        thread = self._rb_save_thread
        if thread is None or not thread.is_alive():
            self._rb_save_thread = threading.Thread(
                target=self._save_loop, name="robomimic-hdf5-saver", daemon=True
            )
            self._rb_save_thread.start()

    def _rb_rgb_cameras(self) -> list[str]:
        return [
            name for name, props in self._rb_cameras_conf.items() if props.get("capture_rgb", False)
        ]

    # -- 文件锁 --

    def _acquire_lock(self) -> None:
        """以 ``O_CREAT | O_EXCL`` 创建 ``<hdf5>.lock``，保证单进程写主文件。"""
        lock_path = self.hdf5_absolute_path + ".lock"
        os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
        while True:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                stale = False
                pid = 0
                try:
                    with open(lock_path, "r", encoding="utf-8") as f:
                        pid = int(f.read().strip() or 0)
                    stale = pid == os.getpid() or not _pid_alive(pid)
                except (OSError, ValueError):
                    stale = True
                if not stale:
                    raise RuntimeError(
                        f"Robomimic HDF5 主文件已被进程 {pid} 写入: "
                        f"{self.hdf5_absolute_path}；同一主文件只允许一个进程写"
                    )
                os.remove(lock_path)

        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        self._rb_lock_path = lock_path

    def _release_lock(self) -> None:
        if self._rb_lock_path is not None:
            try:
                os.remove(self._rb_lock_path)
            except OSError:
                pass
            self._rb_lock_path = None

    # -- 覆盖 AbstractDataStorage 的接口 --

    def get_collected_frame_count(self) -> int:
        """当前集内存中的行数（供 manager 的最短帧数校验）。本集中止时返回 0。"""
        if self._rb_episode_error is not None:
            return 0
        return len(self._rb_step_sim_indices)

    def collection_data(self, data: dict, env: OrcaGymLocalEnv, **kwargs) -> None:
        """收集一步的数值数据（纯内存，无 IO）。

        Args:
            data: ``obs_callback`` 返回的观测字典。
            env: OrcaGym 环境（保留参数，使用 ``configure_robomimic`` 注入的 env）。
            **kwargs: 必须含 ``simulate_index``；``command_targets`` 为命令快照。

        Raises:
            ValueError: 缺 action key、key 映射后重名，或与保留名 / 图像 key 冲突。
        """
        if self._rb_env is None:
            _logger.warning("[Robomimic] 未调用 configure_robomimic，忽略 collection_data")
            return
        if self._rb_episode_error is not None:
            return
        simulate_index = kwargs.get("simulate_index")
        if simulate_index is None:
            _logger.warning("[Robomimic] 缺少 simulate_index，忽略本步")
            return

        row, action = self._build_row(data, kwargs.get("command_targets"))
        if not self._rb_first_row:
            reserved = set(self.image_keys) | {_ACTIONS_NAME}
            conflict = sorted(set(row) & reserved)
            if conflict:
                raise ValueError(
                    f"[Robomimic] obs key {conflict} 与图像 key / actions 保留名冲突，"
                    f"无法写入 Robomimic HDF5"
                )
            self._rb_first_row = {k: (v.shape, v.dtype) for k, v in row.items()}
            self._rb_first_action_shape = action.shape
        elif not self._row_matches_first(row, action):
            self._fail_episode(
                ValueError(
                    "[Robomimic] 本集内字段集合 / 形状 / dtype 与首行不一致，"
                    f"第 {len(self._rb_step_sim_indices)} 行字段: {sorted(row)}"
                )
            )
            return

        # 行契约：第 i 行 = (obs_i, actions=command_{i+1})，与自定义 HDF5 /
        # LeRobot / RLDS 的移位一致。上一行的 obs 配上本步命令后成行；本行 obs
        # 先缓存，等下一步调用的命令。末行没有下一步命令，不会成行。
        if self._rb_prev_row is not None:
            for key, value in self._rb_prev_row.items():
                self._rb_row_buffers.setdefault(key, []).append(value)
            self._rb_actions.append(action)
            self._rb_step_sim_indices.append(self._rb_prev_sim_idx)
        self._rb_prev_row = row
        self._rb_prev_sim_idx = int(simulate_index)

    def save_data(self, env: OrcaGymLocalEnv | None = None, **kwargs) -> str | None:
        """任务成功：把当前集提交给后台保存，立即返回 ``"demo_<N>"``。

        本方法只做三件轻量的事：提交各相机视频区间 remux、把数值行写成
        ``payload.npz``、job 入队。解码和 HDF5 写入都在后台保存线程完成，退出前
        必须调用 ``close()`` 等待写完。

        Args:
            env: OrcaGym 环境（用于 ``get_recorder_manager``）；None 用
                ``configure_robomimic`` 注入的 env。
            **kwargs: ``task_description`` / ``task_info`` / ``scene_info``
                写入 demo 组 attrs（JSON 字符串）。

        Returns:
            ``"demo_<N>"``；本集已中止、没有行或提交失败时返回 None。
        """
        if self._rb_episode_error is not None:
            _logger.warning(f"[Robomimic] 本集已中止（{self._rb_episode_error}），丢弃")
            self._reset_episode()
            return None
        if not self._rb_step_sim_indices:
            _logger.warning("[Robomimic] 帧数不足（0），丢弃本集")
            return None

        env = env or self._rb_env
        if env is None:
            raise RuntimeError("[Robomimic] 未调用 configure_robomimic，无法保存视频")

        try:
            arrays = {
                f"{_PAYLOAD_OBS_PREFIX}{key}": np.stack(values)
                for key, values in self._rb_row_buffers.items()
            }
            arrays[_ACTIONS_NAME] = np.stack(self._rb_actions)
        except ValueError as e:
            self._fail_episode(e)
            self._reset_episode()
            return None
        steps = np.asarray(self._rb_step_sim_indices, dtype=np.int64)
        arrays[_STEP_INDICES_NAME] = steps
        num_samples = int(len(steps))

        with self._rb_index_lock:
            demo_index = self._rb_next_demo_index
            self._rb_next_demo_index += 1
        demo_name = f"{_DEMO_PREFIX}{demo_index}"
        job_dir = os.path.join(self._pending_root(), demo_name)

        try:
            os.makedirs(job_dir, exist_ok=True)
            np.savez(os.path.join(job_dir, _PAYLOAD_NAME), **arrays)

            k_first = int(steps[0])
            k_last = int(steps[-1])
            manager = env.get_recorder_manager()
            futures = {}
            for cam in self._rb_rgb_cameras():
                # 渲染限频时末步可能没有帧，而区间任务要等到 simulate_index >= end
                # 的帧才触发：终点取「末步步号」与「该相机最新帧号」中较小者，
                # 否则最后一集的保存会一直等下一帧，close() 永不返回
                latest = manager.get_latest_frame_simulate_index(cam)
                end = k_last if latest is None else min(k_last, int(latest))
                futures[cam] = manager.save_streaming(
                    cam,
                    os.path.join(job_dir, f"{cam}.mp4"),
                    k_first,
                    end,
                    stream_kind="color",
                    truncate_to_keyframe=False,  # 保留区间开头的非关键帧（IDR primer）
                )
            job = _SaveJob(
                demo_index, job_dir, futures, self.image_keys,
                {name: _json_attr(kwargs.get(name)) for name in _ATTR_NAMES},
            )
            with self._rb_result_lock:
                self._rb_pending_count += 1
            self._rb_save_queue.put(job)
        except Exception as e:
            self._rollback_demo_index(demo_index)
            self._remove_job_dir(job_dir)
            _logger.error(f"[Robomimic] {demo_name} 提交保存失败，丢弃本集: {e}")
            self._reset_episode()
            return None

        self._reset_episode()
        _logger.info(
            f"[Robomimic] {demo_name} 已提交后台保存（{num_samples} 行，步号 [{k_first}, {k_last}]）"
        )
        return demo_name

    def clear_data(self) -> None:
        """任务失败：只清空内存中的当前集。无磁盘 IO，已提交的 job 不受影响。"""
        self._reset_episode()

    def close(self) -> None:
        """on_run_end 调用：等后台保存线程写完、打印汇总、释放文件锁。幂等。

        队列里还有集时每 ``_CLOSE_LOG_INTERVAL`` 秒提示一次剩余数量。
        """
        self.clear_data()
        thread = self._rb_save_thread
        if thread is not None and thread.is_alive():
            self._rb_save_queue.put(None)
            next_log = time.monotonic() + _CLOSE_LOG_INTERVAL
            while thread.is_alive():
                thread.join(timeout=1.0)
                if thread.is_alive() and time.monotonic() >= next_log:
                    _logger.info(
                        f"[Robomimic] 等待后台保存完成，剩余 {self._rb_pending_count} 集..."
                    )
                    next_log = time.monotonic() + _CLOSE_LOG_INTERVAL
        self._release_lock()
        if not self._rb_closed:
            self._rb_closed = True
            _logger.info(
                f"[Robomimic] 保存汇总: 成功 {len(self._rb_saved)} 集，"
                f"失败 {len(self._rb_failed)} 集，主文件 {self.hdf5_absolute_path}"
            )

    def _save_episode_videos(self, env: OrcaGymLocalEnv) -> dict:
        """Robomimic 不单独存 MP4（图像已嵌入 HDF5）。"""
        return {}

    # -- 行构造 --

    def _build_row(self, data: dict, command_targets: dict | None) -> tuple[dict, np.ndarray]:
        """合并 obs 与命令快照，拼出 ``actions`` 与扁平化 obs 数组。

        Returns:
            ``(obs 行, action)``。

        Raises:
            ValueError: 缺 action key，或 key 映射后重名（如 ``a/b`` 与 ``a_b``）。
        """
        merged = {**data, **(command_targets or {})}
        row: dict[str, np.ndarray] = {}
        for key, value in merged.items():
            flat = _flatten_key(key)
            if flat in row:
                raise ValueError(
                    f"[Robomimic] obs key 映射后重名: {flat!r}（来自 {key!r}），"
                    f"无法写入 Robomimic HDF5"
                )
            row[flat] = np.asarray(value)
        parts = []
        for key in self._rb_action_keys:
            if key not in merged:
                raise ValueError(
                    f"[Robomimic] 缺少 action key {key!r}（已有 key: {sorted(merged)}）；"
                    f"请确认控制器提供了命令快照，或用 action_keys 指定其他 key"
                )
            parts.append(np.asarray(merged[key], dtype=np.float32).reshape(-1))
        return row, np.concatenate(parts)

    def _row_matches_first(self, row: dict, action: np.ndarray) -> bool:
        """本集后续行的字段集合 / 形状 / dtype 是否与首行一致。"""
        if set(row) != set(self._rb_first_row) or action.shape != self._rb_first_action_shape:
            return False
        return all(
            row[key].shape == self._rb_first_row[key][0]
            and row[key].dtype == self._rb_first_row[key][1]
            for key in row
        )

    def _fail_episode(self, error: BaseException) -> None:
        self._rb_episode_error = error
        self._rb_row_buffers.clear()
        self._rb_actions.clear()
        self._rb_step_sim_indices.clear()
        self._rb_prev_row = None
        _logger.error(f"[Robomimic] 本集已中止: {error}")

    def _reset_episode(self) -> None:
        """清空当前集的内存状态。"""
        # 各 obs key 的列缓存（首行决定 key 集合）
        self._rb_row_buffers: dict[str, list[np.ndarray]] = {}
        self._rb_actions: list[np.ndarray] = []
        self._rb_step_sim_indices: list[int] = []
        self._rb_first_row: dict[str, tuple[tuple, np.dtype]] = {}
        self._rb_first_action_shape: tuple = ()
        self._rb_episode_error: BaseException | None = None
        # 缓存的本行 obs 与步号，等下一步命令到达后成行（见 collection_data 行契约）
        self._rb_prev_row: dict[str, np.ndarray] | None = None
        self._rb_prev_sim_idx: int = 0

    def _rollback_demo_index(self, demo_index: int) -> None:
        """提交 / 保存失败的是最后一个 job 时回退序号，避免主文件出现空洞。"""
        with self._rb_index_lock:
            if demo_index == self._rb_next_demo_index - 1:
                self._rb_next_demo_index = demo_index

    # -- 后台保存 --

    def _pending_root(self) -> str:
        return os.path.join(self.dataset_path, f"{_PENDING_PREFIX}{os.getpid()}")

    def _save_loop(self) -> None:
        """专职保存线程：逐个处理 job，``None`` 哨兵退出。

        单个 job 失败只记录并保留 job 目录，不影响后续 job。
        """
        while True:
            item = self._rb_save_queue.get()
            if item is None:
                return
            started = time.monotonic()
            try:
                self._process_job(item)
            except Exception as e:
                with self._rb_result_lock:
                    self._rb_pending_count -= 1
                    self._rb_failed.append((item.demo_name, str(e)))
                self._rollback_demo_index(item.demo_index)
                _logger.error(
                    f"[Robomimic] {item.demo_name} 保存失败: {e}；"
                    f"job 目录已保留供人工挽救: {item.job_dir}"
                )
                continue
            with self._rb_result_lock:
                self._rb_pending_count -= 1
                self._rb_saved.append(item.demo_name)
            _logger.info(
                f"[Robomimic] ✓ {item.demo_name} 保存完成（{item.num_samples} 行，"
                f"耗时 {time.monotonic() - started:.1f}s，主文件: {self.hdf5_absolute_path}）"
            )

    def _process_job(self, job: _SaveJob) -> None:
        """等各相机 MP4 就绪 → 写主文件 → 删 job 目录。"""
        with np.load(os.path.join(job.job_dir, _PAYLOAD_NAME)) as npz:
            arrays = {key: npz[key] for key in npz.files}
        steps = arrays[_STEP_INDICES_NAME]
        job.num_samples = int(len(steps))

        videos: dict[str, tuple[str, list[int], int]] = {}
        for cam, fut in job.futures.items():
            result = fut.result(timeout=self._rb_remux_timeout)  # 等 recorder 的 remux 完成
            videos[f"{cam}{_IMAGE_SUFFIX}"] = (
                result.file_path, list(result.frame_indices), int(result.frame_count),
            )
        self._write_meta(job, videos)

        main_path = self.hdf5_absolute_path
        os.makedirs(os.path.dirname(main_path) or ".", exist_ok=True)

        # 续采校验放在只读阶段完成：校验失败不触碰主文件
        if os.path.exists(main_path):
            with h5py.File(main_path, "r") as main:
                data_group = main[_DATA_GROUP] if _DATA_GROUP in main else None
                first_name = _DEMO_PREFIX + "0"
                first = data_group[first_name] if data_group is not None and first_name in data_group else None
                self._check_schema(first, arrays, job.image_keys)
                for image_key in job.image_keys:
                    self._check_image_shape(first, image_key, videos[image_key][0])
                if data_group is not None and job.demo_name in data_group:
                    raise RuntimeError(f"[Robomimic] 主文件已存在 {job.demo_name}，拒绝覆盖")

        with h5py.File(main_path, "a") as main:
            data_group = main.require_group(_DATA_GROUP)
            # 先写到临时组名，写完原子改名，主文件不会出现半截 demo
            writing_name = job.demo_name + _WRITING_SUFFIX
            if writing_name in data_group:
                del data_group[writing_name]
            demo = data_group.create_group(writing_name)
            try:
                demo.create_dataset(_ACTIONS_NAME, data=arrays[_ACTIONS_NAME])
                obs = demo.create_group(_OBS_GROUP)
                for key, value in arrays.items():
                    if key.startswith(_PAYLOAD_OBS_PREFIX):
                        obs.create_dataset(key[len(_PAYLOAD_OBS_PREFIX):], data=value)
                for image_key in job.image_keys:
                    mp4_path, frame_indices, frame_count = videos[image_key]
                    self._write_images(obs, image_key, mp4_path, frame_indices, frame_count, steps)

                demo.attrs["num_samples"] = job.num_samples
                for name, text in job.attr_texts.items():
                    if text is not None:
                        demo.attrs[name] = text
                if "env_args" not in data_group.attrs:
                    data_group.attrs["env_args"] = json.dumps(self._rb_env_args, ensure_ascii=False)
                main.move(f"/{_DATA_GROUP}/{writing_name}", f"/{_DATA_GROUP}/{job.demo_name}")
                main.flush()
                self._fsync(main)
            except BaseException:
                if writing_name in data_group:
                    del data_group[writing_name]
                raise

        self._remove_job_dir(job.job_dir)

    def _remove_job_dir(self, job_dir: str) -> None:
        shutil.rmtree(job_dir, ignore_errors=True)
        pending_root = self._pending_root()
        if os.path.isdir(pending_root) and not os.listdir(pending_root):
            os.rmdir(pending_root)

    @staticmethod
    def _peek_frame_size(mp4_path: str) -> tuple[int, ...]:
        """只解码 MP4 首帧，得到图像形状 ``(H, W, 3)``。"""
        with av.open(mp4_path) as container:
            for frame in container.decode(container.streams.video[0]):
                return frame.to_ndarray(format="rgb24").shape
        raise RuntimeError(f"[Robomimic] 视频没有可解码的帧: {mp4_path}")

    @classmethod
    def _check_image_shape(cls, first: h5py.Group | None, image_key: str, mp4_path: str) -> None:
        """续采校验（图像部分）：新集图像形状须与 ``demo_0`` 一致。"""
        if first is None:
            return
        ref = first[_OBS_GROUP][image_key]
        shape = cls._peek_frame_size(mp4_path)
        if tuple(ref.shape[1:]) != shape or ref.dtype != np.dtype(np.uint8):
            raise ValueError(
                f"[Robomimic] 续采 obs/{image_key} 与 demo_0 不一致: "
                f"{shape}/uint8 vs {ref.shape[1:]}/{ref.dtype}"
            )

    def _write_images(
        self,
        obs: h5py.Group,
        name: str,
        mp4_path: str,
        frame_indices: list[int],
        frame_count: int,
        steps: np.ndarray,
    ) -> None:
        """解码 MP4，按「不晚于该步的最后一帧」对齐，写 ``(T, H, W, 3)`` uint8。"""
        if not frame_indices:
            raise RuntimeError(f"[Robomimic] {name} 的视频区间内没有帧: {mp4_path}")
        # MP4 开头的 primer 帧不计入 frame_indices，但在文件里占位
        primer_count = max(0, frame_count - len(frame_indices))
        positions = align_steps_to_video_frames(steps.tolist(), frame_indices, primer_count)
        rows_by_pos: dict[int, list[int]] = {}
        for row, pos in enumerate(positions.tolist()):
            rows_by_pos.setdefault(pos, []).append(row)
        wanted = sorted(rows_by_pos)

        dataset = None
        with av.open(mp4_path) as container:
            stream = container.streams.video[0]
            done = 0
            pos = 0
            for frame in container.decode(stream):
                if pos != wanted[done]:
                    pos += 1
                    continue
                image = frame.to_ndarray(format="rgb24")
                if dataset is None:
                    dataset = self._create_image_dataset(obs, name, int(len(steps)), image)
                for row in rows_by_pos[pos]:
                    dataset[row] = image
                done += 1
                pos += 1
                if done == len(wanted):
                    break
            if done < len(wanted):
                raise RuntimeError(
                    f"[Robomimic] {name} 解码帧数不足: 需要 MP4 第 {wanted[-1]} 帧，"
                    f"实际只解出 {pos} 帧"
                )

    def _create_image_dataset(
        self, obs: h5py.Group, name: str, num_samples: int, image: np.ndarray
    ) -> h5py.Dataset:
        """创建图像数据集：单帧一块，便于按帧追加。"""
        kwargs: dict = {"chunks": (1,) + image.shape}
        if self._rb_compression == "gzip":
            kwargs["compression"] = "gzip"
            kwargs["compression_opts"] = 4
        elif self._rb_compression == "lzf":
            kwargs["compression"] = "lzf"
        return obs.create_dataset(
            name, shape=(num_samples,) + image.shape, dtype=np.uint8, **kwargs
        )

    def _write_meta(self, job: _SaveJob, videos: dict[str, tuple[str, list[int], int]]) -> None:
        """把视频 ↔ 步号映射写入 job 目录 ``meta.json``（失败恢复时用）。"""
        meta = {
            "version": 1,
            "demo_name": job.demo_name,
            "num_samples": job.num_samples,
            "env_args": self._rb_env_args,
            "attrs": job.attr_texts,
            "videos": {
                key: {"file": os.path.basename(path), "frame_indices": indices, "frame_count": count}
                for key, (path, indices, count) in videos.items()
            },
        }
        with open(os.path.join(job.job_dir, _META_NAME), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    # -- 主文件 --

    def _scan_main_file(self) -> int:
        """主文件内 demo 最大序号 + 1，并清理上次异常退出残留的 ``__writing`` 组。"""
        path = self.hdf5_absolute_path
        if not os.path.exists(path):
            return 0
        indices: list[int] = []
        writing: list[str] = []
        with h5py.File(path, "r") as f:
            if _DATA_GROUP in f:
                for name in f[_DATA_GROUP]:
                    if name.endswith(_WRITING_SUFFIX):
                        writing.append(name)
                    else:
                        index = _demo_index(name)
                        if index is not None:
                            indices.append(index)
        if writing:
            _logger.warning(f"[Robomimic] 清理上次未写完的 demo 组: {writing}")
            with h5py.File(path, "a") as f:
                for name in writing:
                    del f[_DATA_GROUP][name]
        return max(indices) + 1 if indices else 0

    def _count_main_demos(self) -> int:
        """只读统计主文件内 demo 数（未持有文件锁时使用）。"""
        path = self.hdf5_absolute_path
        if not os.path.exists(path):
            return 0
        with h5py.File(path, "r") as f:
            if _DATA_GROUP not in f:
                return 0
            return sum(1 for name in f[_DATA_GROUP] if _demo_index(name) is not None)

    def _warn_stale_pending(self) -> None:
        """发现历史遗留的 job 目录只告警（含未写完的集，不自动删除）。"""
        if not os.path.isdir(self.dataset_path):
            return
        stale = [
            name for name in os.listdir(self.dataset_path)
            if name.startswith(_PENDING_PREFIX)
        ]
        if stale:
            _logger.warning(
                f"[Robomimic] {self.dataset_path} 下有未处理完的 job 目录: {stale}；"
                f"确认不需要后可手动删除"
            )

    @staticmethod
    def _check_schema(
        first: h5py.Group | None, arrays: dict[str, np.ndarray], image_keys: list[str]
    ) -> None:
        """续采校验：新集的 obs key 集合 / 形状 / dtype / action 维度须与 ``demo_0`` 一致。"""
        if first is None:
            return
        numeric = {key[len(_PAYLOAD_OBS_PREFIX):] for key in arrays if key.startswith(_PAYLOAD_OBS_PREFIX)}
        keys_first = set(first[_OBS_GROUP].keys())
        keys_new = numeric | set(image_keys)
        if keys_first != keys_new:
            raise ValueError(
                f"[Robomimic] 续采 obs key 集合与 demo_0 不一致: "
                f"缺少 {sorted(keys_first - keys_new)}，多出 {sorted(keys_new - keys_first)}"
            )
        for key in sorted(numeric):
            a = first[_OBS_GROUP][key]
            b = arrays[_PAYLOAD_OBS_PREFIX + key]
            if a.shape[1:] != b.shape[1:] or a.dtype != b.dtype:
                raise ValueError(
                    f"[Robomimic] 续采 obs/{key} 与 demo_0 不一致: "
                    f"{b.shape[1:]}/{b.dtype} vs {a.shape[1:]}/{a.dtype}"
                )
        if first[_ACTIONS_NAME].shape[1] != arrays[_ACTIONS_NAME].shape[1]:
            raise ValueError(
                f"[Robomimic] 续采 actions 维度与 demo_0 不一致: "
                f"{arrays[_ACTIONS_NAME].shape[1]} vs {first[_ACTIONS_NAME].shape[1]}"
            )

    @staticmethod
    def _fsync(main: h5py.File) -> None:
        """fsync 主文件（非文件描述符型驱动无 fd，忽略）。"""
        try:
            fd = main.id.get_vfd_handle()
        except (ValueError, AttributeError):
            return
        if fd is not None and fd >= 0:
            os.fsync(fd)
