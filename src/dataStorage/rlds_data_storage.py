"""RLDS / TFDS 格式数据存储层。

与 ``lerobot_data_storage.py`` 平行：``RobotProfile`` 负责 state 向量，
``RldsDataStorage`` 负责多相机同步取帧，``RldsDatasetWriter`` 负责把 episode
写成 TFDS（TFRecord）数据集。采集脚本只需 ``configure_rlds`` 注入依赖。

数据集 schema（RLDS，每个 example = 一个 episode）::

    steps: Dataset({
        observation: {state: (D,) float32, <image_key>: Image(H, W, 3) uint8, ...},
        action: (A,) float32,            # 控制器命令（臂命令快照 + 夹爪 ctrl）
        language_instruction: string,    # 任务描述
        is_first / is_last / is_terminal: bool,
    }),
    episode_metadata: {episode_id: int32, file_path: string}

image key 与 LeRobot 一致：color → ``{camera}``，depth → ``{camera}_depth``，
normal → ``{camera}_normal``，object_color → ``{camera}_object_color``。
最后一帧没有下一步命令可用，落盘时丢弃（与 LeRobot 约定相同）。

写入模型（流式后台构建）：
    TFDS 的 ``GeneratorBasedBuilder`` 只能一次性 ``download_and_prepare``，不能增量
    追加，因此 writer 在后台线程运行 ``download_and_prepare``，其
    ``_generate_examples`` 从队列阻塞地取 episode。主线程 ``flush_episode`` 把
    当前 episode 入队后即可继续采集，队列有界（``max_pending_episodes``）防止
    内存无限增长。

    注意：TFDS 内部并不把 example 逐条写成最终 TFRecord，而是先在内存缓冲到
    1GB，之后溢写到 incomplete 目录的临时 bucket 文件，结束时才重排成最终 shard。
    因此采集期间磁盘占用约为数据集大小的 1 倍，内存占用有界；进程崩溃会丢失
    尚未完成构建的全部数据（incomplete 目录）。收尾阶段（``close``）会屏蔽
    KeyboardInterrupt，避免一次误按 Ctrl+C 丢掉整场数据。

运行环境：转换依赖 tensorflow + tensorflow-datasets，在 ``create()`` 时导入
（采集脚本应在进入主循环前调用 ``create``，依赖缺失会立即报错），
缺失时抛出带安装提示的 ImportError。
"""
from __future__ import annotations

import logging
import os
import queue
import re
import threading
import types
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from orca_gym.recorder import SingleFrameTask

from dataStorage.abstract_data_storage import AbstractDataStorage
from dataStorage.robot_profile import RobotProfile

if TYPE_CHECKING:
    from orca_gym.environment.orca_gym_local_env import OrcaGymLocalEnv
    from orca_gym.recorder import FrameEntry

_logger = logging.getLogger(__name__)

# cameras_conf 传感器开关 → (stream_kind, image key 后缀)，与 lerobot_data_storage 一致
_STREAM_BY_CAPTURE_PROP: dict[str, tuple[str, str]] = {
    "capture_rgb": ("color", ""),
    "capture_depth": ("depth", "_depth"),
    "capture_normal": ("normal", "_normal"),
    "capture_object_color": ("object_color", "_object_color"),
}

_IMAGE_ENCODINGS = ("png", "jpeg")

# tf.train.Example 单条记录上限约 2GiB（int32 长度），留出序列化开销的余量。
# 一个 example 就是一个 episode，1080p 三相机时约 250 帧就会触顶。
_MAX_EPISODE_BYTES = 1_500_000_000

# 首字符限定为字母：TFDS 能构建 "1abc" 这类名字，但之后 tfds.load("1abc") 解析失败
_DATASET_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def _find_primary_rgb_camera(cameras_conf: dict) -> tuple[str, dict]:
    """返回第一个 ``capture_rgb=True`` 的 ``(camera_name, props)`` 作为主相机。

    开启哪些相机/流完全由配置文件里的 ``capture_*`` 开关决定；所有流都关闭的
    相机不会启动录制器，对它提交取帧任务会报 ``No color recorder``。
    """
    for cam_name, props in cameras_conf.items():
        if props.get("capture_rgb", False):
            return cam_name, props
    raise ValueError(
        "cameras_conf 中没有任何 capture_rgb=True 的相机；"
        "RLDS 采集需要一个开启 RGB 流的相机作为主相机（协调多相机取帧）"
    )


def _collect_image_keys(cameras_conf: dict) -> list[str]:
    """从 cameras_conf 推导 RLDS image feature key 列表（规则同 LeRobot）。"""
    keys: list[str] = []
    for cam_name, props in cameras_conf.items():
        for prop_key, (_stream_kind, suffix) in _STREAM_BY_CAPTURE_PROP.items():
            if props.get(prop_key, False):
                keys.append(f"{cam_name}{suffix}")
    return keys


@dataclass(frozen=True)
class RldsFeaturesSpec:
    """RLDS 数据集的 feature 定义参数（由 cameras_conf + RobotProfile 推导）。"""

    state_dim: int
    state_names: list[str]
    action_dim: int
    action_names: list[str]
    image_keys: list[str]
    image_shape: tuple[int, int, int]  # (H, W, 3)
    image_encoding: str  # "png" | "jpeg"


def _import_tfds():
    """延迟导入 tensorflow-datasets，缺失时给出明确的安装提示。"""
    try:
        import tensorflow_datasets as tfds
    except ImportError as e:  # pragma: no cover - 取决于运行环境
        raise ImportError(
            "RLDS→TFDS 转换需要 tensorflow 与 tensorflow-datasets，"
            "请在 conda 环境执行: pip install tensorflow-cpu tensorflow-datasets"
        ) from e
    return tfds


def _build_features(tfds, spec: RldsFeaturesSpec):
    """构建 RLDS schema（``tfds.features.FeaturesDict``）。"""
    step_features: dict = {
        "observation": {
            "state": tfds.features.Tensor(
                shape=(spec.state_dim,),
                dtype=np.float32,
                doc=f"Robot state: {', '.join(spec.state_names)}",
            ),
        },
        "action": tfds.features.Tensor(
            shape=(spec.action_dim,),
            dtype=np.float32,
            doc=f"Controller command: {', '.join(spec.action_names)}",
        ),
        "language_instruction": tfds.features.Text(doc="Task description"),
        "is_first": tfds.features.Scalar(dtype=np.bool_, doc="First step of the episode"),
        "is_last": tfds.features.Scalar(dtype=np.bool_, doc="Last step of the episode"),
        "is_terminal": tfds.features.Scalar(
            dtype=np.bool_,
            doc="Last stored step; the step after it has no stored command",
        ),
    }
    for key in spec.image_keys:
        step_features["observation"][key] = tfds.features.Image(
            shape=spec.image_shape,
            dtype=np.uint8,
            encoding_format=spec.image_encoding,
            doc=f"RGB frame of {key}",
        )
    # DatasetInfo.features 要求顶层是 FeaturesDict（不能直接传 dict）
    return tfds.features.FeaturesDict({
        "steps": tfds.features.Dataset(step_features),
        "episode_metadata": {
            "episode_id": tfds.features.Scalar(dtype=np.int32),
            "file_path": tfds.features.Text(),
        },
    })


def _make_builder_cls(dataset_name: str):
    """创建名为 ``dataset_name`` 的 ``GeneratorBasedBuilder`` 子类。

    builder 的 ``name`` 决定输出目录（``data_dir/<name>/<version>/<hash>/``）和
    TFRecord 文件名前缀，因此按数据集名动态建类。``skip_registration=True`` 避免
    同一进程内重复创建同名类时触发 TFDS 的注册名冲突。
    """
    tfds = _import_tfds()
    if not _DATASET_NAME_PATTERN.match(dataset_name):
        raise ValueError(
            f"RLDS 数据集名 {dataset_name!r} 非法：只允许小写字母、数字和下划线"
        )

    class _OrcaRldsBuilder(tfds.core.GeneratorBasedBuilder, skip_registration=True):
        """从 episode 队列取数据的 TFDS builder（单进程、无下载）。"""

        VERSION = tfds.core.Version("1.0.0")

        def __init__(self, *, episode_queue: "queue.Queue", spec: RldsFeaturesSpec, **kwargs):
            self._episode_queue = episode_queue
            self._spec = spec
            super().__init__(**kwargs)

        def _info(self):
            return tfds.core.DatasetInfo(
                builder=self,
                features=_build_features(tfds, self._spec),
                description="OrcaManipulation teleoperation dataset in RLDS format",
            )

        def _split_generators(self, dl_manager):
            del dl_manager  # 不下载任何外部数据
            return {"train": self._generate_examples()}

        def _generate_examples(self):
            """阻塞式消费 episode 队列，``None`` 为结束哨兵。

            生成器只会被 TFDS 消费一次（单进程 ``_build_from_generator``），
            所以队列模型成立；key 为字符串，TFDS 按 key 哈希分桶打乱。
            """
            while True:
                item = self._episode_queue.get()
                if item is None:
                    return
                yield item

    def _define(namespace: dict) -> None:
        namespace["name"] = dataset_name

    return types.new_class(
        dataset_name, (_OrcaRldsBuilder,), {"skip_registration": True}, _define
    )


# ---------------------------------------------------------------------------
# RldsDatasetWriter：封装 TFDS builder 的创建、流式入队与生命周期
# ---------------------------------------------------------------------------

class RldsDatasetWriter:
    """封装 TFDS builder 的创建、流式入队与生命周期。

    使用方式::

        writer = RldsDatasetWriter.create(...)   # 校验输出目录、创建 builder
        writer.start()                           # 启动后台 download_and_prepare
        ...  # add_step(...) / flush_episode() / discard_episode()
        writer.close()                           # 等待后台构建完成并写元数据

    线程职责：
        T-save（主相机 recorder 的 save_worker 线程）：``add_step`` 追加当前 episode
        T0（主线程）：``flush_episode`` 入队（队列满时阻塞，形成背压）
        T-build（后台线程）：``download_and_prepare`` 消费队列，序列化 + 落盘
    """

    def __init__(
        self,
        builder,
        episode_queue: "queue.Queue",
        spec: RldsFeaturesSpec,
        dataset_name: str,
    ) -> None:
        self._builder = builder
        self._queue = episode_queue
        self._spec = spec
        self._dataset_name = dataset_name
        self._steps: list[dict] = []
        self._next_ep_idx: int = 0
        self._accepted_episodes: int = 0
        self._skipped_episodes: int = 0
        self._build_thread: threading.Thread | None = None
        self._build_error: BaseException | None = None
        # 单帧图像字节数，用于 episode 体积预估（避免序列化后才发现超限）
        self._bytes_per_step = int(np.prod(spec.image_shape)) * len(spec.image_keys)

    @classmethod
    def create(
        cls,
        data_dir: str,
        dataset_name: str,
        cameras_conf: dict,
        state_dim: int,
        state_names: list[str],
        action_dim: int,
        action_names: list[str],
        max_pending_episodes: int = 1,
        image_encoding: str = "png",
    ) -> "RldsDatasetWriter":
        """创建 writer（不启动构建线程，需再调 ``start``）。

        Args:
            data_dir: TFDS 数据集根目录，最终数据写到
                ``data_dir/<dataset_name>/<version>/<hash>/``。
            dataset_name: 数据集名（小写字母 / 数字 / 下划线），决定输出子目录名。
            cameras_conf: 相机配置，用来推导 image key 与分辨率（取第一个相机的
                ``height`` / ``width``，假设所有相机分辨率一致）。
            state_dim: state / action 向量维度。
            state_names: state 列名（写入 feature doc）。
            action_dim: action 向量维度。
            action_names: action 列名（写入 feature doc）。
            max_pending_episodes: 等待后台构建的 episode 上限，超过后
                ``flush_episode`` 阻塞主线程。每个待处理 episode 会占用其原始
                图像大小的内存。
            image_encoding: 图像编码，``"png"`` 无损、``"jpeg"`` 更快更小但有损。

        Raises:
            FileExistsError: ``data_dir`` 下已存在同名数据集（TFDS 不支持追加）。
            ValueError: 数据集名非法或 image_encoding 不支持。
        """
        if image_encoding not in _IMAGE_ENCODINGS:
            raise ValueError(
                f"image_encoding={image_encoding!r} 不支持，可选: {_IMAGE_ENCODINGS}"
            )
        if not data_dir or not str(data_dir).strip():
            raise ValueError("RLDS 数据集 data_dir 为空，请指定专用输出目录")

        image_keys = _collect_image_keys(cameras_conf)
        if not image_keys:
            raise ValueError("cameras_conf 未开启任何 capture_* 流，无法推导 image key")
        # 分辨率取主相机（第一个 capture_rgb=True 的相机）：配置里排在前面但
        # 所有流都关闭的相机不会启动录制器，不能拿它的属性当基准
        primary_props = _find_primary_rgb_camera(cameras_conf)[1]
        # schema 里每路图像共用一个 shape，分辨率不一致的相机帧会在采集时被逐帧
        # 丢弃、整场得到空数据集，所以在这里直接拦截
        shapes = {
            cam: (int(props.get("height", 720)), int(props.get("width", 1080)))
            for cam, props in cameras_conf.items()
            if any(props.get(flag, False) for flag in _STREAM_BY_CAPTURE_PROP)
        }
        if len(set(shapes.values())) > 1:
            raise ValueError(
                f"各相机分辨率不一致（name: (height, width)）: {shapes}；"
                f"RLDS schema 要求所有开启的相机分辨率相同"
            )
        image_shape = (
            int(primary_props.get("height", 720)),
            int(primary_props.get("width", 1080)),
            3,
        )
        spec = RldsFeaturesSpec(
            state_dim=state_dim,
            state_names=state_names,
            action_dim=action_dim,
            action_names=action_names,
            image_keys=image_keys,
            image_shape=image_shape,
            image_encoding=image_encoding,
        )

        if max_pending_episodes < 1:
            raise ValueError(f"max_pending_episodes 必须 >= 1，收到 {max_pending_episodes}")

        builder_cls = _make_builder_cls(dataset_name)
        episode_queue: queue.Queue = queue.Queue(maxsize=max_pending_episodes)
        builder = builder_cls(
            episode_queue=episode_queue,
            spec=spec,
            data_dir=str(data_dir),
        )
        if Path(builder.data_dir).exists():
            raise FileExistsError(
                f"RLDS 数据集已存在: {builder.data_dir}。"
                f"TFDS 不支持向已有数据集追加，请更换 --rlds_out / --dataset_name "
                f"或先删除该目录"
            )
        return cls(
            builder=builder,
            episode_queue=episode_queue,
            spec=spec,
            dataset_name=dataset_name,
        )

    # -- 属性 --

    @property
    def dataset_name(self) -> str:
        return self._dataset_name

    @property
    def data_dir(self) -> str:
        """TFDS 数据集目录（构建成功后含 TFRecord / dataset_info.json / features.json）。"""
        return self._builder.data_dir

    @property
    def image_shape(self) -> tuple[int, int, int]:
        """image feature 的 ``(H, W, 3)``，供采集侧校验解码帧形状。"""
        return self._spec.image_shape

    @property
    def image_keys(self) -> list[str]:
        return self._spec.image_keys

    @property
    def episode_step_count(self) -> int:
        """当前 episode 已缓存的步数（不含尚未 flush 的部分）。"""
        return len(self._steps)

    @property
    def num_flushed_episodes(self) -> int:
        """已 ``flush_episode`` 的 episode 数（含体积超限被跳过的）。"""
        return self._next_ep_idx

    @property
    def num_skipped_episodes(self) -> int:
        """因体积超过 TFRecord 单条上限被丢弃的 episode 数。"""
        return self._skipped_episodes

    @property
    def num_written_episodes(self) -> int:
        """TFDS 实际写出的 episode 数（``close`` 之后有效）。"""
        split = self._builder.info.splits.get("train")
        return int(split.num_examples) if split is not None else 0

    # -- 生命周期 --

    def start(self) -> None:
        """启动后台 ``download_and_prepare`` 线程。"""
        if self._build_thread is not None:
            raise RuntimeError("RldsDatasetWriter.start() 已调用过")
        self._build_thread = threading.Thread(
            target=self._run_build, name="rlds-tfds-builder", daemon=True
        )
        self._build_thread.start()
        _logger.info(f"[RLDS] 后台构建线程已启动: {self._builder.data_dir}")

    def _run_build(self) -> None:
        try:
            self._builder.download_and_prepare()
        except BaseException as e:  # 任何失败都要回报给主线程，而不是静默丢线程
            self._build_error = e
            _logger.exception(f"[RLDS] 后台构建失败: {e}")

    def close(self) -> None:
        """通知生成器结束，等待后台构建完成。

        没有任何 episode 入队时 TFDS 不会生成数据集，此时仅告警不抛错。

        Raises:
            RuntimeError: 后台 ``download_and_prepare`` 失败（数据集不可用，
                需查看日志中的原始异常）。
        """
        if self._build_thread is None:
            return
        # 收尾期间屏蔽 KeyboardInterrupt：manager 在调用 on_run_end 之前已恢复
        # 默认 SIGINT 处理，此时一次误按就会杀掉构建线程、丢掉整场数据
        while True:
            try:
                self._finish_build()
                break
            except KeyboardInterrupt:
                _logger.warning(
                    "[RLDS] 正在完成 TFDS 构建（可能需要数分钟），已忽略中断信号。"
                    f"确实要放弃，请另行执行: kill -9 {os.getpid()}"
                )
    def _finish_build(self) -> None:
        """入队结束哨兵并等待后台构建完成（不处理 KeyboardInterrupt）。"""
        try:
            self._enqueue(None)
        except RuntimeError:
            # 构建线程已失败（哨兵无法被消费），记录后直接 join 收尾
            _logger.warning(f"[RLDS] 结束哨兵未能入队，后台构建已失败: {self._build_error}")
        self._build_thread.join()
        if self._build_error is not None:
            if self._accepted_episodes == 0:
                _logger.warning(
                    f"[RLDS] 未采集到任何 episode，未生成数据集: {self._build_error}"
                )
                return
            raise RuntimeError(
                f"[RLDS] TFDS 构建失败，数据集不可用: {self._build_error}"
            ) from self._build_error
        _logger.info(
            f"[RLDS] 数据集构建完成: {self.data_dir} "
            f"(episodes={self.num_written_episodes}, skipped={self._skipped_episodes})"
        )

    # -- 流式写帧 --

    def add_step(self, state: np.ndarray, action: np.ndarray, images: dict) -> None:
        """向当前 episode 追加一步。

        Args:
            state: ``observation.state``，形状 ``(state_dim,)`` float32。
            action: ``action``（next-step 移位后的 state），形状 ``(state_dim,)``。
            images: ``{image_key: np.ndarray}``，uint8 ``(H, W, 3)``。
        """
        self._steps.append(
            {"observation": {"state": state, **images}, "action": action}
        )

    def flush_episode(self, task: str) -> int:
        """把当前 episode 打包成 RLDS example 入队，返回 episode_index。

        入队后 ``_steps`` 立即清空，可开始下一集。若预估体积超过 TFRecord
        单条上限，则丢弃本集并记录错误日志（TFDS 无法序列化该 example）。

        Args:
            task: 任务语言描述，写入每步的 ``language_instruction``。

        Returns:
            episode_index（无论是否被跳过都会消耗一个编号）。
        """
        steps = self._steps
        self._steps = []
        ep_idx = self._next_ep_idx
        self._next_ep_idx += 1

        num_steps = len(steps)
        estimated_bytes = num_steps * self._bytes_per_step
        if estimated_bytes > _MAX_EPISODE_BYTES:
            self._skipped_episodes += 1
            # 预估按原始 uint8 字节算，是保守上界（png/jpeg 通常更小）
            _logger.error(
                f"[RLDS] Episode {ep_idx} 原始图像约 {estimated_bytes / 1e9:.2f} GB，"
                f"超过 TFRecord 单条上限 {_MAX_EPISODE_BYTES / 1e9:.2f} GB，已丢弃"
                f"（按未压缩字节保守估计）。请缩短 episode、减少相机或降低分辨率"
            )
            return ep_idx

        if self._build_thread is None:
            raise RuntimeError("RldsDatasetWriter 未 start()，episode 无法入队")
        if num_steps == 0:
            raise RuntimeError("flush_episode() 时当前 episode 没有任何步")

        last = num_steps - 1
        example = {
            "steps": [
                {
                    **step,
                    "language_instruction": task,
                    "is_first": i == 0,
                    "is_last": i == last,
                    "is_terminal": i == last,
                }
                for i, step in enumerate(steps)
            ],
            "episode_metadata": {
                "episode_id": ep_idx,
                "file_path": self._dataset_name,
            },
        }
        self._accepted_episodes += 1
        self._enqueue((f"episode_{ep_idx:06d}", example))
        return ep_idx

    def discard_episode(self) -> None:
        """丢弃当前 episode 缓存（任务失败时调用），不消耗 episode 编号。"""
        self._steps = []

    def _enqueue(self, item: Any) -> None:
        """入队；后台构建线程已失败或已退出时立即报错而不是永久阻塞。

        使用带超时的 ``put`` 轮询构建线程状态：队列满且后台线程已挂（或被
        TFDS 提前结束、不再消费队列）时，无超时的 ``put`` 会让主线程永远等下去。
        """
        while True:
            if self._build_error is not None:
                raise RuntimeError(
                    f"[RLDS] 后台构建线程已失败，无法继续写入: {self._build_error}"
                ) from self._build_error
            thread = self._build_thread
            if thread is not None and not thread.is_alive():
                raise RuntimeError(
                    "[RLDS] 后台构建线程已退出但队列仍在等待消费，数据未写入"
                )
            try:
                self._queue.put(item, timeout=1.0)
                return
            except queue.Full:
                continue


# ---------------------------------------------------------------------------
# RldsDataStorage
# ---------------------------------------------------------------------------

class RldsDataStorage(AbstractDataStorage):
    """RLDS 格式数据存储中间类。

    继承 ``AbstractDataStorage``，委托 ``RobotProfile`` 的
    ``build_state`` / ``state_dim`` / ``state_names``。

    流程（每集）：
        1. 外部调用 ``configure_rlds`` 注入 env / cameras_conf / writer / task
        2. 每步 ``collection_data(obs, env, simulate_index=...)``：
           对每个相机提交 ``SingleFrameTask``（目标 sim_idx 相同），主相机
           ``on_frame`` 回调等待所有副相机 future，合并图像后 ``add_step``
        3. 任务成功 → ``save_data``：``flush_episode`` 入队，后台线程写 TFDS
        4. 任务失败 → ``clear_data``：``discard_episode`` + 重置状态

    action 采用 next-step 移位约定（``action[i] = command[i+1]``，command 为控制器
    命令），第一帧只缓存不提交，最后一帧无下一步命令可用、落盘时丢弃。
    """

    def __init__(
        self,
        dataset_path: str,
        robot_profile: RobotProfile,
    ):
        super().__init__(dataset_path=dataset_path, robot_profile=robot_profile)
        self._rlds_writer: RldsDatasetWriter | None = None
        self._rlds_env: OrcaGymLocalEnv | None = None
        self._rlds_task: str = "robot manipulation"
        self._rlds_cameras_conf: dict = {}
        self._rlds_primary_camera: str | None = None
        self._rlds_pending_futures: list[Future] = []
        self._reset_episode()

    # -- RobotProfile 委托 --

    def build_state(self, obs: dict) -> np.ndarray:
        """从 obs 组装 RLDS state 向量（委托给 profile）。"""
        return self._robot_profile.build_state(obs)

    @property
    def state_dim(self) -> int:
        """state 维度（委托给 profile）。"""
        return self._robot_profile.state_dim

    @property
    def state_names(self) -> list[str]:
        """state 列名（委托给 profile）。"""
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
        """当前集已缓存步数（先等待已提交的异步取帧任务完成）。"""
        self._wait_pending_frames()
        if self._rlds_writer is not None:
            return self._rlds_writer.episode_step_count
        return 0

    def get_collected_frame_count(self) -> int:
        """当前集已采集步数（从 writer 当前 episode 缓存实时计数）。"""
        return self.buffered_frame_count

    # -- 配置注入 --

    def configure_rlds(
        self,
        env: OrcaGymLocalEnv,
        cameras_conf: dict,
        writer: RldsDatasetWriter,
        task: str = "robot manipulation",
    ) -> None:
        """在 run() 开始前调用，注入 RLDS 相关依赖。

        Args:
            env: OrcaGym 环境（用于 ``get_recorder_manager``）。
            cameras_conf: 相机配置（与 ``setup_cameras`` 注入的一致）。只使用
                ``capture_*`` 开关为 True 的流，主相机取第一个 ``capture_rgb=True``
                的相机。
            writer: ``RldsDatasetWriter`` 实例。
            task: 任务描述字符串。

        Raises:
            ValueError: 没有任何相机开启 RGB 流。
        """
        self._rlds_env = env
        self._rlds_cameras_conf = dict(cameras_conf)
        self._rlds_writer = writer
        self._rlds_task = task
        self._rlds_primary_camera = _find_primary_rgb_camera(self._rlds_cameras_conf)[0]

    # -- 覆盖 AbstractDataStorage 的接口 --

    def collection_data(self, data: dict, env: OrcaGymLocalEnv, **kwargs) -> None:
        """提交 ``SingleFrameTask``，回调内合并多相机图像后 ``add_step``。

        Args:
            data: ``obs_callback`` 返回的观测字典。
            env: OrcaGym 环境。
            **kwargs: 必须含 ``simulate_index``（当前物理仿真步索引）和
                ``command_targets``（控制器命令快照）。
        """
        if self._rlds_writer is None or self._rlds_env is None or self._rlds_primary_camera is None:
            return
        simulate_index = kwargs.get("simulate_index")
        if simulate_index is None:
            return

        state_cur = self.build_state(data)
        action_cur = self.build_action(data, kwargs.get("command_targets"))
        # 帧配对契约：manager 在 env.step(k) 之后、render(k) 之前调用本方法，
        # 第 k 帧画面对应 state_k。一步 = (state_i, 帧_i, action=command_{i+1})，
        # 取帧必须用"上一步"的 simulate_index；用当前值会让图像领先 state 一帧。
        if self._rlds_prev_state is not None:
            self._submit_frame_task(
                self._rlds_prev_state, action_cur, self._rlds_prev_sim_idx
            )
        self._rlds_prev_state = state_cur
        self._rlds_prev_sim_idx = simulate_index

    def _submit_frame_task(
        self,
        state_prev: np.ndarray,
        action: np.ndarray,
        simulate_index: int,
    ) -> None:
        """对每个相机提交 SingleFrameTask，主相机回调等待所有副相机 future
        后合并图像并 ``add_step``。**非阻塞**。

        各 recorder 内部 save_worker FIFO 保证 ``DecodeTask`` 先于同帧的
        ``SingleFrameTask`` 执行，因此每个 future 的 result 就是该相机在该
        sim_idx 的解码帧。任一相机解码失败或形状不符，该帧被丢弃。
        """
        writer = self._rlds_writer
        assert writer is not None
        env = self._rlds_env
        assert env is not None
        primary_cam = self._rlds_primary_camera
        assert primary_cam is not None
        manager = env.get_recorder_manager()

        # 主相机 color 作为协调者，单独提交
        sub_tasks: list[tuple[str, str, str]] = []  # (env_cam, stream_kind, image_key)
        for env_cam, props in self._rlds_cameras_conf.items():
            for prop_key, (stream_kind, suffix) in _STREAM_BY_CAPTURE_PROP.items():
                if not props.get(prop_key, False):
                    continue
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
            """主相机回调：等待所有副 future，合并图像后 add_step。"""
            images: dict = {primary_cam: decoded_frame}
            for sub_cam, sub_kind, image_key in sub_tasks:
                try:
                    # 已知未修：这里没有超时。某路副相机流停止且录制器未排空任务时，
                    # future 永不完成，主回调阻塞，主线程随后卡在 save_data。
                    # 加 result(timeout) 只会把"永久挂"变成"每帧卡 N 秒"，真正的修复
                    # 需要在录制器侧提供熔断，与 LeRobot 存储器一并处理。
                    decoded = sub_futures[(sub_cam, sub_kind)].result()
                except Exception as e:
                    _logger.warning(
                        f"[RLDS] {sub_kind} future 异常 "
                        f"(cam={sub_cam}, sim_idx={simulate_index}): {e}，丢弃该帧"
                    )
                    return
                images[image_key] = decoded
            for key, img in images.items():
                if not isinstance(img, np.ndarray) or img.shape != writer.image_shape:
                    _logger.warning(
                        f"[RLDS] 图像 {key} 无效（shape="
                        f"{getattr(img, 'shape', None)}，期望 {writer.image_shape}），"
                        f"丢弃 sim_idx={simulate_index} 的帧"
                    )
                    return
            writer.add_step(state=state_prev, action=action, images=images)

        primary_task = SingleFrameTask(simulate_index=simulate_index, on_frame=on_frame)
        primary_future = manager.submit_task(primary_cam, primary_task, "color")
        self._rlds_pending_futures.append(primary_future)

    def save_data(self, env: OrcaGymLocalEnv | None = None, **kwargs) -> None:
        """任务成功：等待异步帧落地后 ``flush_episode`` 入队。

        Args:
            env: 保留参数，与基类签名一致（RLDS 不保存独立视频）。
            **kwargs: 保留（RLDS 不使用 task_info / scene_info）。
        """
        writer = self._rlds_writer
        if writer is None:
            return
        self._wait_pending_frames()
        num_steps = writer.episode_step_count
        if num_steps < 1:
            _logger.warning(f"[RLDS] 帧数不足（{num_steps}），丢弃本集")
            writer.discard_episode()
            self._reset_episode()
            return

        ep_idx = writer.flush_episode(task=self._rlds_task)
        _logger.info(f"[RLDS] Episode {ep_idx} 已入队（{num_steps} 步）")
        self._reset_episode()

    def clear_data(self) -> None:
        """任务失败：等待未完成任务落地，丢弃帧缓存，重置 episode 状态。"""
        self._wait_pending_frames()
        if self._rlds_writer is not None:
            self._rlds_writer.discard_episode()
        self._reset_episode()

    def _save_episode_videos(self, env: OrcaGymLocalEnv) -> dict:
        """RLDS 图像已写入数据集，不使用基类的视频保存。"""
        return {}

    def _reset_episode(self) -> None:
        """重置本集所有流式状态。"""
        self._rlds_prev_state: np.ndarray | None = None
        self._rlds_prev_sim_idx: int | None = None
        self._rlds_pending_futures: list[Future] = []

    def _wait_pending_frames(self) -> None:
        """等待所有已提交的主相机 SingleFrameTask 完成（副相机由主回调等待）。"""
        for fut in self._rlds_pending_futures:
            try:
                fut.result()
            except Exception as e:
                _logger.warning(f"[RLDS] SingleFrameTask 异常: {e}")
        self._rlds_pending_futures = []
