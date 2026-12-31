"""VR 遥操作采集 → RLDS / TFDS 格式（TFRecord）。

与 data_collection_tele_lerobot.py 的区别：
  - data_storage 换成 OpenLoongRldsStorage / Tiangong2RldsStorage
  - 数据集写成 RLDS（TFDS）：每个 example 是一个 episode，``steps`` 内含
    ``observation.state`` (float32)、各相机图像 (uint8)、``action``、
    ``language_instruction``、``is_first / is_last / is_terminal``
  - action 采用 next-step 移位约定：``action[i] = state[i+1]``，
    最后一帧没有 next-state 可作 action，落盘时丢弃
  - 不支持断点续采：TFDS 只能一次性 ``download_and_prepare``，不能向已有
    数据集追加（同名数据集已存在时 ``RldsDatasetWriter.create`` 抛 FileExistsError）

相机采集方式与 LeRobot 版一致：
  - 相机走 OrcaGym 客户端 PyAV remux 录制（``setup_cameras`` 触发推流）
  - manager.save_video=False（不用 OrcaStudio 服务端录像）
  - collection_data() 流式取帧：对每个相机提交 ``SingleFrameTask``，主相机
    ``on_frame`` 回调等待所有副相机 future，合并多相机图像后直接 ``add_step``
  - 每集结束 ``save_data`` → ``flush_episode`` 把 episode 入队，后台线程
    ``rlds-tfds-builder`` 消费队列并写 TFDS（``max_pending_episodes`` 控制队列
    上限，队列满时阻塞主线程形成背压）

架构设计：
  使用 manager.run() + EpisodeLifecycleCallback 回调机制，与 data_collection_tele.py /
  data_collection_tele_lerobot.py 保持一致的框架调用方式。RLDS 特有的初始化和清理
  逻辑通过回调注入：

    on_run_start: setup_cameras 启动推流 → configure_rlds 注入依赖 → writer.start()
    on_episode_start: episode 计数
    on_episode_end: 帧数统计
    on_run_end: writer.close()（阻塞等待后台 TFDS 构建完成；在 env.close() 之前执行）

相机命名映射：
  image key 直接使用 env 相机名（cameras_conf 的 key）。
  例：``camera_head`` → ``observation.camera_head``；
  深度 / 法向 / 物体颜色流分别加 ``_depth`` / ``_normal`` / ``_object_color`` 后缀。

数据落盘时机（重要）：
  构建在后台线程进行，采集期间 episode 只是进入内存队列，由后台线程做
  ``download_and_prepare``：先在内存缓冲、超过 1GB 溢写到 incomplete 目录的临时
  bucket 文件，直到 ``writer.close()`` 才重排成最终 TFRecord shard 并写
  ``dataset_info.json`` / ``features.json``。
  因此数据只有在脚本正常结束（``on_run_end`` 中 ``close()`` 返回）后才完整：
    - 第一次 Ctrl+C：manager 优雅退出 → ``close()`` 阻塞直到构建完成（可能耗时
      数分钟，请耐心等待；收尾期间的中断信号会被忽略）
    - 收尾开始之前进程崩溃 / kill -9：后台线程随进程消亡，
      incomplete 目录中的数据全部丢失，不会生成可加载的数据集

数据集位置：``<rlds_out>/<dataset_name>/1.0.0/<hash>/``（脚本结束日志会打印
实际的 ``writer.data_dir``）。

后续加载：
  import tensorflow_datasets as tfds

  # 方式一：按目录加载（路径取自脚本结束日志打印的 data_dir）
  builder = tfds.builder_from_directory("<rlds_out>/<dataset_name>/1.0.0/<hash>/")
  ds = builder.as_dataset(split="train")

  # 方式二：按名字加载（TFDS 会在 data_dir 下查找未注册的同名数据集）
  ds = tfds.load("<dataset_name>", data_dir="<rlds_out>", split="train")

退出清理顺序（由 on_run_end 回调保证，在 manager.run() 的 env.close() 之前执行）：
    writer.close()  → 入队结束哨兵 → join 后台构建线程 → TFDS 数据集落盘
    env.close()     → manager.run() finally 执行（关闭 viewer + 录制器 + gRPC）

运行环境：需安装 orca_gym 26.6.x + tensorflow(-cpu) + tensorflow-datasets

用法：
  cd src/examples/dataCollection
  python data_collection_tele_rlds.py \\
      --level tele \\
      --agent_name openloong \\
      --task_config example.yaml \\
      --rlds_out /path/to/tfds_root \\
      --dataset_name orca_manipulation \\
      --fps 20
"""
import argparse
import os
import re
import sys
import time
import traceback

# conda run / 管道环境下 stdout/stderr 默认全缓冲，导致终端长时间看不到日志。
# 在脚本最早处强制行缓冲，确保每行输出立即刷到终端。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

sys.path.append(os.path.join("/home/orca/Projects", "OrcaGym"))

import numpy as np
from orca_gym.devices.pico_joytsick import PicoJoystick, PicoJoystickKey
from orca_gym.log.orca_log import OrcaLog, get_orca_logger
from yaml import Loader, load

from controllers import controllers
from dataCollectionManager.data_collection_manager import DataCollectionManager
from dataStorage.rlds_data_storage import RldsDatasetWriter
from devices.abstract_device import PicoJoystickDevice
from scene.scene_manager import SceneManager
from task.pick_place_task import PickPlaceTask

ENTRY_POINT = "envs.dataCollection.dataCollection_env:DataCollectionEnv"

base_dir = os.path.dirname(os.path.realpath(__file__))
log_dir = os.path.join(base_dir, "logs")

orca_logger = get_orca_logger(
    name="TeleRlds",
    log_file="data_collection_rlds.log",
    max_bytes=10 * 1024 * 1024,
    backup_count=5,
    console_level="INFO",
    file_level="INFO",
    log_dir=log_dir,
    use_colors=True,
    force_reinit=True,
)


def _load_agent_conf(agent_name: str):
    """根据 agent_name 加载对应的机器人配置。"""
    if agent_name == "openloong":
        from conf import openloong_conf
        return openloong_conf
    elif agent_name == "tiangong2":
        from conf import tiangong2_conf
        return tiangong2_conf
    raise ValueError(f"不支持的 agent_name: {agent_name!r}（支持 openloong / tiangong2）")


def _make_storage(agent_name: str, scratch_dir: str):
    """根据 agent_name 创建对应的 RLDS storage 实例。

    具体子类已分离到独立模块：
        - OpenLoongRldsStorage  → rlds_openloong_storage.py
        - Tiangong2RldsStorage  → rlds_tiangong_storage.py

    ``scratch_dir`` 仅用于满足 AbstractDataStorage 的 ``dataset_path`` 要求
    （构造时会创建该目录）；RLDS 图像直接进 TFDS，不在 scratch 下落盘。
    """
    if agent_name == "openloong":
        from dataStorage.rlds_openloong_storage import OpenLoongRldsStorage
        return OpenLoongRldsStorage(dataset_path=scratch_dir)
    elif agent_name == "tiangong2":
        from dataStorage.rlds_tiangong_storage import Tiangong2RldsStorage
        return Tiangong2RldsStorage(dataset_path=scratch_dir)
    raise ValueError(f"不支持的 agent_name: {agent_name!r}")


def _filter_cameras_by_name(cameras_conf: dict, enabled: set[str] | None = None) -> dict:
    """按相机短名过滤 cameras_conf。

    ``enabled`` 中的短名（如 ``"head"``）匹配 ``camera_head``；
    也接受完整名（如 ``"camera_head"``）。为 None 时返回全部。
    """
    if enabled is None:
        return dict(cameras_conf)
    result: dict = {}
    for env_cam, props in cameras_conf.items():
        short = env_cam[len("camera_"):] if env_cam.startswith("camera_") else env_cam
        if short in enabled or env_cam in enabled:
            result[env_cam] = props
    return result


def _dataset_name_arg(value: str) -> str:
    """argparse type：数据集名只允许小写字母 / 数字 / 下划线。

    与 ``RldsDatasetWriter.create`` 的校验一致；在 CLI 提前拦截，避免
    ``on_run_start`` 中的异常只被 manager 记成 WARNING 后进入空采。
    """
    if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
        raise argparse.ArgumentTypeError(
            f"dataset_name {value!r} 非法：只允许小写字母、数字和下划线"
        )
    return value


def _positive_int(value: str) -> int:
    """argparse type：必须 >= 1 的整数（与 writer 的 max_pending_episodes 约束一致）。"""
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"必须 >= 1 的整数，收到 {value!r}")
    return n


class RldsEpisodeCallback:
    """RLDS 采集的 episode 生命周期回调。

    通过 EpisodeLifecycleCallback 协议注入 DataCollectionManager，
    实现 RLDS 特有的初始化和有序清理逻辑，无需修改 manager.run() 核心流程。

    生命周期调用顺序：
        on_run_start:  setup_cameras 启动推流 → configure_rlds 注入依赖 →
                       writer.start()（writer 已在 main() 中创建）
        on_episode_start: episode 计数
        on_episode_end:   帧数统计
        on_run_end:       writer.close()（在 manager.run() 的 env.close() 之前执行）
    """

    def __init__(
        self,
        manager: DataCollectionManager,
        storage,
        cameras_conf: dict,
        task: str,
        writer: RldsDatasetWriter,
    ) -> None:
        self._manager = manager
        self._storage = storage
        self._cameras_conf = cameras_conf
        self._task = task
        # writer 在 main() 中、进入主循环之前创建：创建失败直接退出
        self._writer = writer
        self._ep_idx = 0
        self._success_episodes = 0
        self._total_frames = 0

    def on_run_start(self) -> None:
        """run() 主循环启动前：启动相机推流、配置 storage、启动后台构建。

        writer 已在 main() 中创建；``setup_cameras`` 失败时 ``writer.start()``
        不会被调用，``on_run_end`` 里的 ``close()`` 是空操作。
        """
        self._storage.setup_cameras(self._manager.env, self._cameras_conf, show_viewer=False)
        self._storage.configure_rlds(
            env=self._manager.env,
            cameras_conf=self._cameras_conf,
            writer=self._writer,
            task=self._task,
        )
        self._writer.start()

    def on_episode_start(self) -> None:
        """每集开始前：计数。"""
        self._ep_idx += 1

    def on_episode_end(self, task_is_success: bool) -> None:
        """每集结束后：帧数统计（在 save_data/clear_data 清空缓冲区之前读取）。

        仅累计任务成功集的帧数（失败集会被 clear_data 丢弃，不入数据集）。
        """
        _ep_frames = self._storage.buffered_frame_count
        orca_logger.info(f"[EP {self._ep_idx}] 捕获 {_ep_frames} 帧")
        if task_is_success:
            self._success_episodes += 1
            self._total_frames += _ep_frames

    def on_run_end(self) -> None:
        """run() 结束时：关闭 writer，阻塞等待后台 TFDS 构建完成（在 env.close() 之前）。

        异常安全：无论采集过程中是否抛异常（包括 KeyboardInterrupt），
        ``manager.run()`` 的 ``finally`` 块都会调用本方法。

        注意：``close()`` 可能阻塞数分钟（TFDS 重排 shard）。收尾期间的中断
        信号会被 ``close()`` 忽略，确保已采集的数据完整落盘。
        """
        try:
            self._writer.close()
        except Exception as e:
            orca_logger.error(f"[RLDS] writer 清理异常: {e}")
        finally:
            orca_logger.info(
                f"采集结束，RLDS 数据集目录: {self._writer.data_dir}  "
                f"TFDS 写出 {self._writer.num_written_episodes} 集  "
                f"成功集 {self._success_episodes} 集 / 采集 {self._total_frames} 帧  "
                f"（体积超限跳过 {self._writer.num_skipped_episodes} 集）"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VR 遥操作采集 → RLDS / TFDS 格式（TFRecord）"
    )
    parser.add_argument(
        "--level", required=True,
        help="关卡标识，仅用于 scratch 暂存目录命名与日志归档，不实际切换 OrcaStudio 场景"
    )
    parser.add_argument(
        "--agent_name", required=True, choices=["openloong", "tiangong2"],
        help="机器人型号"
    )
    parser.add_argument("--task_config", required=True, help="场景配置 YAML 文件名")
    parser.add_argument(
        "--rlds_out", required=True,
        help="TFDS 数据集根目录，数据集写到 <rlds_out>/<dataset_name>/1.0.0/<hash>/"
    )
    parser.add_argument(
        "--dataset_name", type=_dataset_name_arg, default="orca_manipulation",
        help="数据集名，只允许小写字母 / 数字 / 下划线（默认 orca_manipulation）；"
             "同名数据集已存在时会报错（TFDS 不支持追加）"
    )
    parser.add_argument(
        "--task", default="robot arm manipulation",
        help="任务语言描述（写入每步的 language_instruction）"
    )
    parser.add_argument("--fps", type=int, default=30, help="采集帧率，默认 30")
    parser.add_argument(
        "--image_encoding", choices=["png", "jpeg"], default="png",
        help="数据集内图像编码：png 无损、jpeg 更快更小但有损（默认 png）"
    )
    parser.add_argument(
        "--max_pending_episodes", type=_positive_int, default=1,
        help="等待后台构建的 episode 上限，超过后 flush_episode 阻塞主线程；"
             "每个待处理 episode 占用其原始图像大小的内存（默认 1）"
    )
    parser.add_argument("--orcagym_addr", default="localhost:50051")
    parser.add_argument(
        "--cameras", default="head,wrist_l,wrist_r",
        help="启用的相机列表（逗号分隔，可选 head/wrist_l/wrist_r），默认三路全开。"
             "显存不足时可只留 head 减轻 GPU 压力，例如 --cameras head",
    )
    args = parser.parse_args()

    agent_conf = _load_agent_conf(args.agent_name)
    rlds_out = os.path.abspath(os.path.expanduser(args.rlds_out))

    cameras_conf_all = getattr(agent_conf, "cameras_conf", None)
    if not cameras_conf_all:
        orca_logger.error(
            f"agent_conf '{args.agent_name}' 缺少 cameras_conf 属性，无法启动 RLDS 采集"
        )
        return

    _enabled = {k.strip() for k in args.cameras.split(",") if k.strip()}
    cameras_conf = _filter_cameras_by_name(cameras_conf_all, enabled=_enabled)
    if not cameras_conf:
        orca_logger.error(
            f"--cameras '{args.cameras}' 未匹配到任何有效相机（cameras_conf keys="
            f"{list(cameras_conf_all.keys())}），退出"
        )
        return

    # 提前创建数据集根目录：路径不可写时在连接仿真器 / VR 之前就报错
    os.makedirs(rlds_out, exist_ok=True)

    # ── 关节初值 ──────────────────────────────────────────────────────
    default_joint_values: dict = {}
    for jn, v in zip(agent_conf.l_arm["joint_names"], agent_conf.l_arm["neutral_joint_values"]):
        default_joint_values[jn] = v
    for jn, v in zip(agent_conf.r_arm["joint_names"], agent_conf.r_arm["neutral_joint_values"]):
        default_joint_values[jn] = v

    # ── VR 设备 ───────────────────────────────────────────────────────
    print("=" * 60, flush=True)
    print("  RLDS 数采启动中...", flush=True)
    print(f"  机器人: {args.agent_name}  场景: {args.level}", flush=True)
    print(f"  相机: {list(cameras_conf.keys())}", flush=True)
    print(f"  数据集: {args.dataset_name}  输出目录: {rlds_out}", flush=True)
    print("  等待 Pico 连接（请确认 Pico 端 OrcaLab App 已启动）...", flush=True)
    print("=" * 60, flush=True)
    orca_logger.info("Creating VR device")
    pico_device = PicoJoystickDevice(PicoJoystick())

    # ── 场景管理 ──────────────────────────────────────────────────────
    print("[场景] 正在连接 OrcaStudio，加载场景配置...", flush=True)
    orca_logger.info("Creating scene manager")
    with open(os.path.join(base_dir, args.task_config), "r", encoding="utf-8") as f:
        scene_config = load(f, Loader=Loader)
    scene_manager = SceneManager(args.orcagym_addr, config=scene_config)

    script_name = os.path.basename(sys.argv[0]) if sys.argv else os.path.basename(__file__)
    scene_manager.show_ui_message(
        1, "开始仿真程序，请按左右遥杆进行操作 ", "0xffff00", showtime=10
    )
    scene_manager.get_scene_data(script_name, "beginscene")

    # ── storage ──────────────────────────────────────────────────────
    # scratch 目录仅满足 AbstractDataStorage(dataset_path=...) 的要求，RLDS 不在其中落盘
    scratch_dir = os.path.join(base_dir, "_rlds_scratch", args.agent_name, args.level)
    storage = _make_storage(args.agent_name, scratch_dir)

    # OrcaStudio 的 beginscene 是异步的：env.__init__ 时机器人可能尚未 spawn
    # （nu=0，模型里只有场景物件）。用包装函数在 nu=0 时返回正确形状的占位零向量，
    # 保证 DataCollectionEnv._set_obs_space 能顺利构建观测空间；
    # init_env() 重载含机器人模型后，后续调用自动委托给 storage.obs_callback。
    def _obs_callback_safe(env):
        if env.model.nu == 0:
            _n_motor = (
                len(agent_conf.gripper_l["actuator_names"])
                + len(agent_conf.gripper_r["actuator_names"])
            )
            return {
                "/action/end/position": np.zeros((2, 3), dtype=np.float32),
                "/action/end/orientation": np.zeros((2, 4), dtype=np.float32),
                "/action/effector/motor": np.zeros(_n_motor, dtype=np.float32),
            }
        return storage.obs_callback(env)

    # ── DataCollectionManager ────────────────────────────────────────
    print("[场景] 正在初始化仿真环境（等待机器人 spawn）...", flush=True)
    orca_logger.info("Creating DataCollectionManager")
    manager = DataCollectionManager(
        agent_name=args.agent_name,
        env_name="DataCollection",
        entry_point=ENTRY_POINT,
        default_joint_values={},
        obs_callback=_obs_callback_safe,
        env_index=0,
        device=pico_device,
        scene_manager=scene_manager,
        data_storage=storage,
        frame_skip=20,
        orcagym_addr=args.orcagym_addr,
    )
    env = manager.env
    # 图像直接写入 RLDS example（每步一帧），不用 env.begin_save_video
    manager.save_video = False

    # ── 场景就绪后初始化控制器 ────────────────────────────────────────
    try:
        env.reset()
        time.sleep(0.1)
        # ── 补设真实关节初值（机器人已 spawn，关节存在）─────────
        env.set_default_joint_values(default_joint_values)

        # ── 控制器 ─────────────────────────────────────────────
        orca_logger.info("Disabling position actuator group")
        manager.set_disable_actuator_group([agent_conf.positions_group])

        orca_logger.info("Adding gripper controllers")
        controllers.add_gripper_2f85_pico_controller(
            manager, env, agent_conf.gripper_l, agent_conf.base_body,
            pico_device,
            [PicoJoystickKey.X, PicoJoystickKey.Y, PicoJoystickKey.L_TRIGGER],
        )
        controllers.add_gripper_2f85_pico_controller(
            manager, env, agent_conf.gripper_r, agent_conf.base_body,
            pico_device,
            [PicoJoystickKey.A, PicoJoystickKey.B, PicoJoystickKey.R_TRIGGER],
        )

        orca_logger.info("Adding arm controllers")
        controllers.add_arm_osc_pico_controller(
            manager, env, agent_conf.l_arm, agent_conf.base_body,
            pico_device, PicoJoystickKey.L_TRANSFORM,
        )
        controllers.add_arm_osc_pico_controller(
            manager, env, agent_conf.r_arm, agent_conf.base_body,
            pico_device, PicoJoystickKey.R_TRANSFORM,
        )

        orca_logger.info("Adding task status controller")
        manager.set_task(PickPlaceTask(env))
        controllers.add_task_status_pico_controller(
            manager, env, pico_device, agent_conf.base_body
        )
    except KeyboardInterrupt:
        orca_logger.info("初始化阶段收到 Ctrl+C，退出")
        return
    except Exception as e:
        orca_logger.error(f"初始化失败: {e}\n{traceback.format_exc()}")
        return

    # fail-fast：manager 对 on_run_start 的异常只记 WARNING、不中断主循环。
    # writer 的创建（含 tensorflow 导入、数据集是否已存在、相机配置校验）放在
    # 进入主循环之前，任何失败都直接退出，避免"正常采集却一帧不存"。
    try:
        writer = RldsDatasetWriter.create(
            data_dir=rlds_out,
            dataset_name=args.dataset_name,
            cameras_conf=cameras_conf,
            state_dim=storage.state_dim,
            state_names=storage.state_names,
            action_dim=storage.action_dim,
            action_names=storage.action_names,
            max_pending_episodes=args.max_pending_episodes,
            image_encoding=args.image_encoding,
        )
    except (ImportError, ValueError, FileExistsError) as e:
        orca_logger.error(f"RLDS writer 创建失败，退出: {e}")
        return

    # ── 创建 RLDS 回调 ──────────────────────────────────────────────
    rlds_callback = RldsEpisodeCallback(
        manager=manager,
        storage=storage,
        cameras_conf=cameras_conf,
        task=args.task,
        writer=writer,
    )
    manager.register_episode_callback(rlds_callback)
    manager.render_fps = args.fps

    orca_logger.info(
        f"开始采集，RLDS 输出: {rlds_out}  数据集: {args.dataset_name}  "
        f"相机: {list(cameras_conf.keys())}  {args.fps}fps"
    )
    manager.run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        orca_logger.info("KeyboardInterrupt, End")
    except Exception as e:
        OrcaLog.get_instance().error(f"Unexpected error: {e}\n{traceback.format_exc()}")
    finally:
        orca_logger.info("Exiting program")
        os._exit(0)
