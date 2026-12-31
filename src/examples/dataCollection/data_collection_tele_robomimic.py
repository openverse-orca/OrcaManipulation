"""VR 遥操作采集 → Robomimic 风格 HDF5（单文件多集）。

与 data_collection_tele_rlds.py 的区别：
  - data_storage 换成 OpenLoongRobomimicStorage / Tiangong2RobomimicStorage
  - 数据集写成单个 HDF5：``<robomimic_out>/<hdf5_name>``，每集一个 ``data/demo_<N>``，
    robomimic 训练脚本可直接读取（``EnvType.ORCA_GYM_TYPE``）
  - ``actions`` = OSC 命令快照 ``/action/end/target_position`` +
    ``/action/end/target_orientation`` 沿末维展平拼接（双臂 14 维）
  - ``obs/`` = obs_callback 返回的全部 key 扁平化（``/`` 换 ``_``），
    外加每个 RGB 相机的 ``obs/<camera>_image`` (T, H, W, 3) uint8
  - 不存 MP4：视频帧解码后直接嵌入 HDF5（gzip 压缩）
  - 支持续采：再次运行向同一 HDF5 追加 ``demo_<N+1>``，obs key / 形状 / dtype /
    action 维度必须与 ``demo_0`` 一致，否则该集保存失败（主文件不受影响）

相机采集方式与 RLDS 版一致：
  - 相机走 OrcaGym 客户端 PyAV remux 录制（``setup_cameras`` 触发推流）
  - manager.save_video=False（不用 OrcaStudio 服务端录像）
  - 采集期间 collection_data() 只把数值行留在内存，没有任何文件 IO
  - 任务成功 save_data() 时才对本集区间 save_streaming，图像帧由后台保存线程
    解码后写入主 HDF5；未渲染的物理步复用上一帧图像

架构设计：
  使用 manager.run() + EpisodeLifecycleCallback 回调机制，与 data_collection_tele.py /
  data_collection_tele_rlds.py 保持一致的框架调用方式。Robomimic 特有的初始化和清理
  逻辑通过回调注入：

    on_run_start: setup_cameras 启动推流 → configure_robomimic 注入依赖
    on_episode_start: episode 计数
    on_episode_end: 成功集统计
        on_run_end: storage.close()（等待后台保存线程写完、打印汇总、释放文件锁）

相机命名映射：
  image key 为 ``<camera>_image``（cameras_conf 的 key + ``_image``）。
  例：``camera_head`` → ``obs/camera_head_image``。仅 ``capture_rgb=True`` 的相机入库。

数据落盘时机（重要）：
  采集期间不写任何文件。任务成功时 ``save_data`` 立即返回，图像在后台保存线程
  写入主文件（gzip 压缩 720p 每集约一分钟，不阻塞下一集采集）。进程崩溃 / kill -9
  只会丢失尚未写完的集，主文件中已保存的集不受影响；未写完的集保留在
  ``<robomimic_out>/.robomimic_pending_<pid>/demo_<N>/``（数值 + MP4 + meta.json）。
  失败集（或最短帧数不足的集）只清内存，主文件不变。

后续加载：
  from robomimic.utils.file_utils import get_env_metadata_from_dataset
  env_meta = get_env_metadata_from_dataset("<robomimic_out>/<hdf5_name>")

运行环境：需安装 orca_gym 26.6.x + h5py（不需要 robomimic）

用法：
  cd src/examples/dataCollection
  python data_collection_tele_robomimic.py \\
      --level tele \\
      --agent_name openloong \\
      --task_config example.yaml \\
      --robomimic_out /path/to/robomimic_out \\
      --hdf5_name demo.hdf5 \\
      --fps 20
"""
import argparse
import os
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
from dataStorage.robomimic_data_storage import RobomimicDataStorage
from devices.abstract_device import PicoJoystickDevice
from scene.scene_manager import SceneManager
from task.pick_place_task import PickPlaceTask

ENTRY_POINT = "envs.dataCollection.dataCollection_env:DataCollectionEnv"

base_dir = os.path.dirname(os.path.realpath(__file__))
log_dir = os.path.join(base_dir, "logs")

orca_logger = get_orca_logger(
    name="TeleRobomimic",
    log_file="data_collection_robomimic.log",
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


def _make_storage(agent_name: str, out_dir: str, hdf5_name: str, **kwargs):
    """根据 agent_name 创建对应的 Robomimic storage 实例。

    具体子类已分离到独立模块：
        - OpenLoongRobomimicStorage  → robomimic_openloong_storage.py
        - Tiangong2RobomimicStorage  → robomimic_tiangong_storage.py
    """
    if agent_name == "openloong":
        from dataStorage.robomimic_openloong_storage import OpenLoongRobomimicStorage
        return OpenLoongRobomimicStorage(dataset_path=out_dir, hdf5_path=hdf5_name, **kwargs)
    elif agent_name == "tiangong2":
        from dataStorage.robomimic_tiangong_storage import Tiangong2RobomimicStorage
        return Tiangong2RobomimicStorage(dataset_path=out_dir, hdf5_path=hdf5_name, **kwargs)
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


def _compression_arg(value: str) -> str | None:
    """argparse type：HDF5 压缩方式，``none`` 表示不压缩。"""
    table = {"gzip": "gzip", "lzf": "lzf", "none": None}
    key = value.strip().lower()
    if key not in table:
        raise argparse.ArgumentTypeError(f"image_compression 只支持 gzip / lzf / none，收到 {value!r}")
    return table[key]


class RobomimicEpisodeCallback:
    """Robomimic 采集的 episode 生命周期回调。

    通过 EpisodeLifecycleCallback 协议注入 DataCollectionManager，
    实现 Robomimic 特有的初始化和有序清理逻辑，无需修改 manager.run() 核心流程。

    生命周期调用顺序：
        on_run_start: setup_cameras 启动推流 → configure_robomimic 注入依赖
        on_episode_start: episode 计数
        on_episode_end:   成功集统计（save_data / clear_data 之前）
        on_run_end:       storage.close()（在 manager.run() 的 env.close() 之前执行）
    """

    def __init__(
        self,
        manager: DataCollectionManager,
        storage,
        cameras_conf: dict,
    ) -> None:
        self._manager = manager
        self._storage = storage
        self._cameras_conf = cameras_conf
        self._ep_idx = 0
        self._success_episodes = 0

    def on_run_start(self) -> None:
        """run() 主循环启动前：启动相机推流、配置 storage。"""
        self._storage.setup_cameras(self._manager.env, self._cameras_conf, show_viewer=False)
        self._storage.configure_robomimic(
            env=self._manager.env,
            cameras_conf=self._cameras_conf,
        )

    def on_episode_start(self) -> None:
        """每集开始前：计数。"""
        self._ep_idx += 1

    def on_episode_end(self, task_is_success: bool) -> None:
        """每集结束后：成功集统计（失败集会被 clear_data 丢弃，不入数据集）。"""
        if task_is_success:
            self._success_episodes += 1

    def on_run_end(self) -> None:
        """run() 结束时：关闭 storage，等待后台保存写完并释放文件锁（在 env.close() 之前）。

        图像压缩在后台进行，这里会阻塞直到队列中所有集写入主文件。

        异常安全：无论采集过程中是否抛异常（包括 KeyboardInterrupt），
        ``manager.run()`` 的 ``finally`` 块都会调用本方法。
        """
        try:
            self._storage.close()
        except Exception as e:
            orca_logger.error(f"[Robomimic] storage 清理异常: {e}")
        finally:
            orca_logger.info(
                f"采集结束，Robomimic HDF5: {self._storage.hdf5_absolute_path}  "
                f"已有 {self._storage.num_demos} 集  成功集 {self._success_episodes} 集"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VR 遥操作采集 → Robomimic 风格 HDF5（单文件多集）"
    )
    parser.add_argument(
        "--level", required=True,
        help="关卡标识，仅用于日志归档，不实际切换 OrcaStudio 场景"
    )
    parser.add_argument(
        "--agent_name", required=True, choices=["openloong", "tiangong2"],
        help="机器人型号"
    )
    parser.add_argument("--task_config", required=True, help="场景配置 YAML 文件名")
    parser.add_argument(
        "--robomimic_out", required=True,
        help="Robomimic HDF5 输出根目录，主文件为 <robomimic_out>/<hdf5_name>"
    )
    parser.add_argument(
        "--hdf5_name", default="demo.hdf5",
        help="主 HDF5 文件名（相对 robomimic_out，可含子目录，默认 demo.hdf5）；"
             "文件已存在时向其追加新 demo"
    )
    parser.add_argument(
        "--image_compression", type=_compression_arg, default="gzip",
        help="HDF5 图像压缩：gzip（默认，体积小）/ lzf（更快）/ none"
    )
    parser.add_argument(
        "--env_name", default="DataCollection",
        help="写入 data.attrs['env_args'] 的 env_name（默认 DataCollection）"
    )
    parser.add_argument("--fps", type=int, default=50, help="采集帧率，默认 50")
    parser.add_argument("--orcagym_addr", default="localhost:50051")
    parser.add_argument(
        "--cameras", default="head,wrist_l,wrist_r",
        help="启用的相机列表（逗号分隔，可选 head/wrist_l/wrist_r），默认三路全开。"
             "720p RGB 原始约 2.8 MB/帧，磁盘紧张时可只留 head，例如 --cameras head",
    )
    args = parser.parse_args()

    agent_conf = _load_agent_conf(args.agent_name)
    robomimic_out = os.path.abspath(os.path.expanduser(args.robomimic_out))

    cameras_conf_all = getattr(agent_conf, "cameras_conf", None)
    if not cameras_conf_all:
        orca_logger.error(
            f"agent_conf '{args.agent_name}' 缺少 cameras_conf 属性，无法启动 Robomimic 采集"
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

    # 提前创建输出根目录：路径不可写时在连接仿真器 / VR 之前就报错
    os.makedirs(robomimic_out, exist_ok=True)

    # ── 关节初值 ──────────────────────────────────────────────────────
    default_joint_values: dict = {}
    for jn, v in zip(agent_conf.l_arm["joint_names"], agent_conf.l_arm["neutral_joint_values"]):
        default_joint_values[jn] = v
    for jn, v in zip(agent_conf.r_arm["joint_names"], agent_conf.r_arm["neutral_joint_values"]):
        default_joint_values[jn] = v

    # ── storage ──────────────────────────────────────────────────────
    try:
        storage = _make_storage(
            args.agent_name,
            out_dir=robomimic_out,
            hdf5_name=args.hdf5_name,
            image_compression=args.image_compression,
            env_args=RobomimicDataStorage.default_env_args(args.env_name),
        )
    except ValueError as e:
        orca_logger.error(f"Robomimic storage 创建失败，退出: {e}")
        return

    # ── VR 设备 ───────────────────────────────────────────────────────
    print("=" * 60, flush=True)
    print("  Robomimic 数采启动中...", flush=True)
    print(f"  机器人: {args.agent_name}  场景: {args.level}", flush=True)
    print(f"  相机: {list(cameras_conf.keys())}", flush=True)
    print(f"  主文件: {storage.hdf5_absolute_path}  压缩: {args.image_compression}", flush=True)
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
    # 图像在 save_data 时从视频流取帧写入 HDF5，不用 env.begin_save_video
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
        storage.close()
        return
    except Exception as e:
        orca_logger.error(f"初始化失败: {e}\n{traceback.format_exc()}")
        storage.close()
        return

    # fail-fast：manager 对 on_run_start 的异常只记 WARNING、不中断主循环。
    # 把相机校验与文件锁获取放在进入主循环之前，任何失败都直接退出，
    # 避免"正常采集却一帧不存"。
    try:
        storage.configure_robomimic(env=env, cameras_conf=cameras_conf)
    except (ValueError, RuntimeError) as e:
        orca_logger.error(f"Robomimic storage 配置失败，退出: {e}")
        storage.close()
        return

    # ── 打印 schema ─────────────────────────────────────────────────
    print("-" * 60, flush=True)
    print("  Robomimic HDF5 schema", flush=True)
    print(f"    data.attrs['env_args'] = {storage.default_env_args(args.env_name)}", flush=True)
    print(f"    data/demo_<N>/actions        ({', '.join(storage.DEFAULT_ACTION_KEYS)} 展平拼接)", flush=True)
    print("    data/demo_<N>/obs/<obs_key>  obs_callback 的 key，'/' 换 '_'", flush=True)
    print(f"    data/demo_<N>/obs/<camera>_image  {storage.image_keys}", flush=True)
    print(f"    主文件已有 {storage.num_demos} 集，新集将从 demo_{storage.num_demos} 开始", flush=True)
    print("-" * 60, flush=True)

    # ── 创建 Robomimic 回调 ─────────────────────────────────────────
    robomimic_callback = RobomimicEpisodeCallback(
        manager=manager,
        storage=storage,
        cameras_conf=cameras_conf,
    )
    manager.register_episode_callback(robomimic_callback)
    manager.render_fps = args.fps

    orca_logger.info(
        f"开始采集，Robomimic HDF5: {storage.hdf5_absolute_path}  "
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
