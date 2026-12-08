import argparse
import os
import sys
import time
import traceback


project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    
sys.path.append(os.path.join("/home/orca/Projects", "OrcaGym"))


from scene.scene_manager import SceneManager
from scene.scene_config_util import create_task, load_scene_config, should_use_empty_task
from devices.abstract_device import PicoJoystickDevice
from orca_gym.devices.pico_joytsick import PicoJoystick, PicoJoystickKey
from orca_gym.environment.orca_gym_local_env import OrcaGymLocalEnv
from orca_gym.log.orca_log import get_orca_logger, OrcaLog
import numpy as np
from dataCollectionManager.data_collection_manager import DataCollectionManager
from controllers import controllers
ENTRY_POINT = "envs.dataCollection.dataCollection_env:DataCollectionEnv"

base_dir = os.path.dirname(os.path.realpath(__file__))
log_dir = os.path.join(base_dir, "logs")
log_file = "data_collection.log"

orca_logger = get_orca_logger(name="DataCollection", 
                              log_file=log_file, 
                              max_bytes=10*1024*1024, 
                              backup_count=5, 
                              console_level="INFO", 
                              file_level="INFO",
                              log_dir=log_dir,
                              use_colors=True,
                              force_reinit=True)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=str, required=True, help="场景的名称")
    parser.add_argument("--agent_name", type=str, required=True, choices=["openloong", "tiangong2"], help="机器人型号")
    parser.add_argument(
        "--task_config",
        type=str,
        default=None,
        help="场景/任务 YAML（相对本目录）；省略或空字符串表示不加载配置，仅遥操采集（EmptyTask）",
    )
    parser.add_argument(
        "--mjc-agent-prefix",
        type=str,
        default=None,
        help="MuJoCo agent_names 前缀（robot_name_space 时与预制体名一致，如 openloong_gripper_2f85_fix_base_usda）",
    )

    args = parser.parse_args()

    level = args.level
    agent_name = args.agent_name
    task_config = (args.task_config or "").strip() or None
    mjc_prefix = (args.mjc_agent_prefix or "").strip() or None
    if mjc_prefix is None and level == "test20260508" and agent_name == "openloong":
        mjc_prefix = "openloong_gripper_2f85_fix_base_usda"
        orca_logger.info(f"Auto mjc-agent-prefix for test20260508: {mjc_prefix}")

    orca_logger.info(f"log file: {log_file}")
    orca_logger.info(f"log dir: {log_dir}")

    orcagym_addr = "localhost:50051"
    env_name = "DataCollection"
    env_index = 0
    default_joint_values = {}

    if agent_name == "openloong":
        from conf import openloong_conf as agent_conf
        from dataStorage.openloong_data_storage import OpenLoongDataStorage
        data_storage = OpenLoongDataStorage(dataset_path=os.path.join(base_dir, "dataset", agent_name, level), hdf5_path="record/proprio_stats.hdf5")
    elif agent_name == "tiangong2":
        from conf import tiangong2_conf as agent_conf
        from dataStorage.tiangong_data_storage import Tiangong2DataStorage
        data_storage = Tiangong2DataStorage(dataset_path=os.path.join(base_dir, "dataset", agent_name, level), hdf5_path="record/proprio_stats.hdf5")
    else:
        raise ValueError(f"Invalid agent name: {agent_name}")

    for joint_name, value in zip(agent_conf.l_arm["joint_names"], agent_conf.l_arm["neutral_joint_values"]):
        default_joint_values[joint_name] = value
    for joint_name, value in zip(agent_conf.r_arm["joint_names"], agent_conf.r_arm["neutral_joint_values"]):
        default_joint_values[joint_name] = value
    
    orca_logger.info("Creating device")
    pico_joystick_device = PicoJoystickDevice(PicoJoystick())

    orca_logger.info("Creating scene manager")
    config = load_scene_config(base_dir, task_config)
    scene_manager = SceneManager(orcagym_addr, config=config)

    try:
        script_name = os.path.basename(sys.argv[0]) if sys.argv else os.path.basename(__file__)
        scene_manager.show_ui_message(1, "开始仿真程序，请按左右遥杆进行操作 ", "0xffff00", showtime=10)

        scene_manager.get_scene_data(script_name, "beginscene")

        orca_logger.info("Creating data storage")
        data_storage.set_video_path("video")
        # 视频按固定 30 FPS 写 PTS（与 render_fps 一致）；None 则按实际时间戳写
        data_storage.video_fps = 30

        orca_logger.info("Creating data collection manager")
        data_collection_manager = DataCollectionManager(
            agent_name=agent_name,
            env_name=env_name,
            entry_point=ENTRY_POINT,
            default_joint_values=default_joint_values,
            obs_callback=data_storage.obs_callback,
            env_index=env_index,
            device=pico_joystick_device,
            scene_manager=scene_manager,
            data_storage=data_storage,
            frame_skip=20,
            time_step=0.001,
            mjc_agent_prefix=mjc_prefix,
        )
        env = data_collection_manager.env
        env.reset()
        data_collection_manager.render_fps = 30

        cameras_conf = getattr(agent_conf, "cameras_conf", None)
        if cameras_conf:
            orca_logger.info("Setting up cameras (client PyAV remux)")
            data_storage.setup_cameras(env, cameras_conf, show_viewer=True)
        else:
            orca_logger.warning(f"agent_conf '{agent_name}' 缺少 cameras_conf，跳过相机配置（视频不会保存）")

        orca_logger.info("Disabling position controller")
        data_collection_manager.set_disable_actuator_group([agent_conf.positions_group])

        orca_logger.info("Creating left gripper controller")
        controllers.add_gripper_2f85_pico_controller(data_collection_manager, env, agent_conf.gripper_l, agent_conf.base_body, pico_joystick_device, [PicoJoystickKey.X, PicoJoystickKey.Y, PicoJoystickKey.L_TRIGGER])

        orca_logger.info("Creating right gripper controller")
        controllers.add_gripper_2f85_pico_controller(data_collection_manager, env, agent_conf.gripper_r, agent_conf.base_body, pico_joystick_device, [PicoJoystickKey.A, PicoJoystickKey.B, PicoJoystickKey.R_TRIGGER])

        orca_logger.info("Creating left arm controller")
        controllers.add_arm_osc_pico_controller(data_collection_manager, env, agent_conf.l_arm, agent_conf.base_body, pico_joystick_device, PicoJoystickKey.L_TRANSFORM)

        orca_logger.info("Creating right arm controller")
        controllers.add_arm_osc_pico_controller(data_collection_manager, env, agent_conf.r_arm, agent_conf.base_body, pico_joystick_device, PicoJoystickKey.R_TRANSFORM)

        # /action/end/target_* 命令字段由 manager 在 run_controllers 后自动采集落盘，
        # 此处无需（也不再）向 data_storage 注入控制器引用
        if should_use_empty_task(config, task_config):
            orca_logger.info("Collect-only mode: using EmptyTask (no success check).")
        else:
            orca_logger.info("Creating pick place task")
        data_collection_manager.set_task(create_task(env, config, task_config))
        controllers.add_task_status_pico_controller(data_collection_manager, env, pico_joystick_device, agent_conf.base_body)

        data_collection_manager.save_video = True

        data_collection_manager.run()
    finally:
        # os._exit 会绕过一切清理钩子，退出前尽力清场；残留会留在常驻引擎进程
        # 并跨会话累积（下次进入由 spawn_scene 的残留清场兜底）
        try:
            scene_manager.cleanup_spawned()
        except Exception as e:
            orca_logger.warning(f"Scene cleanup on exit failed: {e}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        orca_logger.info("KeyboardInterrupt, End")
    except Exception as e:
        orca_logger.error(f"Unexpected error: {e}\n{traceback.format_exc()}")
    finally:
        orca_logger.info("Exiting program")
        os._exit(0)
