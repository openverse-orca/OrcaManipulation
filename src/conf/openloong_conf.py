l_arm = {
    "joint_names": ["J_arm_l_01", "J_arm_l_02", "J_arm_l_03", "J_arm_l_04", "J_arm_l_05", "J_arm_l_06", "J_arm_l_07"],
    "neutral_joint_values": [1.9, -0.5, 0, 2.0, 1.5708, 0, 0],

    "motors_names": ["M_arm_l_01", "M_arm_l_02", "M_arm_l_03", "M_arm_l_04", "M_arm_l_05", "M_arm_l_06", "M_arm_l_07"],
    "motors_init_ctrl": [0, 0, 0, 0, 0, 0, 0],
    "motors_ranges": [(-80, 80), (-80, 80), (-48, 48), (-48, 48), (-12.4, 12.4), (-12.4, 12.4), (-12.4, 12.4)],

    "positions_names": ["P_arm_l_01", "P_arm_l_02", "P_arm_l_03", "P_arm_l_04", "P_arm_l_05", "P_arm_l_06", "P_arm_l_07"],
    "positions_init_ctrl": [1.9, -0.5, 0, 2.0, 1.5708, 0, 0],
    "positions_ranges": [(-2.96706, 2.96706), (-1.8326, 1.8326), (-2.96706, 2.96706), (0, 2.96706), (-2.96706, 2.96706), (-1.8326, 1.8326), (-1.0472, 1.0472)],
    
    "ee_site_name": "ee_center_site",
}

r_arm = {
    "joint_names": ["J_arm_r_01", "J_arm_r_02", "J_arm_r_03", "J_arm_r_04", "J_arm_r_05", "J_arm_r_06", "J_arm_r_07"],
    "neutral_joint_values": [-1.9, 0.5, 0, 2.0, -1.5708, 0, 0],
    
    "motors_names": ["M_arm_r_01", "M_arm_r_02", "M_arm_r_03", "M_arm_r_04", "M_arm_r_05", "M_arm_r_06", "M_arm_r_07"],
    "motors_init_ctrl": [0, 0, 0, 0, 0, 0, 0],
    "motors_ranges": [(-80, 80), (-80, 80), (-48, 48), (-48, 48), (-12.4, 12.4), (-12.4, 12.4), (-12.4, 12.4)],
    
    "positions_names": ["P_arm_r_01", "P_arm_r_02", "P_arm_r_03", "P_arm_r_04", "P_arm_r_05", "P_arm_r_06", "P_arm_r_07"],
    "positions_init_ctrl": [-1.9, 0.5, 0, 2.0, -1.5708, 0, 0],
    "positions_ranges": [(-2.96706, 2.96706), (-1.8326, 1.8326), (-2.96706, 2.96706), (0, 2.96706), (-2.96706, 2.96706), (-1.8326, 1.8326), (-1.0472, 1.0472)],
    
    "ee_site_name": "ee_center_site_r",
}

gripper_l = {
    "joint_names": ["l_left_driver_joint"],
    "actuator_names": ["l_fingers_actuator"],
    "actuator_ranges": [(0, 255)],
    "init_ctrl": [0],
}

gripper_r = {
    "joint_names": ["r_right_driver_joint"],
    "actuator_names": ["r_fingers_actuator"],
    "actuator_ranges": [(0, 255)],
    "init_ctrl": [0],
}

motors_group = 0
positions_group = 1

base_body = "base_link"

# capture_normal / capture_object_color：法线 / 实例分割色标流（默认关闭，按需开启）。
# 多相机默认共用同一端口（color 7070 / depth 7071 / normal 7072 / object_color 7073），
# 引擎在端口冲突时自动重分配，客户端经 GetCameraProperties 读取真实端口。
# 鱼眼相机：附加 "camera_model": 2 及可选 "fisheye_*" 参数（键名同 proto 字段），
# 鱼眼仅支持 RGB，经 color 通道推流/录制。
cameras_conf = {
    "camera_wrist_l": {
        "width": 1080,
        "height": 720,
        "use_nvenc": True,
        "capture_rgb": True,
        "capture_depth": False,
        "capture_normal": False,
        "capture_object_color": False,
        "camera_model": 1
    },
    "camera_wrist_r": {
        "width": 1080,
        "height": 720,
        "use_nvenc": True,
        "capture_rgb": True,
        "capture_depth": False,
        "capture_normal": False,
        "capture_object_color": False,
        "camera_model": 1
    },
    "camera_head": {
        "width": 1080,
        "height": 720,
        "use_nvenc": True,
        "capture_rgb": True,
        "capture_depth": False,
        "capture_normal": False,
        "capture_object_color": False,
        "camera_model": 1
    }
}