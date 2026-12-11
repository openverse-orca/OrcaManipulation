"""OpenLoong 机器人配置。

数据来自 ``conf/robots/openloong.yaml``（与采集界面共用的机器人定义），本模块只负责把它
加载成既有脚本使用的模块级变量。修改变量请改 YAML，不要改这里。
"""
from conf.robot_loader import load_robot_definition

_DEFINITION = load_robot_definition("openloong")

motors_group = _DEFINITION["motors_group"]
positions_group = _DEFINITION["positions_group"]
base_body = _DEFINITION["base_body"]

l_arm = _DEFINITION["l_arm"]
r_arm = _DEFINITION["r_arm"]
gripper_l = _DEFINITION["gripper_l"]
gripper_r = _DEFINITION["gripper_r"]

# capture_normal / capture_object_color：法线 / 实例分割色标流（默认关闭，按需开启）。
# 多相机默认共用同一端口（color 7070 / depth 7071 / normal 7072 / object_color 7073），
# 引擎在端口冲突时自动重分配，客户端经 GetCameraProperties 读取真实端口。
# 鱼眼相机：附加 "camera_model": 2 及可选 "fisheye_*" 参数（键名同 proto 字段），
# 鱼眼仅支持 RGB，经 color 通道推流/录制。
cameras_conf = _DEFINITION["cameras_conf"]
