"""OpenLoong 机器人的 Robomimic 格式存储类。

组合形式（避免 MRO 陷阱）：
    OpenLoongRobomimicStorage(RobomimicDataStorage)
        __init__ 内部自动创建 OpenLoongRobotProfile()

- OpenLoongRobotProfile 提供 obs_callback（机器人型号逻辑，格式无关）
- RobomimicDataStorage 提供 collection_data / save_data / clear_data
  （格式相关写入逻辑，与机器人型号无关）

运行环境：仅依赖 h5py + orca_gym（不 import robomimic）。
"""
from __future__ import annotations

from dataStorage.openloong_data_storage import OpenLoongRobotProfile
from dataStorage.robomimic_data_storage import RobomimicDataStorage


class OpenLoongRobomimicStorage(RobomimicDataStorage):
    """OpenLoong Robomimic 数据存储叶子类。

    obs：关节位置 / 电机值 / 末端位姿 / 夹爪（键与 ``OpenLoongRobotProfile`` 一致）
    actions：``/action/end/target_position`` + ``/action/end/target_orientation``
    沿末维展平拼接（双臂 14 维）
    """

    def __init__(self, dataset_path: str, hdf5_path: str = "demo.hdf5", **kwargs) -> None:
        super().__init__(
            dataset_path=dataset_path,
            robot_profile=OpenLoongRobotProfile(),
            hdf5_path=hdf5_path,
            **kwargs,
        )
