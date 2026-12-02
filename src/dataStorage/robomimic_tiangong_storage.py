"""Tiangong2 机器人的 Robomimic 格式存储类。

组合形式（避免 MRO 陷阱）：
    Tiangong2RobomimicStorage(RobomimicDataStorage)
        __init__ 内部自动创建 Tiangong2RobotProfile()

- Tiangong2RobotProfile 提供 obs_callback（机器人型号逻辑，格式无关）
- RobomimicDataStorage 提供 collection_data / save_data / clear_data
  （格式相关写入逻辑，与机器人型号无关）

运行环境：仅依赖 h5py + orca_gym（不 import robomimic）。
"""
from __future__ import annotations

from dataStorage.robomimic_data_storage import RobomimicDataStorage
from dataStorage.tiangong_data_storage import Tiangong2RobotProfile


class Tiangong2RobomimicStorage(RobomimicDataStorage):
    """Tiangong2 Robomimic 数据存储叶子类（灵巧手）。

    obs：关节位置 / 电机值 / 末端位姿 / 灵巧手电机值（键与 ``Tiangong2RobotProfile`` 一致）
    actions：``/action/end/target_position`` + ``/action/end/target_orientation``
    沿末维展平拼接（双臂 14 维）
    """

    def __init__(self, dataset_path: str, hdf5_path: str = "demo.hdf5", **kwargs) -> None:
        super().__init__(
            dataset_path=dataset_path,
            robot_profile=Tiangong2RobotProfile(),
            hdf5_path=hdf5_path,
            **kwargs,
        )
