"""Tiangong2 机器人的 RLDS 格式存储类。

组合形式（避免 MRO 陷阱）：
    Tiangong2RldsStorage(RldsDataStorage)
        __init__ 内部自动创建 Tiangong2RobotProfile()

    - Tiangong2RobotProfile 提供 obs_callback / build_state / state_dim / state_names
      （机器人型号逻辑，格式无关）
    - RldsDataStorage 提供 collection_data / save_data / clear_data
      （格式相关写入逻辑，与机器人型号无关）

运行环境：转换依赖 tensorflow + tensorflow-datasets（仅在 writer.start() 时需要）。
"""
from __future__ import annotations

from dataStorage.rlds_data_storage import RldsDataStorage
from dataStorage.tiangong_data_storage import Tiangong2RobotProfile


class Tiangong2RldsStorage(RldsDataStorage):
    """Tiangong2 RLDS 数据存储叶子类（灵巧手，38 维 state）。

    state (38 维)：
        [l_pos(3), l_quat_xyzw(4), r_pos(3), r_quat_xyzw(4),
         l_hand_norm(12), r_hand_norm(12)]
    灵巧手归一化规则与 ``Tiangong2LeRobotStorage`` 一致。
    """

    def __init__(self, dataset_path: str) -> None:
        super().__init__(
            dataset_path=dataset_path,
            robot_profile=Tiangong2RobotProfile(),
        )
