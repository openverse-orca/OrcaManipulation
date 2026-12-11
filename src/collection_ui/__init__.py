"""数据采集界面。本包不得直接导入 ``orca_gym`` / ``dataCollectionManager`` / ``dataStorage``，
这些依赖只在采集子进程内由 ``collection.registry`` 懒加载。"""
import os
import sys

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
