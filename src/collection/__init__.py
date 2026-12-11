"""数据采集内核（与 Qt 无关）：配置注入 → 装配 → 运行一次采集。

- ``config``：采集配置模型与 YAML 读写
- ``registry``：机器人 / 模式 / 格式 / 场景注册表
- ``robot_config`` / ``robot_profile``：机器人数据配置与通用 Profile
- ``runner`` / ``progress`` / ``worker``：运行器、进度回调、子进程入口
- ``pico_check``：Pico 连接检查

界面进程只应导入 ``config`` / ``registry`` / ``robot_config`` / ``pico_check`` / ``progress``
这几个轻量模块；其余模块会连接仿真环境。
"""
