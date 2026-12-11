"""Pico 连接检查：adb 可用 → 设备已连接 → 端口转发。

``PicoJoystick`` 以 TCP 服务端监听 ``0.0.0.0:{port}``，因此转发方向为设备 → 主机
（``adb reverse``）。
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    hint: str = ""


def _run(command: list[str], timeout: float) -> tuple[bool, str]:
    """运行命令，返回（是否成功， 合并后的输出）。超时或找不到命令均视为失败。"""
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    except (subprocess.TimeoutExpired, OSError) as e:
        return False, str(e)
    output = (completed.stdout + completed.stderr).strip()
    return completed.returncode == 0, output


def check_pico(port: int = 8001, timeout: float = 5.0, runner=_run) -> list[CheckResult]:
    """依次检查 adb、设备连接、端口转发，返回恰好 3 项结果。

    任一步失败后续步骤仍执行并如实报告；超过 ``timeout`` 的命令记为失败，不抛异常。
    """
    results: list[CheckResult] = []

    ok, output = runner(["adb", "version"], timeout)
    if shutil.which("adb") is None:
        output = "未找到 adb 命令"
    results.append(CheckResult(
        "adb 可用", ok and "Android Debug Bridge" in output,
        output.splitlines()[0] if output and ok else output or "adb 不可用",
        "安装 Android 平台工具（platform-tools）并加入 PATH",
    ))

    ok, output = runner(["adb", "devices"], timeout)
    states = [parts[1] for line in output.splitlines()[1:]
              if len(parts := line.split()) == 2]
    connected = ok and "device" in states
    detail = "已连接" if connected else (
        "未检测到设备" if not states else f"设备状态: {', '.join(states)}"
    )
    results.append(CheckResult(
        "Pico 已连接", connected, detail,
        "用 USB 连接 Pico；出现 unauthorized / offline 时，在头显内授权 USB 调试后重试",
    ))

    forward = ["adb", "reverse", f"tcp:{port}", f"tcp:{port}"]
    ok, output = runner(forward, timeout)
    results.append(CheckResult(
        "端口转发", ok, f"tcp:{port} → tcp:{port}" if ok else output or "转发失败",
        "检查 USB 连接后点击重新检查",
    ))
    return results
