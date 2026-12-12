"""子进程入口：读配置 → 运行采集 → 输出状态行。

用法::

    python -m collection.worker --config <path.yaml>
    python -m collection.worker --config-yaml <yaml 文本>    # 配置只在内存中传递，不落盘

上行协议（stdout，每个事件一行，普通日志混在同一流中）::

    [COLLECT] {"event": "episode_end", ...}

下行协议（stdin，一行一个命令）：``stop`` 或关闭 stdin 表示请求优雅停止。

退出码：正常结束 0；运行异常 1；配置缺失或校验失败 2。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading

from collection.config import ConfigError, load_config, parse_config, validate
from collection.progress import ProgressEvent
from collection.registry import default_registries

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_CONFIG_ERROR = 2


def emit(sink, event: str, **data) -> None:
    sink(ProgressEvent(event, data))


class StatusLineSink:
    """线程安全的状态行输出：采集线程与平台上传线程共用 stdout，整行一次写出以免交错。"""

    def __init__(self):
        self._lock = threading.Lock()

    def __call__(self, event: ProgressEvent) -> None:
        with self._lock:
            sys.stdout.write(event.to_line() + "\n")
            sys.stdout.flush()


def _start_stop_reader(request_stop) -> None:
    """后台线程读取 stdin：收到 ``stop`` 或 stdin 关闭时请求优雅停止。"""

    def read() -> None:
        for line in sys.stdin:
            if line.strip() == "stop":
                break
        request_stop()

    threading.Thread(target=read, name="collection-stop-reader", daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collection.worker", description="按配置运行一次数据采集")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="采集配置文件路径（YAML）")
    source.add_argument("--config-yaml", help="采集配置的 YAML 文本（不落盘）")
    args = parser.parse_args(argv)

    sys.stdout.reconfigure(line_buffering=True)
    sys.stdout.reconfigure(encoding="utf-8")
    sink = StatusLineSink()
    from collection.runtime_paths import ensure_runtime_paths

    ensure_runtime_paths()

    try:
        config = parse_config(args.config_yaml) if args.config_yaml is not None else load_config(args.config)
        errors = validate(config, *default_registries())
    except ConfigError as e:
        emit(sink, "run_end", reason="error", message=str(e), episodes=0, success_total=0,
             incomplete=False, output_path="")
        return EXIT_CONFIG_ERROR
    if errors:
        emit(sink, "run_end", reason="error", message="; ".join(f"{e.field}: {e.message}" for e in errors),
             episodes=0, success_total=0, incomplete=False, output_path="")
        return EXIT_CONFIG_ERROR

    from collection.runner import REASON_ERROR, CollectionRunner

    try:
        runner = CollectionRunner(config, sink)
    except ConfigError as e:
        emit(sink, "run_end", reason="error", message=str(e), episodes=0, success_total=0,
             incomplete=False, output_path="")
        return EXIT_CONFIG_ERROR
    _start_stop_reader(runner.request_stop)
    summary = runner.run()
    emit(sink, "run_end", reason=summary.reason, episodes=summary.episodes,
         success_total=summary.success_total, incomplete=summary.incomplete,
         output_path=summary.output_path, message=summary.message,
         uploaded_batches=summary.uploaded_batches, failed_batches=summary.failed_batches,
         pending_batches=summary.pending_batches)
    return EXIT_RUNTIME_ERROR if summary.reason == REASON_ERROR else EXIT_OK


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # 与既有采集脚本一致：绕过可能残留的非守护线程（gRPC / asyncio / TensorFlow）
    os._exit(code)
