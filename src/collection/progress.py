"""采集进度事件与回调。

回调挂在 ``DataCollectionManager`` 上，把采集过程转成 ``ProgressEvent``；状态行的
编码 / 解码见 ``ProgressEvent``。子进程把它打印到 stdout，界面进程解析后发 Qt 信号。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

PREFIX = "[COLLECT] "

PHASE_INIT = "init"
PHASE_RUNNING = "running"
PHASE_FINALIZING = "finalizing"


@dataclass(frozen=True)
class ProgressEvent:
    event: str
    data: dict = field(default_factory=dict)

    def to_line(self) -> str:
        return PREFIX + json.dumps({"event": self.event, **self.data}, ensure_ascii=False)

    @classmethod
    def parse_line(cls, line: str) -> "ProgressEvent | None":
        """解析一行输出；不是状态行时返回 None。"""
        text = line.strip()
        if not text.startswith(PREFIX):
            return None
        try:
            payload = json.loads(text[len(PREFIX):])
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict) or not isinstance(payload.get("event"), str):
            return None
        return cls(payload["event"], {k: v for k, v in payload.items() if k != "event"})


class ProgressCallback:
    """挂在管理器上的 episode 回调，统计集数；成功集写入存储且达标时请求停止。

    Attributes:
        episodes: 已开始的集数。
        success_total: 任务成功的集数。
        failed: 任务失败的集数。
        written: 已写入存储的集数（帧数不足被丢弃、或写入异常的集不计入）。
    """

    def __init__(self, sink, target_success: int = 0, storage=None):
        self._sink = sink
        self._target = target_success
        self._storage = storage
        self.request_shutdown = lambda: None     # 由运行器注入
        self.episodes = 0
        self.success_total = 0
        self.failed = 0
        self.written = 0

    def note_saved(self) -> None:
        self.written += 1
        # 达标后在这里（而不是在 episode_end 回调里）请求停止：管理器主循环先检查停止标志
        # 再保存数据，在回调里请求会让刚成功的这一集来不及写入。
        if self._target > 0 and self.success_total >= self._target:
            self.request_shutdown()

    def on_run_start(self) -> None:
        self._sink(ProgressEvent("phase", {"phase": PHASE_RUNNING}))

    def on_episode_start(self, task_name: str | None = None, total_episodes: int | None = None,
                         episode: int | None = None) -> None:
        self.episodes += 1
        if self.episodes == 1:
            self._sink(ProgressEvent("ready", {"target": self._target}))
        self._sink(ProgressEvent("episode_start", {"episode": self.episodes}))

    def on_episode_end(self, task_is_success: bool = False, frames: int | None = None,
                       episode: int | None = None) -> None:
        if task_is_success:
            self.success_total += 1
        else:
            self.failed += 1
        self._sink(ProgressEvent("episode_end", {
            "episode": self.episodes,
            "success": bool(task_is_success),
            "frames": self._collected_frames(),
            "success_total": self.success_total,
        }))

    def on_run_end(self) -> None:
        self._sink(ProgressEvent("phase", {"phase": PHASE_FINALIZING}))

    def _collected_frames(self) -> int:
        if self._storage is None:
            return 0
        try:
            return int(self._storage.get_collected_frame_count())
        except Exception:
            return 0
