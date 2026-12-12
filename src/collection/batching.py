"""运行期批次规划：按存储格式把一次运行写入的数据划分成上传批次。

- hdf5：每集一个目录，每 N 个集目录组成一批（路径相对本次运行的输出目录），
  收尾时上传不满一批的剩余目录。
- lerobot：每 N 集轮换到一个全新的数据集目录，每个数据集目录自成一批。
- rlds / robomimic：数据在收尾后才完整，整场运行作为一批，在收尾完成后上传。
"""
from __future__ import annotations

import os
from typing import Callable

WHOLE_RUN_FORMATS = ("rlds", "robomimic")
BATCH_DIR_TEMPLATE = "batch_{index:03d}"


class RunBatches:
    """记录本次运行已写入的集，按格式把数据划分成批次并交给 ``on_batch``。

    Args:
        format_id: 本地存储格式 id。
        batch_size: 每批包含的集数。
        output_dir: 本次运行的输出目录。
        on_batch: ``(root, paths, episodes)``；批次内的文件路径都相对 ``root``。
        open_dataset: 仅 LeRobot 使用，``(dataset_dir) -> writer``，在给定目录新建数据集。
    """

    def __init__(self, format_id: str, batch_size: int, output_dir: str,
                 on_batch: Callable[[str, list[str], int], None],
                 open_dataset: Callable[[str], object] | None = None):
        self._format_id = format_id
        self._size = batch_size
        self._output_dir = output_dir
        self._on_batch = on_batch
        self._open_dataset = open_dataset
        self._pending: list[str] = []      # hdf5：当前批次中的集目录
        self._count = 0                     # 当前批次（或整场）已写入的集数
        self._writer = None                 # LeRobot：当前数据集的 writer
        self._dataset_episodes = 0          # LeRobot：当前数据集在上一集保存后的集数
        self._index = 0                     # LeRobot：当前批次序号
        self._finished = False

    @property
    def needs_dataset_rotation(self) -> bool:
        """LeRobot 运行需要打开 / 轮换数据集目录。"""
        return self._format_id == "lerobot"

    def batch_dir(self, index: int) -> str:
        return os.path.join(self._output_dir, BATCH_DIR_TEMPLATE.format(index=index))

    def first_free_index(self) -> int:
        """第一个尚未占用的批次序号。新建 LeRobot 数据集要求目录不存在，已有目录不能复用。"""
        index = 1
        while os.path.exists(self.batch_dir(index)):
            index += 1
        return index

    def open_first_dataset(self) -> None:
        """在第一个空闲的批次目录新建数据集（LeRobot）。"""
        if self._open_dataset is None:
            raise ValueError("LeRobot 批次规划需要 open_dataset")
        self._index = self.first_free_index()
        self._writer = self._open_dataset(self.batch_dir(self._index))
        self._dataset_episodes = int(self._writer.num_episodes)
        self._count = 0

    def close_dataset(self) -> None:
        """关闭当前数据集（LeRobot）；其中已有数据时作为一个批次上传。"""
        writer, self._writer = self._writer, None
        if writer is None:
            return
        writer.__exit__(None, None, None)
        if self._count > 0:
            self._on_batch(self.batch_dir(self._index), [self.batch_dir(self._index)], self._count)
        self._count = 0

    def note_saved(self, episode_dir: str | None = None) -> None:
        """一集成功写入存储后调用（在采集线程中，不在控制回路内）。

        Args:
            episode_dir: HDF5 的集目录；保存后存储层会切换到新的目录，所以由调用方在保存前记下。
        """
        if self._format_id == "hdf5":
            if episode_dir:
                self._pending.append(episode_dir)
            if len(self._pending) >= self._size:
                self._flush_pending()
        elif self._format_id == "lerobot":
            if self._writer is None:
                return
            episodes = int(self._writer.num_episodes)
            if episodes == self._dataset_episodes:
                return                     # 存储层没有真正写入这一集（帧数不足被丢弃）
            self._dataset_episodes = episodes
            self._count += 1
            if self._count >= self._size:
                self.close_dataset()
                self.open_first_dataset()
        else:
            self._count += 1

    def finish(self, complete: bool) -> None:
        """存储格式的收尾完成后调用，上传不满一批的剩余数据。

        Args:
            complete: 格式收尾是否正常完成；整场一批的格式只有在收尾正常完成时数据才完整。
        """
        if self._finished:             # 重复调用不会重复登记批次
            return
        self._finished = True
        if self._format_id == "hdf5":
            self._flush_pending()
        elif self._format_id in WHOLE_RUN_FORMATS and complete and self._count > 0:
            self._on_batch(self._output_dir, [self._output_dir], self._count)

    def _flush_pending(self) -> None:
        if self._pending:
            self._on_batch(self._output_dir, list(self._pending), len(self._pending))
            self._pending = []
