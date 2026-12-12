"""平台工单页：连接状态、工单清单与工单详情。

“开始采集”把工单转换成一份本地采集配置（YAML），之后的校验、启动前检查与运行流程与
手动创建的配置完全相同。
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from collection.config import validate
from collection.device_api import WorkOrder
from collection.platform_settings import PlatformSettingsError, load_settings, save_settings
from collection.work_order_adapter import (
    WorkOrderError,
    action_names,
    build_config,
    observation_names,
    platform_hints,
)
from collection_ui import config_store
from collection_ui.pages.platform_settings_dialog import PlatformSettingsDialog
from collection_ui.pages.precheck_dialog import PrecheckDialog, build_checks
from collection_ui.platform_service import STATE_TEXT, PlatformService
from collection_ui.widgets.displays import StatTile, StatusDot
from collection_ui.widgets.pickers import ActionButtons, Divider

STATE_LABELS = {
    "WORKING": "进行中",
    "PENDING_CHECK": "待质检",
    "PENDING": "待开始",
    "ARCHIVED": "已归档",
}
STATE_KIND = {"online": "success", "invalid": "warning", "offline": "danger", "unconfigured": "idle"}
NO_ORDERS_TEXT = "平台上暂时没有分配给本设备的工单。"


def state_text(state: str) -> str:
    return STATE_LABELS.get(state, state or "未知")


class PlatformPage(QWidget):
    """平台工单页。``start_requested`` 在启动前检查全部通过后发出，参数为配置文件路径与
    存储格式是否支持续采。"""

    start_requested = Signal(str, bool)      # 配置文件路径, 存储格式是否支持续采

    def __init__(self, registries, service: PlatformService, parent=None):
        super().__init__(parent)
        self._robots, self._modes, self._formats, self._scenes = registries
        self._service = service
        self._order: WorkOrder | None = None

        # 侧边栏中的工单清单
        self._list = QListWidget()
        self._list.setObjectName("ConfigList")
        self._list.currentItemChanged.connect(self._order_selected)

        # 底部动作区
        self._actions = ActionButtons([("平台设置", "", "settings"), ("刷新", "", "refresh"),
                                       ("开始采集", "primary", "start")])
        self._actions.button("settings").clicked.connect(self.open_settings)
        self._actions.button("refresh").clicked.connect(self._service.request_beat)
        self._actions.button("start").clicked.connect(self.start_collection)

        # 标题与连接状态
        self._title = QLabel("平台工单")
        self._title.setObjectName("PageTitle")
        self._caption = QLabel("")
        self._caption.setObjectName("Caption")
        self._dot = StatusDot("idle")
        self._state = QLabel(STATE_TEXT["unconfigured"])
        self._state.setObjectName("Body")
        self._note = QLabel("")
        self._note.setObjectName("Caption")
        self._note.setWordWrap(True)
        header = QHBoxLayout()
        header.setSpacing(12)
        header.addWidget(self._title)
        header.addStretch(1)
        header.addWidget(self._dot)
        header.addWidget(self._state)
        state_box = QVBoxLayout()
        state_box.setSpacing(2)
        state_box.addLayout(header)
        state_box.addWidget(self._caption)
        state_box.addWidget(self._note)

        # 工单详情
        self._order_title = QLabel("")
        self._order_title.setObjectName("PageTitle")
        self._subtitle = QLabel("")
        self._subtitle.setObjectName("Caption")
        self._tile_ready = StatTile("已完成", "0", "平台已就绪的集数")
        self._tile_target = StatTile("采集数量", "—", "平台未设置时手动停止")
        self._tile_remaining = StatTile("剩余", "0")
        tiles = QHBoxLayout()
        tiles.setSpacing(16)
        for tile in (self._tile_ready, self._tile_target, self._tile_remaining):
            tiles.addWidget(tile)
        tiles.addStretch(1)
        self._details = QFormLayout()
        self._details.setSpacing(10)
        self._steps = QLabel("")
        self._steps.setWordWrap(True)
        detail = QVBoxLayout()
        detail.setSpacing(16)
        detail.addWidget(self._order_title)
        detail.addWidget(self._subtitle)
        detail.addLayout(tiles)
        detail.addLayout(self._details)
        detail.addWidget(Divider())
        detail.addWidget(self._steps)
        detail.addStretch(1)
        self._detail = QWidget()
        self._detail.setLayout(detail)

        self._empty = QLabel("尚未配置数据平台：点击左下角“平台设置”填写服务器地址和设备凭证。")
        self._empty.setObjectName("Placeholder")
        self._empty.setWordWrap(True)

        self._content = QStackedWidget()
        self._content.addWidget(self._empty)       # 0
        self._content.addWidget(self._detail)      # 1
        body = QVBoxLayout()
        body.setSpacing(16)
        body.addLayout(state_box)
        body.addWidget(self._content, 1)
        margin = QVBoxLayout(self)
        margin.setContentsMargins(24, 24, 24, 24)
        margin.addLayout(body)

        self._service.state_changed.connect(self._on_state)
        self._service.work_orders_changed.connect(self._on_orders)
        self._service.order_loaded.connect(self._on_order_loaded)
        self._service.order_failed.connect(self._on_order_failed)
        state, note = service.state()
        self._on_state(state, note)
        self._on_orders(service.work_orders())

    # ---------- 外壳协议 ----------
    def sidebar_widget(self) -> QWidget:
        return self._list

    def action_widget(self) -> QWidget:
        return self._actions

    def on_shown(self) -> None:
        self._render_order()

    # ---------- 状态与清单 ----------
    def open_settings(self) -> None:
        try:
            settings = load_settings()
        except PlatformSettingsError as e:
            QMessageBox.warning(self, "平台设置无法读取", str(e))
            return
        dialog = PlatformSettingsDialog(settings, self._scenes, self._modes, self._formats, self)
        if dialog.exec() == PlatformSettingsDialog.DialogCode.Accepted:
            try:
                save_settings(dialog.settings())
            except OSError as e:
                QMessageBox.warning(self, "平台设置保存失败", f"{type(e).__name__}：{e}")
                return
            self._service.start()

    def _on_state(self, state: str, note: str) -> None:
        self._dot.set_state(STATE_KIND.get(state, "idle"))
        self._state.setText(f"平台{STATE_TEXT.get(state, state)}")
        self._note.setText(note)
        self._actions.button("start").setEnabled(state == "online" and self._order is not None)
        if state != "online":
            self._show_empty({
                "unconfigured": "尚未配置数据平台：点击左下角“平台设置”填写服务器地址和设备凭证。",
                "invalid": f"设备凭证无效或已停用：{note}".rstrip("："),
            }.get(state, f"数据平台离线：{note}".rstrip("：")))

    def _show_empty(self, text: str) -> None:
        self._empty.setText(text)
        self._content.setCurrentIndex(0)

    def _on_orders(self, orders: list) -> None:
        current = self._current_task_id()
        self._list.blockSignals(True)
        self._list.clear()
        for order in orders:
            target = "未设置" if order.trajectory_count is None else str(order.trajectory_count)
            item = QListWidgetItem(f"{order.name}    {state_text(order.state)}    "
                                   f"{order.trajectory_ready_count}/{target}")
            item.setData(Qt.ItemDataRole.UserRole, order.task_id)
            item.setToolTip(f"工单 #{order.task_id}")
            self._list.addItem(item)
        self._list.blockSignals(False)
        row = self._row_of(current)
        self._list.setCurrentRow(row)
        if row >= 0 and self._order is not None:
            self._service.request_order(current)       # 列表刷新后，详情里的集数也重新拉取
        if row < 0:
            self._order = None
            self._order_title.setText("")
            self._show_empty(NO_ORDERS_TEXT if not orders else "请选择左侧的工单。")

    def _row_of(self, task_id) -> int:
        for row in range(self._list.count()):
            if self._list.item(row).data(Qt.ItemDataRole.UserRole) == task_id:
                return row
        return -1

    def _current_task_id(self):
        item = self._list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _order_selected(self, current: QListWidgetItem, _previous=None) -> None:
        task_id = current.data(Qt.ItemDataRole.UserRole) if current else None
        if task_id is None:
            return
        if self._order is not None and self._order.task_id == task_id:
            self._render_order()
        else:
            self._order = None
            self._show_empty(f"正在加载工单 #{task_id} 的详情…")
            self._service.request_order(task_id)
        self._actions.button("start").setEnabled(False)

    def _on_order_loaded(self, order: WorkOrder) -> None:
        if order.task_id != self._current_task_id():
            return
        self._order = order
        self._render_order()

    def _on_order_failed(self, task_id: int, message: str) -> None:
        if task_id != self._current_task_id():
            return
        self._order = None
        self._show_empty(f"工单详情无法加载：{message}")

    def _render_order(self) -> None:
        order = self._order
        if order is None:
            return
        self._order_title.setText(order.name)
        self._subtitle.setText(f"工单 #{order.task_id} · {state_text(order.state)}")
        self._tile_ready.set_value(str(order.trajectory_ready_count))
        self._tile_target.set_value(str(order.trajectory_count) if order.trajectory_count is not None else "未设置",
                                    "平台未设置采集数量时手动停止" if order.trajectory_count is None else "")
        self._tile_remaining.set_value(str(max(order.remaining_count, 0)))
        robot = order.robot_model.get("name") if order.robot_model else None
        cameras = "、".join(order.camera_names)
        rows = [
            ("机器人型号", str(robot or "未指定")),
            ("采集的数据", f"观测 {len(observation_names(order))} 项 · 动作 {len(action_names(order))} 项"
                          f" · 相机 {cameras or '无'}"),
            ("允许上传的格式", "、".join(order.upload.get("formats") or []) or "无"),
            ("上传分片大小", f"{_mb(order.upload.get('partSize'))} MB"),
        ]
        # 平台填写的场景与任务类型只是提示：采集端在“平台设置”里手动选择对应的场景与任务配置
        scene, task_type = platform_hints(order)
        if scene or task_type:
            rows.append(("场景（平台提示）", scene or "未填写"))
            rows.append(("任务类型（平台提示）", task_type or "未填写"))
        while self._details.count():
            item = self._details.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for label, value in rows:
            caption = QLabel(label)
            caption.setObjectName("Caption")
            text = QLabel(str(value))
            text.setWordWrap(True)
            self._details.addRow(caption, text)
        self._steps.setText("\n".join(
            f"{'✓' if step.get('checked') else '○'} {i}. {step.get('text') or ''}"
            for i, step in enumerate(sorted(order.steps, key=lambda s: s.get("order", 0)), start=1)))
        self._content.setCurrentIndex(1)
        state, _ = self._service.state()
        self._actions.button("start").setEnabled(state == "online")

    # ---------- 启动 ----------
    def start_collection(self) -> None:
        order = self._order
        if order is None:
            return
        try:
            settings = load_settings()
            config = build_config(order, settings, self._robots)
        except (PlatformSettingsError, WorkOrderError) as e:
            QMessageBox.warning(self, "无法开始采集", str(e))
            return
        path = config_store.save(config)
        errors = validate(config, self._robots, self._modes, self._formats, self._scenes)
        if errors:
            QMessageBox.warning(
                self, "工单生成的配置未通过校验",
                "\n".join(f"{e.field}：{e.message}" for e in errors)
                + f"\n\n配置已保存为 {config.name}，可在“数据采集”页查看。")
            return
        dialog = PrecheckDialog(f"启动采集：{config.name}", build_checks(config, self._modes), self)
        if dialog.exec() == PrecheckDialog.DialogCode.Accepted:
            self.start_requested.emit(path, self._formats.get(config.storage.format).supports_resume)


def _mb(value) -> str:
    try:
        return f"{int(value) / (1024 * 1024):g}"
    except (TypeError, ValueError):
        return "—"
