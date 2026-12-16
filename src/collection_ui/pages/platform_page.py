"""平台工单页：设备凭证、连接状态、工单清单与工单详情。

“开始采集”把工单和该工单自己的运行参数（在工单详情里编辑）转换成一份采集配置，之后的校验、
启动前检查与运行流程与手动创建的配置完全相同；这份配置只存在于内存中，不写入配置目录。
"""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from collection.config import validate
from collection.device_api import WorkOrder
from collection.platform_settings import (
    OrderSettings,
    PlatformSettingsError,
    credential_label,
    load_credentials,
    load_orders,
    load_settings,
    save_credentials,
    save_orders,
    save_settings,
)
from collection.work_order_adapter import (
    WorkOrderError,
    action_names,
    build_config,
    observation_names,
    platform_hints,
    resolve_format,
    suggest_scene,
)
from collection_ui.pages.credentials_dialog import CredentialsDialog
from collection_ui.pages.platform_settings_dialog import PlatformSettingsDialog
from collection_ui.pages.precheck_dialog import PrecheckDialog, build_checks
from collection_ui.platform_service import STATE_TEXT, PlatformService, default_client
from collection_ui.widgets.displays import StatTile, StatusDot
from collection_ui.widgets.pickers import ActionButtons, ComboBox, Divider, PathPicker

STATE_LABELS = {
    "WORKING": "进行中",
    "PENDING_CHECK": "待质检",
    "PENDING": "待开始",
    "ARCHIVED": "已归档",
}
STATE_KIND = {"online": "success", "invalid": "warning", "offline": "danger", "unconfigured": "idle"}
NO_ORDERS_TEXT = "平台上暂时没有分配给本设备的工单。"
SCENE_HINT = "请先选择场景和场景任务，再开始采集。"


def state_text(state: str) -> str:
    return STATE_LABELS.get(state, state or "未知")


class PlatformPage(QWidget):
    """平台工单页。``start_requested`` 在启动前检查全部通过后发出，参数为采集配置对象（只在
    内存中传递，不落盘）与存储格式是否支持续采。"""

    start_requested = Signal(object, bool)    # CollectionConfig, 存储格式是否支持续采

    def __init__(self, registries, service: PlatformService, parent=None):
        super().__init__(parent)
        self._robots, self._modes, self._formats, self._scenes = registries
        self._service = service
        self._order: WorkOrder | None = None
        self._credentials: list = []
        self._credential_id = ""
        self._credentials_error = ""
        self._orders: dict = {}                 # {凭证 id: {工单 ID: OrderSettings}}
        self._orders_error = ""                  # 工单运行参数文件无法读取的原因，空串表示正常
        self._save_error_shown = ""             # 已经弹窗提示过的保存失败原因
        self._state_name = ""
        self._loading = False                   # 把已保存的运行参数填进控件期间不回写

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

        # 标题、设备凭证与连接状态
        self._title = QLabel("平台工单")
        self._title.setObjectName("PageTitle")
        self._caption = QLabel("")
        self._caption.setObjectName("Caption")
        self._credential = ComboBox()
        self._credential.setMinimumWidth(180)
        self._credential.currentIndexChanged.connect(self._credential_selected)
        self._manage = QToolButton()
        self._manage.setText("管理凭证…")
        self._manage.clicked.connect(self.manage_credentials)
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
        header.addWidget(QLabel("设备凭证"))
        header.addWidget(self._credential)
        header.addWidget(self._manage)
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

        # 本工单的运行参数：场景与场景任务常驻，其余收在折叠区
        self._scene = ComboBox()
        self._scene.setPlaceholderText("选择场景")
        for scene in self._scenes.scenes():
            self._scene.addItem(f"{scene.title}（{scene.id}）", scene.id)
        self._task = ComboBox()
        self._task.setPlaceholderText("选择场景任务")
        self._run_heading = QLabel("本工单的采集配置")
        self._run_heading.setObjectName("SectionTitle")
        run_form = QFormLayout()
        run_form.setSpacing(10)
        run_form.addRow("场景", self._scene)
        run_form.addRow("场景任务", self._task)
        self._scene_hint = QLabel(SCENE_HINT)
        self._scene_hint.setObjectName("Hint")
        self._more_toggle = QToolButton()
        self._more_toggle.setText("运行参数（采集模式、OrcaGym 地址、输出目录等）")
        self._more_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._more_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self._more_toggle.setCheckable(True)
        self._more_toggle.toggled.connect(self._show_more)
        self._mode = ComboBox()
        for mode in self._modes.specs():
            self._mode.addItem(mode.title, mode.id)
        self._orcagym = QLineEdit()
        self._pico_port = QSpinBox()
        self._pico_port.setRange(1, 65535)
        self._pico_port.setValue(OrderSettings().pico_port)
        self._output_root = PathPicker("dir")
        self._batch_size = QSpinBox()
        self._batch_size.setRange(1, 100000)
        self._batch_size.setValue(OrderSettings().batch_size)
        # 数据格式不在这里选择：按工单允许上传的格式自动确定，只显示结果
        self._format = QLabel("—")
        self._format.setObjectName("Body")
        more_form = QFormLayout()
        more_form.setSpacing(10)
        more_form.addRow("采集模式", self._mode)
        more_form.addRow("OrcaGym 地址", self._orcagym)
        more_form.addRow("Pico 端口", self._pico_port)
        more_form.addRow("输出根目录", self._output_root)
        more_form.addRow("每批集数", self._batch_size)
        more_form.addRow("数据格式", self._format)
        self._more = QWidget()
        self._more.setLayout(more_form)
        self._more.setVisible(False)
        detail.addWidget(Divider())
        detail.addWidget(self._run_heading)
        detail.addLayout(run_form)
        detail.addWidget(self._scene_hint)
        detail.addWidget(self._more_toggle)
        detail.addWidget(self._more)
        detail.addWidget(Divider())
        detail.addWidget(self._steps)
        detail.addStretch(1)
        self._detail = QWidget()
        self._detail.setObjectName("DetailContent")
        self._detail.setLayout(detail)
        # 详情内容较长：放进滚动区域，空间不够时滚动，各行保持正常高度而不被压缩
        self._detail_scroll = QScrollArea()
        self._detail_scroll.setObjectName("DetailScroll")
        self._detail_scroll.setWidgetResizable(True)
        self._detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._detail_scroll.viewport().setObjectName("DetailScrollViewport")   # 与页面背景保持一致，见样式表
        self._detail_scroll.viewport().setAutoFillBackground(False)
        self._detail_scroll.setWidget(self._detail)

        self._empty = QLabel("")
        self._empty.setObjectName("Placeholder")
        self._empty.setWordWrap(True)

        self._content = QStackedWidget()
        self._content.addWidget(self._empty)       # 0
        self._content.addWidget(self._detail_scroll)      # 1
        body = QVBoxLayout()
        body.setSpacing(16)
        body.addLayout(state_box)
        body.addWidget(self._content, 1)
        margin = QVBoxLayout(self)
        margin.setContentsMargins(24, 24, 24, 24)
        margin.addLayout(body)

        self._scene.currentIndexChanged.connect(self._scene_changed)
        self._task.currentIndexChanged.connect(self._run_edited)
        self._mode.currentIndexChanged.connect(self._run_edited)
        for spin in (self._pico_port, self._batch_size):
            spin.valueChanged.connect(self._run_edited)
        self._orcagym.editingFinished.connect(self._run_edited)
        self._output_root.path_changed.connect(self._run_edited)

        self._service.state_changed.connect(self._on_state)
        self._service.work_orders_changed.connect(self._on_orders)
        self._service.order_loaded.connect(self._on_order_loaded)
        self._service.order_failed.connect(self._on_order_failed)
        self._service.device_name_changed.connect(self._on_device_name)
        self._reload_credentials()
        self._load_order_settings()
        self._on_state(*service.state())
        self._on_orders(service.work_orders())

    # ---------- 外壳协议 ----------
    def sidebar_widget(self) -> QWidget:
        return self._list

    def action_widget(self) -> QWidget:
        return self._actions

    def on_shown(self) -> None:
        self._render_order()

    # ---------- 设置与设备凭证 ----------
    def open_settings(self) -> None:
        try:
            settings = load_settings()
        except PlatformSettingsError as e:
            QMessageBox.warning(self, "平台设置无法读取", str(e))
            return
        dialog = PlatformSettingsDialog(settings, self)
        if dialog.exec() == PlatformSettingsDialog.DialogCode.Accepted:
            try:
                save_settings(dialog.settings())
            except OSError as e:
                QMessageBox.warning(self, "平台设置保存失败", f"{type(e).__name__}：{e}")
                return
            self._service.start()

    def manage_credentials(self) -> None:
        if self._credentials_error:
            QMessageBox.warning(self, "设备凭证无法读取", self._credentials_error)
            return
        dialog = CredentialsDialog(self._credentials, self)
        if dialog.exec() != CredentialsDialog.DialogCode.Accepted:
            return
        credentials = dialog.credentials()
        try:
            save_credentials(credentials)
            removed = set(self._orders) - {item.id for item in credentials}
            for credential_id in removed:
                self._orders.pop(credential_id, None)
            if removed:
                save_orders(self._orders)
        except (PlatformSettingsError, OSError) as e:
            QMessageBox.warning(self, "设备凭证保存失败", str(e))
            return
        self._reload_credentials()
        self._restart_service()

    def _reload_credentials(self) -> None:
        """重新读取设备凭证并刷新下拉框；原来选中的凭证还在时保持选中，否则选第一份。"""
        """重新读取设备凭证并刷新下拉框；原来选中的凭证还在时保持选中，否则选第一份。

        文件无法读取时不弹窗（页面每次打开都会走到这里），记下原因：界面显示为未配置，
        且不允许打开凭证管理以免覆盖无法读取的文件。"""
        try:
            load_settings()                    # 旧版设置在这里迁移出第一份设备凭证，需先于读取凭证
            self._credentials = load_credentials()
            self._credentials_error = ""
        except PlatformSettingsError as e:
            self._credentials, self._credentials_error = [], str(e)
        self._credential.blockSignals(True)
        self._credential.clear()
        for item in self._credentials:
            self._credential.addItem(credential_label(item), item.id)
        index = self._credential.findData(self._credential_id)
        self._credential.setCurrentIndex(max(0, index))
        self._credential_id = self._credential.currentData() or ""
        self._credential.blockSignals(False)

    def _on_device_name(self, name: str) -> None:
        """平台通过心跳下发当前设备凭证对应的设备名称：保存下来并更新下拉框里的显示。"""
        current = next((item for item in self._credentials if item.id == self._credential_id), None)
        if current is None:
            return
        current.name = name
        try:
            save_credentials(self._credentials)
        except (PlatformSettingsError, OSError) as e:
            QMessageBox.warning(self, "设备凭证保存失败", str(e))
            return
        index = self._credential.currentIndex()
        if index >= 0:
            self._credential.setItemText(index, credential_label(current))

    def _credential_selected(self, _index: int) -> None:
        self._credential_id = self._credential.currentData() or ""
        self._restart_service()

    def _restart_service(self) -> None:
        """改用当前选中的设备凭证发送心跳，并清掉上一个凭证的工单列表。"""
        self._on_orders([])
        self._service.start(lambda: default_client(self._credential_id))

    def _load_order_settings(self) -> None:
        try:
            self._orders = load_orders()
            self._orders_error = ""
        except PlatformSettingsError as e:
            # 这里不弹窗：页面在应用启动时创建，弹窗会挡住整个界面。原因显示在页面的提示文字里
            self._orders, self._orders_error = {}, str(e)

    # ---------- 状态与清单 ----------
    def _missing_text(self) -> str:
        if self._orders_error:
            return f"工单运行参数无法读取：{self._orders_error}"
        try:
            if not load_settings().base_url:
                return "尚未填写服务器地址：点击左下角“平台设置”填写。"
            if not load_credentials():
                return "尚未添加设备凭证：点击右上角“管理凭证”添加。"
        except PlatformSettingsError as e:
            return f"平台设置无法读取：{e}"
        return ""

    def _on_state(self, state: str, note: str) -> None:
        self._state_name = state
        self._dot.set_state(STATE_KIND.get(state, "idle"))
        self._state.setText(f"平台{STATE_TEXT.get(state, state)}")
        self._note.setText(note)
        if state != "online":
            self._show_empty({
                "unconfigured": self._missing_text() or "数据平台尚未就绪。",
                "invalid": f"当前设备凭证无效或已停用：{note}".rstrip("："),
            }.get(state, f"数据平台离线：{note}".rstrip("：")))
        self._update_start()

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
        self._update_start()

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
        self._update_start()

    def _on_order_loaded(self, order: WorkOrder) -> None:
        if order.task_id != self._current_task_id():
            return
        first_load = self._order is None or self._order.task_id != order.task_id
        self._order = order
        if first_load:
            self._load_run(order)      # 心跳会反复刷新工单详情：只在首次加载时回填表单，否则会冲掉正在输入的内容
        self._render_order()

    def _on_order_failed(self, task_id: int, message: str) -> None:
        if task_id != self._current_task_id():
            return
        self._order = None
        self._show_empty(f"工单详情无法加载：{message}")
        self._update_start()

    def _render_order(self) -> None:
        order = self._order
        if order is None:
            return
        self._order_title.setText(order.name)
        self._format.setText(self._format_text(order))      # 工单刷新后允许上传的格式可能变化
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
        # 平台填写的场景与任务类型只是提示：实际使用的场景与任务在下方“本工单的采集配置”里选择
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
        self._update_start()

    # ---------- 工单运行参数 ----------
    def _load_run(self, order: WorkOrder) -> None:
        """把该工单已保存的运行参数填进控件。没有保存过时：其余 6 项沿用同一设备凭证下最近
       配置过的工单，场景和场景任务按平台填写的场景名预选，对不上则留空。"""
        items = self._orders.get(self._credential_id, {})
        saved = items.get(str(order.task_id))
        if saved is None:
            scene, task = suggest_scene(order, self._scenes)
            run = replace(next(reversed(items.values()), OrderSettings()),
                          scene_config=scene, scene_task=task)
        else:
            run = replace(saved)
        self._loading = True
        self._scene.setCurrentIndex(self._scene.findData(run.scene_config))
        self._fill_tasks()
        self._task.setCurrentIndex(self._task.findData(run.scene_task))
        self._mode.setCurrentIndex(max(0, self._mode.findData(run.mode)))
        self._format.setText(self._format_text(self._order))
        self._orcagym.setText(run.orcagym_addr)
        self._pico_port.setValue(run.pico_port)
        self._output_root.set_path(run.output_root)
        self._batch_size.setValue(run.batch_size)
        self._loading = False

    def _current_run(self) -> OrderSettings:
        return OrderSettings(
            scene_config=self._scene.currentData() or "",
            scene_task=self._task.currentData() or "",
            mode=self._mode.currentData() or "",
            orcagym_addr=self._orcagym.text().strip(),
            pico_port=self._pico_port.value(),
            output_root=self._output_root.path(),
            batch_size=self._batch_size.value(),
            format=self._resolved_format(self._order),
        )

    def _resolved_format(self, order: WorkOrder | None) -> str:
        """工单确定使用的数据格式（本地存储格式 id）；工单不允许任何本地格式时为空串。"""
        if order is None:
            return ""
        try:
            return resolve_format(order, "")
        except WorkOrderError:            # 工单允许的格式本机都不支持
            return ""

    def _format_text(self, order: WorkOrder | None) -> str:
        local_format = self._resolved_format(order)
        if local_format:
            return f"{self._formats.get(local_format).title}（由工单指定，不可更改）"
        return "工单未允许任何可用的数据格式，无法开始采集"

    def _scene_changed(self, _index: int) -> None:
        if not self._loading:
            self._fill_tasks()
            self._run_edited()

    def _fill_tasks(self) -> None:
        self._task.setCurrentIndex(-1)
        self._task.clear()
        scene_id = self._scene.currentData()
        if scene_id:
            for task in self._scenes.tasks(scene_id):
                self._task.addItem(task, task)

    def _run_edited(self, *_args) -> None:
        """运行参数有改动：立即保存到本地，供下次打开该工单时恢复。"""
        if self._loading or self._order is None:
            return
        run = self._current_run()
        items = self._orders.setdefault(self._credential_id, {})
        key = str(self._order.task_id)
        items.pop(key, None)                      # 重新放到末尾：最近配置过的工单排在最后
        items[key] = run
        try:
            save_orders(self._orders)
            self._save_error_shown = ""
        except (PlatformSettingsError, OSError) as e:
            if str(e) != self._save_error_shown:       # 同一个原因只提示一次，连续输入时不反复弹窗
                self._save_error_shown = str(e)
                QMessageBox.warning(self, "工单运行参数保存失败", str(e))
        self._update_start()

    def _show_more(self, shown: bool) -> None:
        self._more_toggle.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)
        self._more.setVisible(shown)

    def _update_start(self) -> None:
        ready = self._order is not None and self._scene.currentIndex() >= 0 and self._task.currentIndex() >= 0
        self._scene_hint.setVisible(self._order is not None and not ready)
        self._actions.button("start").setEnabled(ready and self._state_name == "online")

    # ---------- 启动 ----------
    def start_collection(self) -> None:
        order = self._order
        if order is None:
            return
        try:
            load_settings()
        except PlatformSettingsError as e:
            QMessageBox.warning(self, "无法开始采集", str(e))
            return
        try:
            config = build_config(order, self._credential_id, self._current_run(), self._robots)
        except WorkOrderError as e:
            QMessageBox.warning(self, "无法开始采集", str(e))
            return
        errors = validate(config, self._robots, self._modes, self._formats, self._scenes)
        if errors:
            QMessageBox.warning(self, "工单生成的配置未通过校验",
                                "\n".join(f"{e.field}：{e.message}" for e in errors))
            return
        dialog = PrecheckDialog(f"启动采集：{config.name}", build_checks(config, self._modes), self)
        if dialog.exec() == PrecheckDialog.DialogCode.Accepted:
            self.start_requested.emit(config, self._formats.get(config.storage.format).supports_resume)


def _mb(value) -> str:
    try:
        return f"{int(value) / (1024 * 1024):g}"
    except (TypeError, ValueError):
        return "—"
