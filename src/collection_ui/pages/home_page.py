"""首页：侧边栏的配置清单 + 所选配置详情 + 新建配置向导。"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from collection.config import CollectionConfig, validate
from collection_ui import config_store
from collection_ui.pages.precheck_dialog import PrecheckDialog, build_checks
from collection_ui.pages.wizard.config_wizard import ConfigWizard
from collection_ui.widgets.pickers import ActionButtons, Divider


class HomePage(QWidget):
    """采集配置页。``start_requested`` 在启动前检查全部通过后发出，参数为配置文件路径与
    存储格式是否支持续采。"""

    start_requested = Signal(str, bool)      # 配置文件路径, 存储格式是否支持续采

    def __init__(self, registries, parent=None):
        super().__init__(parent)
        self._robots, self._modes, self._formats, self._scenes = registries
        self._config_path = ""

        # 侧边栏中的配置清单
        self._list = QListWidget()
        self._list.setObjectName("ConfigList")
        self._list.currentItemChanged.connect(self._config_selected)

        # 底部动作区：浏览 / 向导两种状态
        self._browse_actions = ActionButtons([("新建配置", "primary", "create"), ("开始采集", "", "start")])
        self._browse_actions.button("create").clicked.connect(self.create_config)
        self._browse_actions.button("start").clicked.connect(self.start_collection)
        self._wizard_actions = ActionButtons([("返回配置列表", "ghost", "cancel")])
        self._wizard_actions.button("cancel").clicked.connect(self.close_wizard)
        self._actions = QStackedWidget()
        self._actions.addWidget(self._browse_actions)
        self._actions.addWidget(self._wizard_actions)

        # 详情
        self._title = QLabel("")
        self._title.setObjectName("PageTitle")
        self._subtitle = QLabel("")
        self._subtitle.setObjectName("Caption")
        self._details = QFormLayout()
        self._details.setSpacing(10)
        self._advanced = QLabel("")
        self._advanced.setObjectName("Caption")
        self._advanced.setWordWrap(True)
        detail = QVBoxLayout()
        detail.setSpacing(16)
        title_row = QHBoxLayout()
        title_row.addWidget(self._title, 1)
        title_row.addStretch(1)
        for text, slot in (("编辑", self.edit_config), ("删除", self.delete_config)):
            button = QPushButton(text)
            button.setProperty("kind", "ghost")
            button.clicked.connect(slot)
            title_row.addWidget(button)
        detail.addLayout(title_row)
        detail.addWidget(self._subtitle)
        detail.addLayout(self._details)
        detail.addWidget(Divider())
        detail.addWidget(self._advanced)
        detail.addStretch(1)
        self._detail = QWidget()
        self._detail.setLayout(detail)

        self._empty = QLabel("还没有采集配置。\n点击左下角“新建配置”开始。")
        self._empty.setObjectName("Placeholder")

        self._wizard = ConfigWizard(self._robots, self._modes, self._formats, self._scenes)
        self._wizard.committed.connect(self._config_committed)
        self._wizard.cancelled.connect(self.close_wizard)

        self._content = QStackedWidget()
        self._content.addWidget(self._empty)       # 0
        self._content.addWidget(self._detail)      # 1
        self._content.addWidget(self._wizard)      # 2
        margin = QVBoxLayout(self)
        margin.setContentsMargins(24, 24, 24, 24)
        margin.addWidget(self._content)
        self.setLayout(margin)

    # ---------- 外壳协议 ----------
    def sidebar_widget(self) -> QWidget:
        return self._list

    def action_widget(self) -> QWidget:
        return self._actions

    def on_shown(self) -> None:
        self.refresh()

    # ---------- 配置清单 ----------
    def refresh(self) -> None:
        names = config_store.list_configs()
        current = self._current_name()
        self._list.blockSignals(True)
        self._list.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, name)
            self._list.addItem(item)
        self._list.blockSignals(False)
        row = names.index(current) if current in names else (0 if names else -1)
        self._list.setCurrentRow(row)
        self._show_content()

    def _current_name(self) -> str:
        item = self._list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else ""

    def _config_selected(self, current: QListWidgetItem, _previous=None) -> None:
        if current is None:
            self._config_path = ""
            return
        name = current.data(Qt.ItemDataRole.UserRole)
        self._config_path = config_store.config_path(name)
        try:
            config = config_store.load(name)
        except Exception as e:
            self._title.setText(name)
            self._subtitle.setText(f"配置无法读取：{e}")
            self._fill_details(None)
            return
        self._show_config(config)

    def _show_config(self, config: CollectionConfig) -> None:
        self._title.setText(config.name)
        self._subtitle.setText(f"更新于 {config.updated_at or config.created_at or '—'}")
        robot = self._robots.get(config.robot)
        task = {"pick_and_place": "抓取放置（判定成功）", "collect_only": "仅采集（不判定成功）"}.get(
            config.scene.task, config.scene.task)
        count = f"成功 {config.episodes.target_success} 集后停止" if config.episodes.target_success else "手动停止"
        cameras = "、".join(config.signals.cameras)
        rows = [
            ("01 机器人", robot.title),
            ("02 采集的数据", f"观测 {len(config.signals.observation)} 项 · 动作 {len(config.signals.action)} 项"
                              f" · 相机 {cameras}"),
            ("03 存储格式", f"{self._formats.get(config.storage.format).title}"),
            ("03 输出目录", config.storage.output_dir),
            ("04 采集数量", count),
            ("05 模式", self._modes.get(config.mode).title),
            ("06 场景", config.scene.config),
            ("06 任务", task),
        ]
        if config.platform is not None:
            rows.append(("07 平台工单", f"工单 #{config.platform.task_id} · 服务端格式 {config.platform.format}"
                                      f" · 每批 {config.platform.batch_size} 集"))
        self._fill_details(rows)
        self._advanced.setText(
            f"OrcaGym 地址 {config.orcagym_addr}    Pico 端口 {config.pico_port}    "
            f"frame_skip {config.frame_skip}    time_step {config.time_step}"
        )
        self._show_content()

    def _fill_details(self, rows) -> None:
        while self._details.count():
            item = self._details.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for label, value in rows or []:
            caption = QLabel(label)
            caption.setObjectName("Caption")
            text = QLabel(value)
            text.setWordWrap(True)
            self._details.addRow(caption, text)

    def _show_content(self) -> None:
        has_selection = self._config_path != "" and self._list.currentItem() is not None
        self._content.setCurrentIndex(1 if has_selection else 0)
        self._actions.setCurrentIndex(0)
        self._browse_actions.button("start").setEnabled(has_selection)
        if not has_selection and self._list.count():
            self._list.setCurrentRow(0)

    # ---------- 新建 / 编辑 ----------
    def create_config(self) -> None:
        self._wizard.new_config(config_store.list_configs())
        self._content.setCurrentIndex(2)
        self._actions.setCurrentIndex(1)

    def edit_config(self) -> None:
        if not self._config_path:
            return
        try:
            config = config_store.load(self._config_path)
        except Exception:
            return
        self._wizard.load_config(config, config_store.list_configs())
        self._content.setCurrentIndex(2)
        self._actions.setCurrentIndex(1)

    def close_wizard(self) -> None:
        self._show_content()

    def _config_committed(self, config: CollectionConfig) -> None:
        path = config_store.save(config)              # 改名时先保存新文件，保存成功后才删除旧文件
        original = self._wizard.original_name
        if original and original != config.name:
            config_store.delete(original)
        self.refresh()
        self._select_name(config.name)
        self._config_path = path

    def _select_name(self, name: str) -> None:
        for row in range(self._list.count()):
            if self._list.item(row).data(Qt.ItemDataRole.UserRole) == name:
                self._list.setCurrentRow(row)
                return

    def delete_config(self) -> None:
        name = self._current_name()
        if not name:
            return
        answer = QMessageBox.question(
            self, "删除配置", f"删除配置“{name}”？已采集的数据不受影响。")
        if answer == QMessageBox.StandardButton.Yes:
            config_store.delete(name)
            self._config_path = ""
            self.refresh()

    # ---------- 启动 ----------
    def start_collection(self) -> None:
        if not self._config_path:
            return
        try:
            config = config_store.load(self._config_path)
        except Exception as e:
            QMessageBox.warning(self, "无法启动", f"配置无法读取：{e}")
            return
        errors = validate(config, self._robots, self._modes, self._formats, self._scenes)
        if errors:
            QMessageBox.warning(self, "配置未通过校验", "\n".join(f"{e.field}：{e.message}" for e in errors))
            return
        dialog = PrecheckDialog(f"启动采集：{config.name}", build_checks(config, self._modes), self)
        if dialog.exec() == PrecheckDialog.DialogCode.Accepted:
            self.start_requested.emit(self._config_path, self._formats.get(config.storage.format).supports_resume)
