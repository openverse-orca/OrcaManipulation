"""采集界面（``collection_ui`` 包）的离屏 Qt 测试。

运行方式::

    PYTHONPATH=src python -m pytest tests/test_collection_ui.py -q
"""
import gc
import os
import sys
import threading
import time
import weakref

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QFormLayout,
    QFrame,
    QLabel,
    QPushButton,
    QWidget,
)

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from collection.config import CollectionConfig, EpisodeConfig, SceneConfig, SignalSelection, StorageConfig  # noqa: E402
from collection.pico_check import CheckResult  # noqa: E402
from collection.registry import default_registries  # noqa: E402
from collection_ui import config_store  # noqa: E402
from collection_ui.pages import precheck_dialog  # noqa: E402
from collection_ui.pages.home_page import HomePage  # noqa: E402
from collection_ui.pages.precheck_dialog import PrecheckDialog  # noqa: E402
from collection_ui.pages.run_page import RunPage  # noqa: E402
from collection_ui.pages.wizard.config_wizard import ConfigWizard  # noqa: E402
from collection_ui.shell.app_shell import AppShell, PageSpec  # noqa: E402

LAST_STEP = 5                                # 六步向导最后一步的下标
OUTPUT_DIR = "/tmp/collection_ui_demo"        # 只用于显示，不会写入
# 每种格式的非默认取值；键与格式声明的选项一一对应
NON_DEFAULT_OPTIONS = {
    "lerobot": {"repo_id": "team/demo", "fps": 15, "task": "stack cups", "resume": True},
    "robomimic": {"hdf5_name": "demo.hdf5", "fps": 45, "image_compression": "lzf"},
    "rlds": {"dataset_name": "demo", "fps": 24, "task": "pour water", "max_pending_episodes": 4,
             "image_encoding": "jpeg"},
}


@pytest.fixture(scope="session")
def qapp():
    """整个测试进程共用一个 QApplication。"""
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def registries(tmp_path):
    """场景用临时目录里的三份 YAML：scene_a / scene_b 各有 pick_and_place 与 collect_only 两个任务；
    scene_c 只有 collect_only。"""
    scene_dir = tmp_path / "scenes"
    scene_dir.mkdir()
    (scene_dir / "scene_a.yaml").write_text("level_name: 场景甲\ntask: pick\n", encoding="utf-8")
    (scene_dir / "scene_b.yaml").write_text("level_name: 场景乙\ntask: pick\n", encoding="utf-8")
    (scene_dir / "scene_c.yaml").write_text("level_name: 场景丙\ntype: manual_record\n", encoding="utf-8")
    return default_registries(str(scene_dir))


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """配置文件全部写到临时目录。"""
    directory = tmp_path / "configs"
    monkeypatch.setattr(config_store, "CONFIG_DIR", str(directory))
    return directory


@pytest.fixture
def home(qapp, registries, config_dir):
    page = HomePage(registries)
    page.show()
    yield page
    page.close()
    page.deleteLater()
    flush()


@pytest.fixture
def run_page(qapp):
    page = RunPage()
    page.show()
    yield page
    page.close()
    page.deleteLater()
    flush()


# ---------- 辅助函数：像用户一样操作界面 ----------
def flush() -> None:
    """处理挂起的事件与延迟删除（表单重建后，旧控件此时才真正销毁）。"""
    app = QApplication.instance()
    app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def wait_until(condition, timeout: float = 10.0) -> None:
    """等待条件成立；超时则断言失败。"""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(20)
    assert condition()


def form_field(wizard, title):
    """按行标题找到表单里的输入控件，即用户在界面上按标签定位到的那个字段。"""
    for form in wizard.findChildren(QFormLayout):
        for row in range(form.rowCount()):
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
            if label is None or field is None or label.widget() is None or field.widget() is None:
                continue
            if label.widget().text() == title:
                return field.widget()
    raise AssertionError(f"表单中没有字段：{title}")


def click(wizard, name: str) -> None:
    button = wizard.findChild(QPushButton, name)
    assert button is not None and button.isEnabled(), f"按钮不可用：{name}"
    button.click()


def walk_to(wizard, step: int) -> None:
    """连续点击“下一步”走到第 ``step`` 步（从 0 计）。"""
    for _ in range(step):
        click(wizard, "next")
    flush()


def finish(wizard) -> list:
    """走到最后一步并点击“完成”，返回 ``committed`` 发出的配置（未发出则为空列表）。"""
    committed = []
    wizard.committed.connect(committed.append)
    walk_to(wizard, LAST_STEP)
    click(wizard, "finish")
    return committed


def open_editor(home, name: str) -> ConfigWizard:
    """在配置清单中选中 ``name`` 并进入编辑，返回向导。"""
    home.refresh()
    listing = home.sidebar_widget()                    # 配置清单
    names = [listing.item(row).text() for row in range(listing.count())]
    listing.setCurrentRow(names.index(name))
    home.edit_config()
    return home.findChild(ConfigWizard)


def sample_config(registries, name: str, **overrides) -> CollectionConfig:
    """一份取值不同于向导默认值的配置，用来发现“保存后被重置为默认值”的问题。"""
    robot = registries[0].get("openloong")
    config = CollectionConfig(
        name=name,
        signals=SignalSelection(observation=robot.default_observation, action=robot.default_action,
                               cameras=[camera.short for camera in registries[0].cameras("openloong")]),
        storage=StorageConfig(format="lerobot", output_dir=OUTPUT_DIR,
                              options=dict(NON_DEFAULT_OPTIONS["lerobot"])),
        episodes=EpisodeConfig(target_success=7),
        scene=SceneConfig(config="scene_a.yaml", task="collect_only"),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def banner_text(page) -> str:
    return page.findChild(QFrame, "Banner").findChild(QLabel).text()


class TestEditConfig:
    """编辑已有配置：不改任何内容直接点“完成”，得到的配置应与原配置一致。"""

    @pytest.mark.parametrize("format_id", sorted(NON_DEFAULT_OPTIONS))
    def test_storage_options_are_kept(self, home, registries, format_id):
        options = NON_DEFAULT_OPTIONS[format_id]
        config_store.save(sample_config(registries, "alpha", storage=StorageConfig(
            format=format_id, output_dir=OUTPUT_DIR, options=dict(options))))
        committed = finish(open_editor(home, "alpha"))
        assert len(committed) == 1
        assert committed[0].storage.options == options

    @pytest.mark.parametrize("scene_id", ["scene_a.yaml", "scene_b.yaml"])
    def test_scene_task_is_kept(self, home, registries, scene_id):
        scene = SceneConfig(config=scene_id, task="collect_only")
        other = "scene_b.yaml" if scene_id == "scene_a.yaml" else "scene_a.yaml"
        config_store.save(sample_config(registries, "warmup", scene=SceneConfig(config=other, task="pick_and_place")))
        walk_to(open_editor(home, "warmup"), LAST_STEP)     # 场景下拉框先停到另一份场景上
        config_store.save(sample_config(registries, "alpha", scene=scene))
        committed = finish(open_editor(home, "alpha"))       # 回到这份配置要经过一次场景切换
        assert committed[0].scene == scene

    def test_task_missing_from_the_scene_falls_back_to_its_first_task(self, home, registries):
        scene = SceneConfig(config="scene_c.yaml", task="pick_and_place")     # 该场景没有这个任务
        config_store.save(sample_config(registries, "alpha", scene=scene))
        committed = finish(open_editor(home, "alpha"))
        assert committed[0].scene == SceneConfig(config="scene_c.yaml", task="collect_only")

    def test_whole_config_round_trips(self, home, registries):
        original = sample_config(registries, "alpha")
        config_store.save(original)
        rebuilt = finish(open_editor(home, "alpha"))[0]
        for section in ("robot", "mode", "signals", "storage", "episodes", "scene"):
            assert getattr(rebuilt, section) == getattr(original, section), section

    def test_episode_count_is_shown_and_kept(self, home, registries):
        config_store.save(sample_config(registries, "alpha"))          # target_success = 7
        wizard = open_editor(home, "alpha")
        walk_to(wizard, 3)
        assert form_field(wizard, "任务成功的集数达到").value() == 7
        assert finish(wizard)[0].episodes.target_success == 7

    def test_options_form_follows_the_edited_config(self, home, registries):
        def lerobot(name, repo_id):
            options = dict(NON_DEFAULT_OPTIONS["lerobot"], repo_id=repo_id)
            return sample_config(registries, name, storage=StorageConfig("lerobot", OUTPUT_DIR, options))

        config_store.save(lerobot("alpha", "team/a"))
        config_store.save(lerobot("beta", "team/b"))
        wizard = open_editor(home, "alpha")
        walk_to(wizard, 2)
        assert form_field(wizard, "数据集标识").text() == "team/a"

        wizard = open_editor(home, "beta")                # 不先完成，直接转去编辑另一份配置
        walk_to(wizard, 2)
        assert form_field(wizard, "数据集标识").text() == "team/b"
        form_field(wizard, "采集帧率").setValue(20)         # 只改帧率，数据集标识必须仍是 beta 的
        committed = finish(wizard)
        assert committed[0].storage.options == dict(NON_DEFAULT_OPTIONS["lerobot"], repo_id="team/b", fps=20)


class TestNewConfig:
    """新建配置不继承上一次编辑留下的取值。"""

    def test_storage_options_return_to_defaults(self, home, registries):
        config_store.save(sample_config(registries, "alpha", storage=StorageConfig(
            format="hdf5", output_dir=OUTPUT_DIR, options={"video_fps": 60})))
        wizard = open_editor(home, "alpha")
        assert finish(wizard)[0].storage.options == {"video_fps": 60}

        home.create_config()
        form_field(wizard, "配置名称").setText("beta")
        assert finish(wizard)[0].storage.options == registries[2].get("hdf5").fill_options({})

    def test_episode_count_returns_to_default(self, home, registries):
        home.create_config()
        wizard = home.findChild(ConfigWizard)
        form_field(wizard, "配置名称").setText("alpha")
        walk_to(wizard, 3)
        form_field(wizard, "任务成功的集数达到").setValue(100)
        assert finish(wizard)[0].episodes.target_success == 100

        home.create_config()                              # 新配置不沿用上一次输入的 100
        form_field(wizard, "配置名称").setText("beta")
        walk_to(wizard, 3)
        default = EpisodeConfig().target_success
        assert form_field(wizard, "任务成功的集数达到").value() == default
        assert finish(wizard)[0].episodes.target_success == default

    def test_name_of_existing_config_is_refused(self, home, registries):
        config_store.save(sample_config(registries, "alpha"))
        home.create_config()
        wizard = home.findChild(ConfigWizard)
        form_field(wizard, "配置名称").setText("alpha")
        assert finish(wizard) == []


class TestRename:
    """编辑时改名：不得覆盖其他配置，也不得丢失原配置。"""

    def test_renaming_to_an_existing_name_is_refused(self, home, registries, config_dir):
        config_store.save(sample_config(registries, "alpha"))
        config_store.save(sample_config(registries, "beta"))

        def contents():
            return {path.name: path.read_text(encoding="utf-8") for path in sorted(config_dir.iterdir())}

        before = contents()
        wizard = open_editor(home, "alpha")
        form_field(wizard, "配置名称").setText("beta")
        assert finish(wizard) == []
        errors = " ".join(label.text() for label in wizard.findChildren(QLabel, "Error"))
        assert "已存在同名配置：beta" in errors
        assert contents() == before

    def test_original_is_deleted_only_after_the_new_file_is_saved(self, home, registries, config_dir, monkeypatch):
        config_store.save(sample_config(registries, "alpha"))
        wizard = open_editor(home, "alpha")
        form_field(wizard, "配置名称").setText("gamma")
        real_save, real_delete = config_store.save, config_store.delete
        saved, deleted, reported = [], [], []

        def flaky_save(config):
            saved.append(config.name)
            if len(saved) == 1:
                raise OSError("磁盘已满")                 # 第一次保存失败
            return real_save(config)

        monkeypatch.setattr(config_store, "save", flaky_save)
        monkeypatch.setattr(config_store, "delete", lambda name: (deleted.append(name), real_delete(name))[1])
        monkeypatch.setattr(sys, "excepthook", lambda *args: reported.append(args[1]))
        walk_to(wizard, LAST_STEP)

        click(wizard, "finish")                           # 保存失败：原文件必须还在
        assert len(reported) == 1 and isinstance(reported[0], OSError)
        assert saved == ["gamma"] and deleted == []
        assert (config_dir / "alpha.yaml").exists() and not (config_dir / "gamma.yaml").exists()

        click(wizard, "finish")                           # 保存成功：这之后才删除原文件
        assert len(reported) == 1
        assert saved == ["gamma", "gamma"] and deleted == ["alpha"]
        assert (config_dir / "gamma.yaml").exists() and not (config_dir / "alpha.yaml").exists()


class TestRunPage:
    def test_start_failure_ends_the_run(self, run_page, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, "executable", str(tmp_path / "no-such-python"))
        run_page.start(str(tmp_path / "demo.yaml"), "demo")
        assert run_page.is_running()
        wait_until(lambda: not run_page.is_running())
        assert run_page.findChild(QPushButton, "back").isEnabled()
        assert not run_page.findChild(QPushButton, "stop").isEnabled()
        assert "无法启动采集进程" in banner_text(run_page)

    def test_page_can_be_deleted_before_the_start_failure_is_reported(self, monkeypatch, tmp_path):
        """启动结果送达之前页面就被销毁：之后到达的信号不得再访问已销毁的控件。"""
        page = RunPage()
        monkeypatch.setattr(sys, "executable", str(tmp_path / "no-such-python"))
        page.start(str(tmp_path / "demo.yaml"), "demo")
        page.deleteLater()
        flush()
        QTest.qWait(100)

    def test_config_error_of_the_child_process_is_reported(self, run_page, tmp_path):
        run_page.start(str(tmp_path / "missing.yaml"), "demo")
        wait_until(lambda: not run_page.is_running())
        assert "采集异常结束" in banner_text(run_page) and "配置文件不存在" in banner_text(run_page)
        assert run_page.findChild(QPushButton, "back").isEnabled()

    def test_in_memory_config_reaches_the_child_process(self, run_page, tmp_path, monkeypatch):
        """平台工单的配置不落盘：采集子进程通过命令行收到配置并完成校验。"""
        config = CollectionConfig(name="wo_7_demo", signals=SignalSelection(), storage=StorageConfig(output_dir=""))
        written = []
        monkeypatch.setattr(config_store, "save", lambda c: written.append(c.name))
        run_page.start(config, has_platform=True)
        assert run_page._config_name.text() == "wo_7_demo"
        wait_until(lambda: not run_page.is_running())
        assert written == [] and not list(tmp_path.glob("*.yaml"))
        assert "storage.output_dir" in banner_text(run_page)            # 子进程按这份配置做了校验
        assert "配置文件不存在" not in banner_text(run_page)
    """检查线程仍在运行时取消 / 关闭对话框：对话框被销毁时线程必须已经结束，或已移出对话框。"""

    @pytest.mark.parametrize("how", ["cancel", "close"])
    def test_leaving_waits_for_running_checks(self, monkeypatch, how):
        monkeypatch.setattr(precheck_dialog, "CHECK_WAIT_MS", 5000)
        entered, release = threading.Event(), threading.Event()

        def slow_check():
            entered.set()
            release.wait(5)
            return [CheckResult("慢检查", True, "")]

        timer = threading.Timer(0.2, release.set)         # 等待期间让检查结束
        timer.start()
        dialog = PrecheckDialog("启动采集：demo", [slow_check])
        dialog.show()
        assert entered.wait(2)
        alive = weakref.ref(dialog)
        if how == "cancel":
            dialog.reject()
        else:
            dialog.close()
        timer.join()
        assert dialog.result() == QDialog.DialogCode.Rejected
        assert precheck_dialog._LINGERING == []           # 检查在等待上限内结束
        del dialog                                          # 此时线程已结束，销毁对话框是安全的
        gc.collect()
        assert alive() is None

    def test_leaving_before_checks_finish_keeps_the_thread_alive(self, monkeypatch):
        """等待超时后对话框先被销毁：仍在运行的线程由模块保管，直到运行结束。"""
        monkeypatch.setattr(precheck_dialog, "CHECK_WAIT_MS", 50)
        entered, release = threading.Event(), threading.Event()

        def slow_check():
            entered.set()
            release.wait(5)
            return [CheckResult("慢检查", True, "")]

        dialog = PrecheckDialog("启动采集：demo", [slow_check])
        dialog.show()
        assert entered.wait(2)
        alive = weakref.ref(dialog)
        dialog.reject()
        lingering = precheck_dialog._LINGERING
        assert len(lingering) == 1 and lingering[0].isRunning()
        del dialog                                          # 线程仍在运行时销毁对话框
        gc.collect()
        assert alive() is None
        assert lingering[0].isRunning()
        release.set()
        assert lingering[0].wait(5000)
        flush()
        assert lingering == []

    def test_destroying_the_parent_during_a_check_keeps_the_thread_alive(self):
        """不经过 done() 销毁对话框（如父页面被销毁）也不能销毁运行中的线程：Qt 会因此中止整个进程。"""
        entered, release = threading.Event(), threading.Event()

        def slow_check():
            entered.set()
            release.wait(5)
            return [CheckResult("慢检查", True, "")]

        page = QWidget()
        dialog = PrecheckDialog("启动采集：demo", [slow_check], page)
        assert entered.wait(2)
        alive = weakref.ref(dialog)
        lingering = precheck_dialog._LINGERING
        del dialog
        del page                                             # 连同子对话框一起销毁
        gc.collect()
        assert alive() is None
        assert len(lingering) == 1 and lingering[0].isRunning()
        release.set()
        assert lingering[0].wait(5000)
        flush()
        assert lingering == []


class TestShell:
    def test_sidebar_title_follows_the_shown_page(self):
        shell = AppShell()
        shell.register_page(PageSpec("first", "页面甲", QWidget))
        shell.register_page(PageSpec("second", "页面乙", QWidget), in_nav=False)
        try:
            shell.show_page("first")
            assert shell.findChild(QLabel, "SectionLabel").text() == "页面甲"
            shell.show_page("second")
            assert shell.findChild(QLabel, "SectionLabel").text() == "页面乙"
        finally:
            shell.close()
            shell.deleteLater()
            flush()
