"""设计 token 与全局样式表。所有颜色、字号、间距只在本文定义。"""
from __future__ import annotations

COLORS = {
    "bg": "#15181D",
    "sidebar": "#1C2027",
    "surface": "#232830",
    "hover": "#2B313B",
    "border": "#343B47",
    "text": "#E3E6EA",
    "muted": "#9AA3B0",
    "faint": "#6B7483",
    "primary": "#46B5AD",
    "success": "#6CC070",
    "warning": "#E2B04A",
    "danger": "#E0655B",
}

MONO_FAMILY = '"JetBrains Mono", "DejaVu Sans Mono", monospace'

QSS = """
QWidget {{ color: {text}; font-size: 13px; }}
QMainWindow, QStackedWidget {{ background: {bg}; }}

/* ---------- 侧边栏 ---------- */
#Sidebar {{ background: {sidebar}; border-right: 1px solid {border}; }}
#SidebarBrand {{ font-size: 15px; font-weight: 600; padding: 20px 20px 12px 20px; }}
#NavList {{ background: transparent; border: none; outline: none; }}
#NavList::item {{ padding: 8px 12px; border-radius: 4px; color: {muted}; }}
#NavList::item:selected {{ background: {surface}; color: {text}; }}
#NavList::item:hover {{ background: {hover}; }}
QLabel#SectionLabel {{ color: {faint}; font-size: 12px; padding: 16px 20px 6px 20px; }}
#ConfigList {{ background: transparent; border: none; outline: none; }}
#ConfigList::item {{ padding: 10px 12px; margin: 0 12px; border-radius: 4px; }}
#ConfigList::item:selected {{ background: {surface}; border-left: 2px solid {primary}; }}
#ConfigList::item:hover {{ background: {hover}; }}
QLabel#ItemTitle {{ font-size: 14px; font-weight: 500; }}
QLabel#ItemSubtitle {{ color: {muted}; font-size: 12px; }}
QLabel#Placeholder {{ color: {faint}; padding: 12px 24px; }}

/* ---------- 按钮 ---------- */
QPushButton {{ background: {surface}; border: 1px solid {border}; border-radius: 4px;
    padding: 8px 16px; }}
QPushButton:hover {{ background: {hover}; }}
QPushButton:pressed {{ background: {border}; }}
QPushButton:disabled {{ color: {faint}; border-color: {border}; }}
QPushButton[kind="primary"] {{ background: {primary}; border-color: {primary}; color: #10201F;
    font-weight: 600; }}
QPushButton[kind="primary"]:hover {{ background: #5CC8C0; }}
QPushButton[kind="primary"]:disabled {{ background: {surface}; color: {faint}; border-color: {border}; }}
QPushButton[kind="danger"] {{ border-color: {danger}; color: {danger}; }}
QPushButton[kind="danger"]:hover {{ background: {danger}; color: {bg}; }}
QPushButton[kind="ghost"] {{ background: transparent; border: none; color: {muted}; }}
QPushButton[kind="ghost"]:hover {{ color: {text}; }}
QToolButton {{ background: transparent; border: none; border-radius: 4px; padding: 6px; }}
QToolButton:hover {{ background: {hover}; }}

/* ---------- 输入 ---------- */
QLineEdit, QSpinBox, QComboBox, QPlainTextEdit {{
    background: {bg}; border: 1px solid {border}; border-radius: 4px; padding: 6px 10px;
    selection-background-color: {primary}; }}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {primary}; }}
QLineEdit:disabled {{ color: {faint}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{ background: {surface}; selection-background-color: {hover}; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 20px; border: none; background: {surface}; }}
QSpinBox::up-button {{ border-top-right-radius: 4px; }}
QSpinBox::down-button {{ border-bottom-right-radius: 4px; }}

/* ---------- 卡片 ---------- */
QFrame#Card {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; }}
QFrame#Card:hover {{ background: {hover}; }}
QFrame#Card[selected="true"] {{ border-color: {primary}; }}
QFrame#Banner {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; }}
QLabel#PageTitle {{ font-size: 20px; font-weight: 600; }}
QLabel#SectionTitle {{ font-size: 16px; font-weight: 600; }}
QLabel#Body {{ font-size: 13px; }}
QLabel#Caption {{ color: {muted}; font-size: 12px; }}
QLabel#Hint {{ color: {faint}; font-size: 12px; }}
QLabel#Error {{ color: {danger}; font-size: 12px; }}
QLabel#Warn {{ color: {warning}; font-size: 12px; }}
QLabel#Mono {{ font-family: {mono}; font-size: 12px; }}

/* ---------- 步骤条 ---------- */
#StepRail {{ background: transparent; }}
QLabel#StepDone {{ color: {muted}; padding: 6px 0; }}
QLabel#StepCurrent {{ color: {text}; font-weight: 600; padding: 6px 0; }}
QLabel#StepTodo {{ color: {faint}; padding: 6px 0; }}
QLabel#StepNumber {{ font-family: {mono}; font-size: 12px; padding-right: 8px; }}

/* ---------- 树与列表 ---------- */
QTreeWidget {{ background: {bg}; border: 1px solid {border}; border-radius: 4px; outline: none;
    alternate-background-color: {sidebar}; }}
QTreeWidget::item {{ padding: 6px 4px; }}
QTreeWidget::item:hover {{ background: {hover}; }}
QHeaderView::section {{ background: {sidebar}; color: {muted}; border: none; padding: 6px 8px; font-size: 12px; }}
QProgressBar {{ background: {surface}; border: none; border-radius: 4px; height: 6px; text-align: center;
    color: transparent; }}
QProgressBar::chunk {{ background: {primary}; border-radius: 4px; }}

/* ---------- 日志 ---------- */
QPlainTextEdit#LogConsole {{ background: #0F1114; border: 1px solid {border}; border-radius: 4px;
    font-family: {mono}; font-size: 12px; color: {muted}; padding: 8px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {border}; border-radius: 5px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QDialog {{ background: {bg}; }}
QCheckBox::indicator, QTreeWidget::indicator {{ width: 16px; height: 16px; border: 1px solid {border};
    border-radius: 3px; background: {bg}; }}
QCheckBox::indicator:checked, QTreeWidget::indicator:checked {{ background: {primary}; border-color: {primary}; }}
QCheckBox::indicator:unchecked:hover, QTreeWidget::indicator:unchecked:hover {{ border-color: {primary}; }}
""".format(mono=MONO_FAMILY, **COLORS)


def apply_theme(app) -> None:
    app.setStyleSheet(QSS)
