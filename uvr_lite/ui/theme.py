"""Palette and Qt styles for the desktop workspace."""

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QWidget

_RES = Path(__file__).resolve().parent / "resources"

TOKENS = {
    "paper": "#10131A",
    "paper_2": "#1A1F29",
    "paper_3": "#131822",
    "paper_hover": "#30394A",
    "ink": "#F2F4F8",
    "ink_2": "#A9B3C5",
    "ink_disabled": "#79859B",
    "rule": "#394457",
    "accent": "#FFBE6C",
    "accent_hover": "#FFD194",
    "accent_pressed": "#EE9B4C",
    "accent_ink": "#211C17",
    "accent_wash": "#39302B",
    "focus": "#E6A95D",
}


def _qss() -> str:
    t = TOKENS
    chevron = (_RES / "chevron.svg").as_posix()
    up = (_RES / "up.svg").as_posix()
    check = (_RES / "check.svg").as_posix()
    return f"""
    QMainWindow {{
        background: {t["paper"]};
    }}
    QWidget#root {{
        background: {t["paper"]};
        color: {t["ink"]};
    }}
    QLabel {{
        color: {t["ink"]};
        background: transparent;
    }}
    QLabel#status {{
        color: {t["ink_2"]};
    }}
    QLabel#brand {{
        color: {t["ink"]};
        font: bold 23px "Segoe UI";
    }}
    QLabel#note {{
        color: {t["ink_2"]};
        padding: 3px 0;
    }}
    QLabel#note[warn="true"] {{
        color: {t["accent"]};
    }}
    QScrollArea#settingsScroll {{
        background: transparent;
        border: none;
    }}
    QScrollArea#settingsScroll > QWidget > QWidget {{
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: {t["paper"]};
        width: 8px;
        margin: 0;
    }}
    QScrollBar::handle:vertical {{
        background: {t["rule"]};
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {t["ink_disabled"]};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QTableWidget#modelsTable {{
        background: {t["paper_3"]};
        color: {t["ink"]};
        border: 1px solid #272F3C;
        border-radius: 8px;
        gridline-color: #272F3C;
        outline: 0;
    }}
    QTableWidget#modelsTable::item {{
        padding: 4px 8px;
        color: {t["ink"]};
    }}
    QTableWidget#modelsTable QHeaderView::section {{
        background: {t["paper_2"]};
        color: {t["ink_2"]};
        border: none;
        border-bottom: 1px solid {t["rule"]};
        padding: 6px 8px;
        font-size: 12px;
        font-weight: 600;
    }}
    QTableWidget#modelsTable QPushButton {{
        padding: 3px 10px;
        min-height: 20px;
        border-radius: 6px;
        font-size: 12px;
    }}
    QTableWidget#modelsTable QPushButton#quiet {{
        border: 1px solid {t["rule"]};
        color: {t["ink"]};
    }}
    QTableWidget#modelsTable QPushButton#quiet:hover {{
        border-color: #56657F;
        background: {t["paper_hover"]};
    }}
    QTableWidget#modelsTable QPushButton#quiet:disabled {{
        border-color: #272F3C;
        color: {t["ink_disabled"]};
    }}
    QTabBar#modeTabs::tab {{
        padding: 9px 7px 9px 23px;
        min-width: 24px;
        margin: 0 3px;
        border-bottom: 3px solid transparent;
    }}
    QTabBar#modeTabs::tab:selected {{
        border-bottom-color: {t["accent"]};
    }}
    QTabBar#modeTabs::tab:hover:!selected {{
        border-bottom-color: {t["rule"]};
    }}
    QGroupBox {{
        background: {t["paper_2"]};
        color: {t["ink"]};
        border: 1px solid #272F3C;
        border-radius: 14px;
        padding-top: 26px;
        font-size: 15px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: padding;
        subcontrol-position: top left;
        left: 18px;
        top: 14px;
        background: transparent;
    }}
    QGroupBox#files[dragging="true"] {{
        background: {t["accent_wash"]};
    }}

    QFrame#banner {{
        background: {t["accent_wash"]};
        border: none;
        border-radius: 8px;
    }}
    QFrame#banner QLabel {{
        color: {t["ink"]};
    }}

    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background: {t["paper_3"]};
        color: {t["ink"]};
        border: 1px solid {t["rule"]};
        min-height: 32px;
        border-radius: 6px;
        padding: 1px 8px;
        selection-background-color: {t["accent_wash"]};
        selection-color: {t["ink"]};
    }}
    QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
        background: {t["paper"]};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {t["focus"]};
    }}
    QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        color: {t["ink_disabled"]};
        background: {t["paper_2"]};
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        border-radius: 2px;
        background: {t["rule"]};
    }}
    QSlider::sub-page:horizontal {{
        background: {t["accent"]};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {t["accent"]};
        width: 14px;
        margin: -5px 0;
        border-radius: 7px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button,
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        border: none;
        width: 26px;
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url({up});
        width: 10px;
        height: 7px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url({chevron});
        width: 10px;
        height: 7px;
    }}
    QComboBox::drop-down {{
        border: none;
        width: 28px;
    }}
    QComboBox::down-arrow {{
        image: url({chevron});
        width: 12px;
        height: 8px;
    }}
    QComboBox QAbstractItemView {{
        background: {t["paper_2"]};
        color: {t["ink"]};
        border: 2px solid {t["rule"]};
        selection-background-color: {t["accent_wash"]};
        selection-color: {t["ink"]};
        outline: 0;
    }}

    QListWidget {{
        background: {t["paper_3"]};
        color: {t["ink"]};
        border: none;
        border-radius: 8px;
        padding: 4px;
        outline: 0;
    }}
    QListWidget::item {{
        padding: 5px 8px;
        border-radius: 4px;
    }}
    QListWidget::item:hover {{
        background: {t["paper_hover"]};
    }}
    QListWidget::item:selected {{
        background: {t["accent_wash"]};
        color: {t["ink"]};
    }}

    QCheckBox {{
        color: {t["ink"]};
        spacing: 8px;
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        background: {t["paper_3"]};
        border: 2px solid {t["rule"]};
    }}
    QCheckBox::indicator:hover {{
        border-color: {t["ink_2"]};
    }}
    QCheckBox::indicator:checked {{
        background: {t["accent"]};
        border-color: {t["accent"]};
        image: url({check});
    }}
    QCheckBox::indicator:focus {{
        border-color: {t["focus"]};
    }}
    QCheckBox:disabled {{
        color: {t["ink_disabled"]};
    }}

    QPushButton {{
        background: {t["paper_3"]};
        color: {t["ink"]};
        border: 2px solid transparent;
        border-radius: 8px;
        padding: 6px 12px;
        min-height: 18px;
    }}
    QPushButton:hover {{
        background: {t["paper_hover"]};
    }}
    QPushButton:pressed {{
        background: {t["paper"]};
    }}
    QPushButton:focus {{
        border-color: {t["focus"]};
    }}
    QPushButton:disabled {{
        color: {t["ink_disabled"]};
        background: {t["paper_3"]};
    }}
    QPushButton#add {{
        background: {t["accent_wash"]};
        color: {t["accent"]};
        font-weight: 600;
    }}
    QPushButton#add:hover {{
        background: #4D3927;
    }}
    QPushButton#primary {{
        background: {t["accent"]};
        color: {t["accent_ink"]};
        font-weight: 600;
        padding: 9px 32px;
        font-size: 15px;
    }}
    QPushButton#primary:hover {{
        background: {t["accent_hover"]};
    }}
    QPushButton#primary:pressed {{
        background: {t["accent_pressed"]};
    }}
    QPushButton#primary:disabled {{
        background: {t["rule"]};
        color: {t["ink_disabled"]};
    }}
    QPushButton#quiet {{
        background: transparent;
        color: {t["ink_2"]};
    }}
    QPushButton#quiet:hover {{
        background: {t["paper_2"]};
        color: {t["ink"]};
    }}
    QPushButton#quiet:pressed {{
        background: {t["paper_3"]};
    }}
    QPushButton#quiet:disabled {{
        color: {t["ink_disabled"]};
        background: transparent;
    }}

    QProgressBar {{
        background: {t["paper_3"]};
        color: {t["ink"]};
        border: none;
        border-radius: 5px;
        min-height: 14px;
        max-height: 14px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background: {t["accent"]};
        border-radius: 5px;
    }}
    QProgressBar:disabled {{
        color: {t["ink_disabled"]};
    }}
    QProgressBar:disabled::chunk {{
        background: {t["rule"]};
    }}
    """


def _palette() -> QPalette:
    t = TOKENS
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(t["paper"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(t["ink"]))
    pal.setColor(QPalette.ColorRole.Base, QColor(t["paper_3"]))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(t["paper_2"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(t["ink"]))
    pal.setColor(QPalette.ColorRole.Button, QColor(t["paper_2"]))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(t["ink"]))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(t["accent_wash"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(t["ink"]))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(t["ink_2"]))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(t["paper_2"]))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(t["ink"]))
    return pal


def apply_font(app: QApplication, lang: str = "zh") -> None:
    """Set UI font family order based on active language."""
    font = QFont()
    if lang == "en":
        font.setFamilies(["Segoe UI", "Microsoft YaHei UI"])
    else:
        font.setFamilies(["Microsoft YaHei UI", "Segoe UI"])
    font.setPixelSize(13)
    app.setFont(font)


def apply(app: QApplication, window: QWidget, lang: str = "zh") -> None:
    """Fusion 暗色底 + 主窗口样式。文件对话框仍走系统原生窗口。"""
    app.setStyle("Fusion")
    app.setPalette(_palette())
    apply_font(app, lang)
    window.setStyleSheet(_qss())
