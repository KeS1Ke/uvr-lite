"""uvr-lite 桌面界面主窗口（PySide6）。

本模块负责行窗口：文件列表与拖拽、参数表单（QSettings 记忆）、模型与
推理引擎的下载状态呈现与触发，以及分离任务的接线（worker 线程 + 进度、
取消、完成汇总）。

torch/引擎不在本模块导入（惰性加载见 ui/worker.py）：界面启动与列表编辑
不付数以秒计的 torch 导入成本。
"""

import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QPointF,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QSystemTrayIcon,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, loaded_torch_is_cpu_only, refresh_torch_paths
from ..custom_models import (
    SUPPORTED_CUSTOM_ARCHS,
    get_custom_model,
    import_custom_model,
    infer_model_type,
    is_custom_model,
    list_custom_models,
)
from ..download import (
    cuda_engine_block_reason,
    cuda_engine_supported,
    cuda_torch_disk_size,
    cuda_torch_installed,
    cuda_uninstall_pending,
    model_file,
    model_status,
    repo_root,
    uninstall_cuda_torch,
    uninstall_model,
)
from ..log import ensure_log_dir, get_logger, log_exception, log_hint, log_path
from ..models import DEFAULT_MODEL, MODEL_ORDER, MODELS, resolve_model_name
from ..output_policy import OUTPUT_FORMATS, PCM_FORMATS
from ..stems import StemPair, find_stem_pairs, pair_stems, split_stem
from ..updater import (
    GITHUB_REPO,
    UPDATE_MODES,
    UpdateInfo,
    is_installed_app,
    launch_overlay_installer,
)
from .desktop import (
    TaskbarProgress,
    detect_gpu_info,
    recommended_model_key,
    reveal_in_explorer,
)
from .dropzone import DropZone
from .files import dedup_paths, is_audio, scan_audio_files
from .i18n import (
    LANG_CHOICES,
    LANG_EN,
    LANG_ZH,
    detect_system_lang,
    model_label,
    normalize_lang,
    tr,
)
from .progress import (
    SpeedTracker,
    estimate_eta,
    format_duration,
    format_speed,
    phase_label,
    summary_text,
)
from .theme import TOKENS, apply_font
from .theme import apply as apply_theme
from .worker import (
    CombineParams,
    CombineWorker,
    CudaTorchWorker,
    ModelDownloadWorker,
    SeparationParams,
    SeparationWorker,
    UpdateCheckWorker,
    UpdateDownloadWorker,
)

_ICON = Path(__file__).resolve().parent / "resources" / "uvr-lite.ico"


def _log():
    """惰性取 logger：模块导入时不建 logs/ 目录（导入 UI 不应有文件副作用）。"""
    return get_logger("uvr_lite.ui")


def _log_file_text() -> str:
    """日志文件绝对路径（给 tooltip/无障碍用）；定位失败时返回空串。

    同 log.log_hint：异常目录布局下 repo_root 会抛 RuntimeError，拿路径
    做展示的地方都得自己兜住，不能被"看看日志在哪"这种辅助信息拖崩。
    """
    try:
        return str(log_path())
    except Exception:
        return ""


DEVICE_CHOICES = ["auto", "cpu", "cuda"]
FORMAT_CHOICES = list(OUTPUT_FORMATS)

# 功能模式：分离（引擎+模型）/ 合成（人声＋伴奏回混，纯 DSP）
MODE_SEPARATE = 0
MODE_COMBINE = 1
MODE_SETTINGS = 2

# 列表项状态前缀（显示在文件名前；排队与进行中改用沙漏图标）
_PREFIX_OK = "✓ "
_PREFIX_BAD = "✗ "
_ROLE_OUTPUT = int(Qt.ItemDataRole.UserRole) + 10


def extract_cli_paths(argv: list[str]) -> list[str]:
    """从命令行参数提取外部传入的音频文件/文件夹路径（跳过 --model-dir 等选项）。"""
    paths: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--model-dir":
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        if arg.strip():
            paths.append(arg)
        i += 1
    return paths

_HOURGLASS_CACHE: tuple[QIcon, tuple[QIcon, ...]] | None = None
_NAV_ICON_CACHE: tuple[tuple[QIcon, QIcon], ...] | None = None
_DETACHED_THREADS: list[QThread] = []


def _paint_nav_pixmap(kind: str, color_hex: str) -> QPixmap:
    """绘制 20x20 HiDPI 顶部导航矢量图标（麦克风 / 3 通道推子 / 8 齿齿轮）。"""
    pm = QPixmap(40, 40)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    col = QColor(color_hex)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(col, 1.75, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))

    if kind == "mic":
        # 演播室麦克风：胶囊头 + U 型支架 + 底座
        p.drawRoundedRect(QRectF(7.2, 2.2, 5.6, 8.6), 2.8, 2.8)
        p.drawArc(QRectF(4.8, 5.0, 10.4, 8.4), 180 * 16, 180 * 16)
        p.drawLine(QPointF(10.0, 13.4), QPointF(10.0, 17.2))
        p.drawLine(QPointF(6.8, 17.2), QPointF(13.2, 17.2))
    elif kind == "mix":
        # 3 通道调音台推子：错位旋钮 + 上下轨道
        for x, ky in ((4.5, 7.0), (10.0, 13.0), (15.5, 8.5)):
            p.drawLine(QPointF(x, 3.0), QPointF(x, ky - 2.3))
            p.drawLine(QPointF(x, ky + 2.3), QPointF(x, 17.0))
            p.drawEllipse(QPointF(x, ky), 2.1, 2.1)
    else:
        # 8 齿齿轮（通用设置符号，跨语言无歧义）
        p.drawEllipse(QPointF(10.0, 10.0), 5.3, 5.3)
        p.setPen(QPen(col, 1.55, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawEllipse(QPointF(10.0, 10.0), 2.2, 2.2)
        p.setPen(QPen(col, 2.3, Qt.SolidLine, Qt.RoundCap))
        for k in range(8):
            rad = math.radians(k * 45.0)
            cx, cy = math.cos(rad), math.sin(rad)
            p.drawLine(
                QPointF(10.0 + 5.8 * cx, 10.0 + 5.8 * cy),
                QPointF(10.0 + 7.7 * cx, 10.0 + 7.7 * cy),
            )
    p.end()
    return pm


def _build_nav_icons() -> tuple[tuple[QIcon, QIcon], ...]:
    """惰性缓存 3 个导航图标的 (常态, 选中态) QIcon 对。"""
    global _NAV_ICON_CACHE
    if _NAV_ICON_CACHE is None:
        pairs: list[tuple[QIcon, QIcon]] = []
        for kind in ("mic", "mix", "settings"):
            pm_norm = _paint_nav_pixmap(kind, TOKENS["ink_2"])
            pm_active = _paint_nav_pixmap(kind, TOKENS["ink"])
            pm_sel = _paint_nav_pixmap(kind, TOKENS["accent"])
            normal = QIcon()
            normal.addPixmap(pm_norm, QIcon.Mode.Normal)
            normal.addPixmap(pm_active, QIcon.Mode.Active)
            normal.addPixmap(pm_sel, QIcon.Mode.Selected)
            selected = QIcon()
            selected.addPixmap(pm_sel, QIcon.Mode.Normal)
            selected.addPixmap(pm_sel, QIcon.Mode.Active)
            selected.addPixmap(pm_sel, QIcon.Mode.Selected)
            pairs.append((normal, selected))
        _NAV_ICON_CACHE = tuple(pairs)
    return _NAV_ICON_CACHE


def _paint_hourglass(color_hex: str, angle: float, progress: float) -> QIcon:
    """绘制 16x16 HiDPI 沙漏图标（同时写入 Normal 与 Disabled 模式，禁用列表不发灰）。"""
    pm = QPixmap(32, 32)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(8.0, 8.0)
    p.rotate(angle)
    col = QColor(color_hex)

    # 上下沙粒：progress 0→1 时上腔排空、下腔堆满；随后 0°→180° 翻转无缝衔接到 0°
    p.setPen(Qt.NoPen)
    p.setBrush(col)
    h_top = 4.2 * (1.0 - progress)
    if h_top > 0.35:
        w_top = h_top * (3.3 / 5.5)
        p.drawPolygon(QPolygonF([
            QPointF(0.0, -0.4),
            QPointF(-w_top, -0.4 - h_top),
            QPointF(w_top, -0.4 - h_top),
        ]))
    h_bot = 4.2 * progress
    if h_bot > 0.35:
        w_bot = 2.8 * min(1.0, 0.35 + 0.65 * progress)
        p.drawPolygon(QPolygonF([
            QPointF(0.0, 5.0 - h_bot),
            QPointF(-w_bot, 5.0),
            QPointF(w_bot, 5.0),
        ]))

    # 沙漏外框与上下横梁
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(col, 1.35, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawLine(QPointF(-3.3, -5.5), QPointF(3.3, 5.5))
    p.drawLine(QPointF(3.3, -5.5), QPointF(-3.3, 5.5))
    p.setPen(QPen(col, 1.5, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(-4.2, -5.6), QPointF(4.2, -5.6))
    p.drawLine(QPointF(-4.2, 5.6), QPointF(4.2, 5.6))
    p.end()

    icon = QIcon()
    icon.addPixmap(pm, QIcon.Mode.Normal)
    icon.addPixmap(pm, QIcon.Mode.Disabled)
    return icon


def _hourglass_icons() -> tuple[QIcon, tuple[QIcon, ...]]:
    """惰性缓存（1 帧静态排队图标, 18 帧翻转动画图标）。"""
    global _HOURGLASS_CACHE
    if _HOURGLASS_CACHE is None:
        queued = _paint_hourglass(TOKENS["ink_2"], 0.0, 0.25)
        frames: list[QIcon] = []
        # 8 帧正立落沙（0.0 → 1.0）
        for i in range(8):
            frames.append(_paint_hourglass(TOKENS["accent"], 0.0, i / 7.0))
        # 10 帧平滑翻转（0° → 180°，180° 与下一循环 0° 全满上腔完全衔接）
        for i in range(1, 11):
            t = i / 10.0
            eased = t * t * (3.0 - 2.0 * t)
            frames.append(_paint_hourglass(TOKENS["accent"], 180.0 * eased, 1.0))
        _HOURGLASS_CACHE = (queued, tuple(frames))
    return _HOURGLASS_CACHE

# 单行标签留给错误文案的字符数：这一行的宽度要给同一行的按钮腾地方，超出即截断，
# 完整原因在日志里（下载失败常见超长文案：urlopen error [WinError ...]）。
# 中文取 16（全角字宽），英文取 36（半角字宽）使 banner/engine 两行仍放得下。
_ONE_LINE_ERR = 16
_ONE_LINE_ERR_EN = 36


def _short_error(error: str, lang: str = LANG_ZH) -> str:
    """压成单行放得下的错误摘要；空值兜一句「未知原因」，太长就截断。"""
    limit = _ONE_LINE_ERR_EN if lang == LANG_EN else _ONE_LINE_ERR
    text = (error or tr("err.unknown", lang)).strip()
    return text if len(text) <= limit else text[:limit] + "…"


def _settings_flag(value: object, default: bool = False) -> bool:
    """QSettings 的布尔在 ini/注册表里经常读回 'true'/'false' 字符串。

    直接 bool('false') 会得到 True，勾选会被记反。
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    return default


def _settings_int(value: object, default: int, lo: int, hi: int) -> int:
    """坏注册表值用默认，再夹到控件范围。不能让 MainWindow() 抛出去。"""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, number))


def _settings_float(value: object, default: float, lo: float, hi: float) -> float:
    """同 _settings_int；NaN/Inf 视为坏值。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number == float("inf") or number == float("-inf"):
        return default
    return max(lo, min(hi, number))


class ToggleSelectList(QListWidget):
    """点击式多选：点一次选中、再点取消，各文件互不影响（无需 Ctrl）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        # SingleSelection 下 setSelected(True) 会清除其他项；Extended 互不影响
        self.setSelectionMode(QListWidget.ExtendedSelection)

    def mousePressEvent(self, event) -> None:
        item = self.itemAt(event.position().toPoint())
        if item is not None:
            item.setSelected(not item.isSelected())
            return
        # 点击空白：不调用 super()——Qt 默认会清空全部选择（误点风险），
        # 多选场景保留选择更安全
        return


class _CustomModelDialog(QDialog):
    """导入自定义分离模型对话框：支持从 YAML 自动识别架构并校验后拷贝入库。"""

    def __init__(self, parent: QWidget, lang: str):
        super().__init__(parent)
        self._lang = lang
        self.created_entry: dict | None = None
        self.setWindowTitle(tr("custom.dialog_title", lang))
        self.setMinimumWidth(480)

        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        lay.addWidget(QLabel(tr("custom.label_name", lang), self))
        self.edit_name = QLineEdit(self)
        self.edit_name.setPlaceholderText(tr("custom.placeholder_name", lang))
        lay.addWidget(self.edit_name)

        lay.addWidget(QLabel(tr("custom.label_weight", lang), self))
        wt_row = QHBoxLayout()
        self.edit_weight = QLineEdit(self)
        btn_wt = QPushButton(tr("custom.btn_browse", lang), self)
        btn_wt.clicked.connect(self._browse_weight)
        wt_row.addWidget(self.edit_weight, 1)
        wt_row.addWidget(btn_wt)
        lay.addLayout(wt_row)

        lay.addWidget(QLabel(tr("custom.label_yaml", lang), self))
        yml_row = QHBoxLayout()
        self.edit_yaml = QLineEdit(self)
        btn_yml = QPushButton(tr("custom.btn_browse", lang), self)
        btn_yml.clicked.connect(self._browse_yaml)
        yml_row.addWidget(self.edit_yaml, 1)
        yml_row.addWidget(btn_yml)
        lay.addLayout(yml_row)

        lay.addWidget(QLabel(tr("custom.label_arch", lang), self))
        self.combo_arch = QComboBox(self)
        self.combo_arch.addItems(list(SUPPORTED_CUSTOM_ARCHS))
        lay.addWidget(self.combo_arch)
        self.label_inferred = QLabel(self)
        self.label_inferred.setObjectName("note")
        self.label_inferred.setWordWrap(True)
        self.label_inferred.hide()
        lay.addWidget(self.label_inferred)

        lay.addWidget(QLabel(tr("custom.label_note", lang), self))
        self.edit_note = QLineEdit(self)
        self.edit_note.setPlaceholderText(tr("custom.placeholder_note", lang))
        lay.addWidget(self.edit_note)

        self.label_err = QLabel(self)
        self.label_err.setObjectName("note")
        self.label_err.setProperty("warn", "true")
        self.label_err.setWordWrap(True)
        self.label_err.hide()
        lay.addWidget(self.label_err)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = QPushButton(tr("custom.btn_cancel", lang), self)
        btn_cancel.setObjectName("quiet")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton(tr("custom.btn_ok", lang), self)
        btn_ok.setObjectName("primary")
        btn_ok.clicked.connect(self._submit)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        lay.addLayout(btn_row)

    def _browse_weight(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("custom.dialog_weight_title", self._lang),
            "",
            tr("custom.dialog_weight_filter", self._lang),
        )
        if not path:
            return
        self.edit_weight.setText(path)
        if not self.edit_name.text().strip():
            self.edit_name.setText(Path(path).stem)

    def _browse_yaml(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("custom.dialog_yaml_title", self._lang),
            "",
            tr("custom.dialog_yaml_filter", self._lang),
        )
        if not path:
            return
        self.edit_yaml.setText(path)
        arch = infer_model_type(Path(path))
        if arch is not None:
            idx = self.combo_arch.findText(arch)
            if idx >= 0:
                self.combo_arch.setCurrentIndex(idx)
            self.label_inferred.setText(tr("custom.arch_inferred", self._lang, arch=arch))
            self.label_inferred.show()
        else:
            self.label_inferred.hide()

    def _submit(self) -> None:
        self.label_err.hide()
        try:
            self.created_entry = import_custom_model(
                self.edit_name.text(),
                self.combo_arch.currentText(),
                Path(self.edit_weight.text().strip()),
                Path(self.edit_yaml.text().strip()),
                note=self.edit_note.text(),
            )
        except Exception as e:
            self.label_err.setText(str(e))
            self.label_err.show()
            return
        self.accept()


class MainWindow(QMainWindow):
    activate_requested = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings("uvr-lite", "uvr-lite")
        saved_lang = normalize_lang(self.settings.value("language", None))
        self._lang: str = saved_lang if saved_lang is not None else detect_system_lang()
        self._gpu = detect_gpu_info()
        self._taskbar = TaskbarProgress()
        self._last_notify_out_dir = ""
        self._paths: list[Path] = []
        self._tray: QSystemTrayIcon | None = None
        self._tray_menu: QMenu | None = None
        self._tray_act_show = None
        self._tray_act_quit = None
        self._busy = False
        self._worker = None
        self._thread = None
        # 合成（人声＋伴奏回混）状态：文件池 → 每次重建时自动配对
        self._mix_files: list[Path] = []
        self._mix_pairs: list[StemPair] = []
        self._mix_unmatched: list[Path] = []
        self._mix_row_paths: list[list[Path]] = []
        self._mix_queue: list[StemPair] = []
        self._mix_worker = None
        self._mix_thread = None
        self._mix_failed_names: list[str] = []
        self._mix_file_times: list[float] = []
        self._mix_out_dir = ""
        self._mix_ignored: list[Path] = []
        # 关窗时 wait 超时：先 ignore，等线程真正结束后再 close 一次
        self._closing = False
        self._close_after_stop = False
        self._close_guard = False
        self._quit_after_close = False
        self._close_listened: set[int] = set()
        self._precheck_aborted = False
        self._sep_paths: list[Path] = []
        self._rejected_paths: set[Path] = set()
        self._dl_speed = SpeedTracker()
        self._cuda_speed = SpeedTracker()
        self._dl_cancelling = False
        self._cuda_cancelling = False
        self._dl_model: str | None = None
        self._dl_failed_model: str | None = None
        self._table_action_btns: dict[str, QPushButton] = {}
        # GitHub 覆盖更新状态
        self._upd_check_worker = None
        self._upd_check_thread = None
        self._upd_dl_worker = None
        self._upd_dl_thread = None
        self._upd_info: UpdateInfo | None = None
        self._upd_ready_path: Path | None = None
        self._upd_speed = SpeedTracker()
        self._upd_manual = False
        self._upd_cancelling = False
        self._upd_status_state = "idle"
        self._upd_last_err = ""
        self._device_note_key = "engine.switched"
        self._job_mode = ""
        self._job_state: dict[str, object] = {}
        self._t_job = 0.0
        self._cancelling = False
        self._active_item: QListWidgetItem | None = None
        self._anim_frame = 0
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._refresh_job_status)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(60)
        self._anim_timer.timeout.connect(self._tick_hourglass)
        # 版本号放标题：界面里没有别的出口，标题截图即报障信息
        self.setWindowTitle(self._tr("window.title", version=__version__))
        self.setWindowIcon(QIcon(str(_ICON)))
        self.setAcceptDrops(True)
        self.resize(958, 576)
        self._build_ui()
        self._restore_settings()
        self.activate_requested.connect(self._on_activate_requested)
        self.combo_device.currentIndexChanged.connect(self._on_device_changed)
        self.combo_update_mode.currentIndexChanged.connect(self._on_update_mode_changed)
        if (
            os.environ.get("QT_QPA_PLATFORM") != "offscreen"
            and self._update_mode() != "off"
        ):
            QTimer.singleShot(1500, self._check_update_silent)

    def _tr(self, key: str, **kwargs: object) -> str:
        return tr(key, self._lang, **kwargs)

    # ---------- 界面 ----------

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("root")
        root = QVBoxLayout(central)
        root.setContentsMargins(22, 12, 22, 18)
        root.setSpacing(16)
        header = QHBoxLayout()
        logo = QLabel(central)
        logo.setPixmap(self.windowIcon().pixmap(36, 36))
        brand = QLabel("uvr-lite", central)
        brand.setObjectName("brand")
        header.addWidget(logo)
        header.addWidget(brand)
        header.addStretch()
        self.mode_tabs = QTabBar(central)
        self.mode_tabs.setObjectName("modeTabs")
        self.mode_tabs.setDrawBase(False)
        self.mode_tabs.setExpanding(False)
        self.mode_tabs.setUsesScrollButtons(False)
        self.mode_tabs.setIconSize(QSize(20, 20))
        self.mode_tabs.setCursor(Qt.PointingHandCursor)
        for i, key in enumerate(("mode.separate", "mode.combine", "mode.settings")):
            self.mode_tabs.addTab("")
            label = self._tr(key)
            self.mode_tabs.setTabToolTip(i, label)
            self.mode_tabs.setAccessibleTabName(i, label)
        self._sync_nav_icons()
        header.addWidget(self.mode_tabs)
        root.addLayout(header)

        # --- 全局更新提醒条（跨页面可见，可点击覆盖更新或稍后关闭）---
        self.update_banner = QFrame(central)
        self.update_banner.setObjectName("banner")
        upd_banner_row = QHBoxLayout(self.update_banner)
        upd_banner_row.setContentsMargins(10, 6, 10, 6)
        self.label_update_banner = QLabel(self.update_banner)
        self.label_update_banner.setWordWrap(True)
        self.btn_update_banner_action = QPushButton(self.update_banner)
        self.btn_update_banner_action.setObjectName("add")
        self.btn_update_banner_action.clicked.connect(self._apply_or_download_update)
        self.btn_update_banner_dismiss = QPushButton(
            self._tr("update.btn_later"), self.update_banner
        )
        self.btn_update_banner_dismiss.setObjectName("quiet")
        self.btn_update_banner_dismiss.clicked.connect(self.update_banner.hide)
        upd_banner_row.addWidget(self.label_update_banner, 1)
        upd_banner_row.addWidget(self.btn_update_banner_action)
        upd_banner_row.addWidget(self.btn_update_banner_dismiss)
        self.update_banner.hide()
        root.addWidget(self.update_banner)

        # --- 模型状态提示条（缺失时显示，可一键下载）---
        self.banner = QFrame(central)
        self.banner.setObjectName("banner")
        banner_row = QHBoxLayout(self.banner)
        banner_row.setContentsMargins(8, 6, 8, 6)
        self.label_banner = QLabel(self.banner)
        self.btn_download = QPushButton(self._tr("banner.btn_download"), self.banner)
        self.dl_progress = QProgressBar(self.banner)
        self.dl_progress.setFixedWidth(180)
        self.dl_progress.setVisible(False)
        banner_row.addWidget(self.label_banner)
        banner_row.addWidget(self.dl_progress)
        banner_row.addWidget(self.btn_download)
        banner_row.setStretch(0, 1)
        self.label_banner.setWordWrap(True)
        self.label_banner.setMinimumHeight(38)
        self.btn_download.clicked.connect(self._on_banner_download_clicked)

        # --- 功能页（分离 / 合成）：QStackedWidget 切换，不占额外高度 ---
        self.stack = QStackedWidget(central)
        self.sep_page = QWidget(self.stack)
        sep_lay = QVBoxLayout(self.sep_page)
        sep_lay.setContentsMargins(0, 0, 0, 0)
        sep_lay.setSpacing(14)
        sep_lay.addWidget(self.banner)
        workspace = QHBoxLayout()
        workspace.setSpacing(16)
        sep_lay.addLayout(workspace, 1)
        self.settings_page = QWidget(self.stack)
        self.mix_page = QWidget(self.stack)

        # --- 文件列表 ---
        self.file_box = QGroupBox(self._tr("sep.files_box"), central)
        self.file_box.setObjectName("files")
        fl = QVBoxLayout(self.file_box)
        fl.setContentsMargins(18, 18, 18, 17)
        fl.setSpacing(8)
        self.file_stack = QStackedWidget(self.file_box)
        self.file_stack.setMinimumHeight(170)
        self.drop_hint = DropZone(self._tr("sep.drop_hint"), self.file_stack)
        self.drop_hint.clicked.connect(self._add_files_dialog)
        self.list_files = ToggleSelectList(self.file_stack)
        self.list_files.setIconSize(QSize(16, 16))
        self.list_files.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_files.customContextMenuRequested.connect(
            lambda pos: self._show_queue_context_menu(self.list_files, pos, is_mix=False)
        )
        self.list_files.itemDoubleClicked.connect(self._on_queue_item_double_clicked)
        self.file_stack.addWidget(self.drop_hint)
        self.file_stack.addWidget(self.list_files)
        fl.addWidget(self.file_stack, 1)
        btn_row = QHBoxLayout()
        self.btn_add_files = QPushButton(self._tr("sep.btn_add_files"), self.file_box)
        self.btn_add_folder = QPushButton(self._tr("sep.btn_add_folder"), self.file_box)
        self.btn_remove = QPushButton(self._tr("sep.btn_remove"), self.file_box)
        self.btn_clear = QPushButton(self._tr("sep.btn_clear"), self.file_box)
        for b in (self.btn_add_files, self.btn_add_folder, self.btn_remove, self.btn_clear):
            btn_row.addWidget(b)
        btn_row.insertStretch(2, 1)
        fl.addLayout(btn_row)
        self.btn_add_files.clicked.connect(self._add_files_dialog)
        self.btn_add_folder.clicked.connect(self._add_folder_dialog)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_clear.clicked.connect(self._clear_list)
        workspace.addWidget(self.file_box, 3)

        # --- 模型与参数 ---
        self.param_box = QGroupBox(self._tr("sep.param_box"), central)
        form = QVBoxLayout(self.param_box)
        form.setContentsMargins(18, 18, 18, 17)
        form.setSpacing(10)
        self.combo_model = QComboBox(self.param_box)
        self.combo_model.setMinimumWidth(258)
        for name in MODEL_ORDER:
            self.combo_model.addItem(self._model_display_text(name), name)
        self.combo_device = QComboBox(self.param_box)
        self.combo_device.addItems(DEVICE_CHOICES)
        self.combo_format = QComboBox(self.param_box)
        self.combo_format.addItems(FORMAT_CHOICES)
        self.combo_format.currentTextChanged.connect(self._sync_pcm_enabled)
        self.combo_pcm = QComboBox(self.param_box)
        self.combo_pcm.addItems(["24", "16"])
        self.spin_bigshifts = QSpinBox(self.param_box)
        self.spin_bigshifts.setRange(1, 8)
        self.spin_batch = QSpinBox(self.param_box)
        self.spin_batch.setRange(0, 64)
        self.spin_batch.setSpecialValueText(self._tr("sep.batch_default"))
        self.check_tta = QCheckBox(self._tr("sep.check_tta"), self.param_box)
        self.lbl_model = QLabel(self._tr("sep.label_model"), self.param_box)
        self.lbl_device = QLabel(self._tr("sep.label_device"), self.param_box)
        self.lbl_format = QLabel(self._tr("sep.label_format"), self.param_box)
        self.lbl_pcm = QLabel(self._tr("sep.label_pcm"), self.param_box)
        self.lbl_bigshifts = QLabel(self._tr("sep.label_bigshifts"), self.param_box)
        self.lbl_batch = QLabel(self._tr("sep.label_batch"), self.param_box)
        form.addWidget(self.lbl_model)
        form.addWidget(self.combo_model)
        self.preset_note = QLabel(self.param_box)
        self.preset_note.setObjectName("note")
        self.preset_note.setWordWrap(True)
        form.addWidget(self.preset_note)
        self.preset_hw_note = QLabel(self.param_box)
        self.preset_hw_note.setObjectName("note")
        self.preset_hw_note.setWordWrap(True)
        form.addWidget(self.preset_hw_note)
        model_act_row = QHBoxLayout()
        model_act_row.setSpacing(6)
        self.btn_model_action = QPushButton(self.param_box)
        self.btn_model_action.setObjectName("quiet")
        self.btn_model_action.clicked.connect(self._on_model_action_clicked)
        self.btn_hw_guide = QPushButton(self._tr("model.btn_hw_guide"), self.param_box)
        self.btn_hw_guide.setObjectName("quiet")
        self.btn_hw_guide.clicked.connect(self._open_hw_guide)
        model_act_row.addWidget(self.btn_model_action)
        model_act_row.addStretch()
        model_act_row.addWidget(self.btn_hw_guide)
        form.addLayout(model_act_row)
        form.addStretch()
        self._field_pair(form, self.lbl_format, self.combo_format, self.lbl_pcm, self.combo_pcm)
        workspace.addWidget(self.param_box, 2)

        # --- 推理引擎（CPU/CUDA torch）：单包只含 CPU，CUDA 可选下载/卸载 ---
        self.engine_box = QGroupBox(self._tr("engine.box"), central)
        engine_col = QVBoxLayout(self.engine_box)
        engine_col.setContentsMargins(18, 18, 18, 17)
        engine_col.setSpacing(8)
        engine_row = QHBoxLayout()
        self.label_engine = QLabel(self.engine_box)
        self.cuda_progress = QProgressBar(self.engine_box)
        self.cuda_progress.setFixedWidth(180)
        self.cuda_progress.setVisible(False)
        self.btn_cuda = QPushButton(self.engine_box)
        engine_row.addWidget(self.label_engine)
        engine_row.addWidget(self.cuda_progress)
        engine_row.addWidget(self.btn_cuda)
        engine_row.setStretch(0, 1)
        self.label_engine.setWordWrap(True)
        self.btn_cuda.clicked.connect(self._on_cuda_button_clicked)
        engine_col.addLayout(engine_row)
        self.label_engine_hint = QLabel(self._tr("engine.hint"), self.engine_box)
        self.label_engine_hint.setObjectName("note")
        self.label_engine_hint.setWordWrap(True)
        engine_col.addWidget(self.label_engine_hint)
        self._refresh_engine_status()

        # --- 输出目录 ---
        self.out_box = QGroupBox(self._tr("out.box"), central)
        out_row = QHBoxLayout(self.out_box)
        out_row.setContentsMargins(18, 18, 18, 17)
        self.edit_out = QLineEdit(self.out_box)
        self.edit_out.setPlaceholderText(self._tr("out.placeholder"))
        self.btn_out = QPushButton(self._tr("out.btn_choose"), self.out_box)
        out_row.addWidget(self.edit_out)
        out_row.addWidget(self.btn_out)
        sep_lay.addWidget(self.out_box)
        self.btn_out.clicked.connect(self._choose_out_dir)

        # --- 合成页（人声＋伴奏回混，纯 DSP 不加载模型）---
        mix_lay = QVBoxLayout(self.mix_page)
        mix_lay.setContentsMargins(0, 0, 0, 0)
        mix_lay.setSpacing(14)
        self._build_mix_page(mix_lay)
        self.stack.addWidget(self.sep_page)
        self.stack.addWidget(self.mix_page)
        self.stack.addWidget(self.settings_page)
        root.addWidget(self.stack, 1)

        # --- 操作区 ---
        self.footer = QWidget(central)
        action_row = QHBoxLayout(self.footer)
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(10)
        self.btn_start = QPushButton(self._tr("action.btn_start_sep"), central)
        self.btn_start.setObjectName("primary")
        self.btn_cancel = QPushButton(self._tr("action.btn_cancel"), central)
        self.btn_cancel.setObjectName("quiet")
        self.btn_cancel.setEnabled(False)
        self.check_minimize_tray = QCheckBox(self._tr("action.check_tray"), central)
        self.btn_start.clicked.connect(self._start_clicked)
        self.btn_cancel.clicked.connect(self._cancel_clicked)

        self.progress = QProgressBar(central)
        self.progress.setEnabled(False)
        self.progress.hide()

        self.label_status = QLabel(self._tr("status.ready_sep"), central)
        self.label_status.setObjectName("status")
        self.label_status.setWordWrap(True)
        self.combo_lang = QComboBox(central)
        for code, label in LANG_CHOICES:
            self.combo_lang.addItem(label, code)
        self.combo_lang.setToolTip(self._tr("status.lang_tooltip"))
        self._select_data(self.combo_lang, self._lang)
        self.combo_lang.currentIndexChanged.connect(self._on_lang_changed)
        # 「查看日志」：模型下载/CUDA 安装失败只有一行标签写得下，完整原因在日志里，
        # 设置页提供固定日志入口。
        self.btn_open_log = QPushButton(self._tr("status.btn_open_log"), central)
        self._refresh_log_button_tooltip()
        self.btn_open_log.clicked.connect(self._open_log_dir)

        action_row.addWidget(self.label_status, 1)
        action_row.addWidget(self.progress, 1)
        action_row.addWidget(self.btn_cancel)
        action_row.addWidget(self.btn_start)
        self.btn_cancel.hide()
        root.addWidget(self.footer)
        self._build_settings()
        for button in (self.btn_clear, self.btn_remove, self.mix_btn_clear, self.mix_btn_remove):
            button.setObjectName("quiet")
        for button in (self.btn_add_files, self.mix_btn_add_files):
            button.setObjectName("add")
        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.PointingHandCursor)
        self.setCentralWidget(central)

        # 控件全部就绪后再挂联动（信号回调里会引用 btn_start/label_status 等）
        self.mode_tabs.currentChanged.connect(self._on_mode_changed)
        self.combo_model.currentIndexChanged.connect(self._refresh_model_banner)
        self._refresh_models_ui()
        self._setup_shortcuts()
        self._setup_tray()

    def _refresh_log_button_tooltip(self) -> None:
        # 绝对路径不进单行标签（会把「推理引擎」那行撑坏），只放 tooltip：
        # 悬停即可知道日志文件在哪，看不见的屏幕阅读器也有无障碍描述
        tip = self._tr("status.log_tooltip")
        if log_file := _log_file_text():
            tip += self._tr("status.log_file_line", path=log_file)
        self.btn_open_log.setToolTip(tip)
        self.btn_open_log.setAccessibleDescription(tip)

    def _on_lang_changed(self) -> None:
        code = self.combo_lang.currentData()
        if not code or code == self._lang:
            return
        self._lang = str(code)
        self.settings.setValue("language", self._lang)
        app = QApplication.instance()
        if app is not None:
            apply_font(app, self._lang)
        self._retranslate_ui()

    def _retranslate_ui(self) -> None:
        """热切换界面语言：刷新全部静态与动态控件，保留当前表单选中值。"""
        self.setWindowTitle(self._tr("window.title", version=__version__))

        # 分离页
        self.file_box.setTitle(self._tr("sep.files_box"))
        self.drop_hint.setText(self._tr("sep.drop_hint"))
        self.btn_add_files.setText(self._tr("sep.btn_add_files"))
        self.btn_add_folder.setText(self._tr("sep.btn_add_folder"))
        self.btn_remove.setText(self._tr("sep.btn_remove"))
        self.btn_clear.setText(self._tr("sep.btn_clear"))

        self.param_box.setTitle(self._tr("sep.param_box"))
        self.lbl_model.setText(self._tr("sep.label_model"))
        self.lbl_device.setText(self._tr("sep.label_device"))
        self.lbl_format.setText(self._tr("sep.label_format"))
        self.lbl_pcm.setText(self._tr("sep.label_pcm"))
        self.lbl_bigshifts.setText(self._tr("sep.label_bigshifts"))
        self.lbl_batch.setText(self._tr("sep.label_batch"))
        self.spin_batch.setSpecialValueText(self._tr("sep.batch_default"))
        self.check_tta.setText(self._tr("sep.check_tta"))
        self.btn_hw_guide.setText(self._tr("model.btn_hw_guide"))

        self.models_box.setTitle(self._tr("models.box"))
        self.btn_import_model.setText(self._tr("custom.btn_import"))
        self.engine_box.setTitle(self._tr("engine.box"))
        self.label_engine_hint.setText(self._tr("engine.hint"))
        self.btn_about_license.setText(self._tr("about.btn_license"))
        self.update_policy_label.setText(self._tr("update.policy_label"))
        for i in range(self.combo_update_mode.count()):
            code = str(self.combo_update_mode.itemData(i) or "notify")
            self.combo_update_mode.setItemText(i, self._tr(f"update.mode_{code}"))
        self.btn_update_banner_dismiss.setText(self._tr("update.btn_later"))
        self._refresh_update_ui()
        self.out_box.setTitle(self._tr("out.box"))
        self.edit_out.setPlaceholderText(self._tr("out.placeholder"))
        self.btn_out.setText(self._tr("out.btn_choose"))

        # 合成页
        self.mix_file_box.setTitle(self._tr("mix.files_box"))
        self.mix_drop_hint.setText(self._tr("mix.drop_hint"))
        self.mix_btn_add_files.setText(self._tr("mix.btn_add_files"))
        self.mix_btn_add_folder.setText(self._tr("sep.btn_add_folder"))
        self.mix_btn_remove.setText(self._tr("sep.btn_remove"))
        self.mix_btn_clear.setText(self._tr("sep.btn_clear"))
        self.mix_param_box.setTitle(self._tr("mix.param_box"))
        self.mix_lbl_vocal_gain.setText(self._tr("mix.label_vocal_gain"))
        self.mix_lbl_inst_gain.setText(self._tr("mix.label_inst_gain"))
        labels = (self.mix_lbl_vocal_gain, self.mix_lbl_inst_gain)
        for slider, label in zip(self.gain_sliders, labels, strict=True):
            slider.setAccessibleName(label.text())
        self.mix_lbl_format.setText(self._tr("sep.label_format"))
        self.mix_lbl_pcm.setText(self._tr("sep.label_pcm"))
        self.check_normalize.setText(self._tr("mix.check_normalize"))
        self.mix_out_box.setTitle(self._tr("out.box"))
        self.mix_edit_out.setPlaceholderText(self._tr("out.placeholder"))
        self.mix_btn_out.setText(self._tr("out.btn_choose"))
        if not self._busy and self._mix_files:
            self._mix_rebuild_list()

        # 操作区与状态栏
        combine = self.mode_tabs.currentIndex() == MODE_COMBINE
        for i, key in enumerate(("mode.separate", "mode.combine", "mode.settings")):
            label = self._tr(key)
            self.mode_tabs.setTabToolTip(i, label)
            self.mode_tabs.setAccessibleTabName(i, label)
        self.preferences_box.setTitle(self._tr("settings.general"))
        self.advanced_box.setTitle(self._tr("settings.advanced"))
        self.language_label.setText(self._tr("settings.language"))
        self.device_note.setText(self._tr(self._device_note_key))
        self.advanced_note.setText(self._tr("settings.note"))
        self.btn_start.setText(
            self._tr("action.btn_start_mix" if combine else "action.btn_start_sep")
        )
        self.btn_cancel.setText(self._tr("action.btn_cancel"))
        self.check_minimize_tray.setText(self._tr("action.check_tray"))
        self.combo_lang.setToolTip(self._tr("status.lang_tooltip"))
        self.btn_open_log.setText(self._tr("status.btn_open_log"))
        self._refresh_log_button_tooltip()

        if not self._busy:
            ready_texts = {
                tr("status.ready_sep", LANG_ZH), tr("status.ready_sep", LANG_EN),
                tr("status.ready_mix", LANG_ZH), tr("status.ready_mix", LANG_EN),
                tr("status.ready", LANG_ZH), tr("status.ready", LANG_EN),
            }
            if self.label_status.text() in ready_texts:
                self.label_status.setText(
                    self._tr("status.ready_mix" if combine else "status.ready_sep")
                )

        # 分离页预检拒绝项同步刷新语言
        for p in self._rejected_paths:
            self._set_item_state(p, _PREFIX_BAD, self._tr("item.unsupported"))

        # 模型列表、提示条与硬件推荐表 & 推理引擎区（下载中保留进度但刷新取消按钮与 worker 语言）
        dl_running = self._is_thread_running(getattr(self, "_dl_thread", None))
        cuda_running = self._is_thread_running(getattr(self, "_cuda_thread", None))
        upd_dl_running = self._is_thread_running(getattr(self, "_upd_dl_thread", None))
        self._refresh_models_ui(update_banner=not dl_running)
        if dl_running:
            if getattr(self, "_dl_worker", None) is not None:
                self._dl_worker.lang = self._lang
            self.btn_download.setText(self._tr("banner.btn_cancel"))
            if self._dl_cancelling:
                self.label_banner.setText(self._tr("banner.cancelling"))
        else:
            self.btn_download.setText(self._tr("banner.btn_download"))
        if cuda_running:
            if getattr(self, "_cuda_worker", None) is not None:
                self._cuda_worker.lang = self._lang
            self.btn_cuda.setText(self._tr("banner.btn_cancel"))
            if self._cuda_cancelling:
                self.label_engine.setText(self._tr("banner.cancelling"))
        else:
            self._refresh_engine_status()
        if upd_dl_running and getattr(self, "_upd_dl_worker", None) is not None:
            self._upd_dl_worker.lang = self._lang
        self._sync_action_state()

        # 托盘菜单
        if self._tray is not None:
            self._tray.setToolTip(self._tr("tray.tooltip"))
        if self._tray_act_show is not None:
            self._tray_act_show.setText(self._tr("tray.show"))
        if self._tray_act_quit is not None:
            self._tray_act_quit.setText(self._tr("tray.quit"))

    @staticmethod
    def _field_pair(layout, first, control, second, other):
        row = QHBoxLayout()
        row.setSpacing(12)
        for label, widget in ((first, control), (second, other)):
            column = QVBoxLayout()
            column.setSpacing(7)
            column.addWidget(label)
            column.addWidget(widget)
            row.addLayout(column, 1)
        layout.addLayout(row)

    def _build_settings(self):
        outer = QVBoxLayout(self.settings_page)
        outer.setContentsMargins(0, 0, 0, 0)
        self.settings_scroll = QScrollArea(self.settings_page)
        self.settings_scroll.setObjectName("settingsScroll")
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget(self.settings_scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(14)
        row = QHBoxLayout()
        row.setSpacing(16)
        layout.addLayout(row)
        self.preferences_box = QGroupBox(self._tr("settings.general"))
        self.advanced_box = QGroupBox(self._tr("settings.advanced"))
        row.addWidget(self.preferences_box, 1)
        row.addWidget(self.advanced_box, 1)
        general = QVBoxLayout(self.preferences_box)
        advanced = QVBoxLayout(self.advanced_box)
        for panel in (general, advanced):
            panel.setContentsMargins(18, 18, 18, 18)
            panel.setSpacing(14)
        self.language_label = QLabel(self._tr("settings.language"))
        general.addWidget(self.language_label)
        general.addWidget(self.combo_lang)
        general.addWidget(self.check_minimize_tray)
        self.update_policy_label = QLabel(self._tr("update.policy_label"))
        general.addWidget(self.update_policy_label)
        self.combo_update_mode = QComboBox(self.preferences_box)
        for mode_code in UPDATE_MODES:
            self.combo_update_mode.addItem(self._tr(f"update.mode_{mode_code}"), mode_code)
        general.addWidget(self.combo_update_mode)
        upd_btn_row = QHBoxLayout()
        upd_btn_row.setSpacing(8)
        self.btn_check_update = QPushButton(self._tr("update.btn_check"), self.preferences_box)
        self.btn_check_update.clicked.connect(self._check_update_manual)
        self.btn_update_action = QPushButton(self.preferences_box)
        self.btn_update_action.setObjectName("add")
        self.btn_update_action.clicked.connect(self._apply_or_download_update)
        self.btn_update_action.hide()
        self.btn_update_cancel = QPushButton(self._tr("update.btn_cancel"), self.preferences_box)
        self.btn_update_cancel.setObjectName("quiet")
        self.btn_update_cancel.clicked.connect(self._cancel_update_download)
        self.btn_update_cancel.hide()
        upd_btn_row.addWidget(self.btn_check_update)
        upd_btn_row.addWidget(self.btn_update_action)
        upd_btn_row.addWidget(self.btn_update_cancel)
        upd_btn_row.addStretch()
        general.addLayout(upd_btn_row)
        self.label_update_status = QLabel(self.preferences_box)
        self.label_update_status.setObjectName("note")
        self.label_update_status.setWordWrap(True)
        general.addWidget(self.label_update_status)
        general.addStretch()
        general.addWidget(self.btn_open_log, 0, Qt.AlignLeft)
        self._refresh_update_ui()
        advanced.addWidget(self.lbl_device)
        advanced.addWidget(self.combo_device)
        self.device_note = QLabel(self._tr("engine.switched"))
        self.device_note.setObjectName("note")
        self.device_note.setWordWrap(True)
        self.device_note.hide()
        advanced.addWidget(self.device_note)
        self._field_pair(advanced, self.lbl_bigshifts, self.spin_bigshifts,
                         self.lbl_batch, self.spin_batch)
        advanced.addWidget(self.check_tta)
        self.advanced_note = QLabel(self._tr("settings.note"))
        self.advanced_note.setObjectName("note")
        self.advanced_note.setWordWrap(True)
        advanced.addWidget(self.advanced_note)
        advanced.addStretch()

        # --- 模型管理与硬件性能推荐矩阵 ---
        self.models_box = QGroupBox(self._tr("models.box"), content)
        models_lay = QVBoxLayout(self.models_box)
        models_lay.setContentsMargins(18, 18, 18, 16)
        models_lay.setSpacing(10)
        models_top = QHBoxLayout()
        self.label_hw_env = QLabel(self.models_box)
        self.label_hw_env.setObjectName("note")
        self.label_hw_env.setWordWrap(True)
        self.btn_import_model = QPushButton(self._tr("custom.btn_import"), self.models_box)
        self.btn_import_model.setObjectName("add")
        self.btn_import_model.clicked.connect(self._import_custom_model_clicked)
        models_top.addWidget(self.label_hw_env, 1)
        models_top.addWidget(self.btn_import_model)
        models_lay.addLayout(models_top)
        self.label_models_dl = QLabel(self.models_box)
        self.label_models_dl.setObjectName("note")
        self.label_models_dl.setWordWrap(True)
        self.label_models_dl.hide()
        models_lay.addWidget(self.label_models_dl)
        self.table_models = QTableWidget(len(MODEL_ORDER), 5, self.models_box)
        self.table_models.setObjectName("modelsTable")
        self.table_models.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_models.setSelectionMode(QAbstractItemView.NoSelection)
        self.table_models.setFocusPolicy(Qt.NoFocus)
        self.table_models.verticalHeader().setVisible(False)
        self.table_models.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table_models.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        hdr = self.table_models.horizontalHeader()
        hdr.setHighlightSections(False)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.Fixed)
        self.table_models.setColumnWidth(4, 96)
        models_lay.addWidget(self.table_models)
        layout.addWidget(self.models_box)
        layout.addWidget(self.engine_box)

        # --- 关于页脚（极简版权与开源许可入口）---
        about_row = QHBoxLayout()
        about_row.setContentsMargins(4, 2, 4, 2)
        about_row.setSpacing(8)
        self.label_about = QLabel(f"uvr-lite v{__version__} · MIT", content)
        self.label_about.setObjectName("note")
        self.btn_about_github = QPushButton("GitHub", content)
        self.btn_about_github.setObjectName("quiet")
        self.btn_about_github.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(f"https://github.com/{GITHUB_REPO}"))
        )
        self.btn_about_license = QPushButton(self._tr("about.btn_license"), content)
        self.btn_about_license.setObjectName("quiet")
        self.btn_about_license.clicked.connect(self._show_license_dialog)
        about_row.addWidget(self.label_about)
        about_row.addStretch()
        about_row.addWidget(self.btn_about_github)
        about_row.addWidget(self.btn_about_license)
        layout.addLayout(about_row)

        layout.addStretch()
        self.settings_scroll.setWidget(content)
        outer.addWidget(self.settings_scroll)

    def _show_license_dialog(self) -> None:
        """打开轻量只读开源许可弹窗。"""
        text = self._tr("about.license_missing")
        for candidate in (
            Path(__file__).resolve().parents[2] / "LICENSE",
            repo_root() / "LICENSE",
        ):
            if candidate.is_file():
                try:
                    text = candidate.read_text(encoding="utf-8")
                    break
                except OSError:
                    pass
        dlg = QDialog(self)
        dlg.setWindowTitle(self._tr("about.license_title"))
        dlg.resize(560, 420)
        lay = QVBoxLayout(dlg)
        view = QPlainTextEdit(dlg)
        view.setReadOnly(True)
        view.setPlainText(text)
        lay.addWidget(view, 1)
        btn_ok = QPushButton(self._tr("msg.btn_ok"), dlg)
        btn_ok.setObjectName("primary")
        btn_ok.clicked.connect(dlg.accept)
        lay.addWidget(btn_ok, 0, Qt.AlignRight)
        dlg.exec()

    def _setup_shortcuts(self) -> None:
        """常用快捷键：Ctrl+O 添加文件，Delete 移除队列选中项。"""
        sc_open = QShortcut(QKeySequence.StandardKey.Open, self)
        sc_open.activated.connect(self._on_shortcut_open)
        sc_del_sep = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.list_files)
        sc_del_sep.setContext(Qt.ShortcutContext.WidgetShortcut)
        sc_del_sep.activated.connect(lambda: None if self._busy else self._remove_selected())
        sc_del_mix = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.mix_list)
        sc_del_mix.setContext(Qt.ShortcutContext.WidgetShortcut)
        sc_del_mix.activated.connect(lambda: None if self._busy else self._mix_remove_selected())
        self._shortcuts = (sc_open, sc_del_sep, sc_del_mix)

    def _on_shortcut_open(self) -> None:
        if self._busy:
            return
        idx = self.mode_tabs.currentIndex()
        if idx == MODE_SEPARATE:
            self._add_files_dialog()
        elif idx == MODE_COMBINE:
            self._mix_add_files_dialog()

    def _on_queue_item_double_clicked(self, item: QListWidgetItem) -> None:
        out = item.data(_ROLE_OUTPUT)
        if out:
            reveal_in_explorer(Path(str(out)))

    def _show_queue_context_menu(self, list_widget: QListWidget, pos, *, is_mix: bool) -> None:
        item = list_widget.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        out = item.data(_ROLE_OUTPUT)
        if out:
            out_path = Path(str(out))
            act_rev = menu.addAction(self._tr("menu.reveal_output"))
            act_rev.triggered.connect(lambda _=False, p=out_path: reveal_in_explorer(p))
            act_open = menu.addAction(self._tr("menu.open_output"))
            act_open.triggered.connect(
                lambda _=False, p=str(out_path): QDesktopServices.openUrl(QUrl.fromLocalFile(p))
            )
        src = item.data(Qt.UserRole)
        if src:
            src_path = Path(str(src))
            act_src = menu.addAction(self._tr("menu.reveal_source"))
            act_src.triggered.connect(lambda _=False, p=src_path: reveal_in_explorer(p))
        if not self._busy:
            if not menu.isEmpty():
                menu.addSeparator()
            act_rm = menu.addAction(self._tr("sep.btn_remove"))

            def _do_remove(_=False):
                if not item.isSelected():
                    item.setSelected(True)
                if is_mix:
                    self._mix_remove_selected()
                else:
                    self._remove_selected()

            act_rm.triggered.connect(_do_remove)
        if not menu.isEmpty():
            menu.exec(list_widget.viewport().mapToGlobal(pos))

    def intake_external_paths(self, raw_paths: list[str]) -> int:
        """接纳命令行或单实例唤醒传入的音频路径/目录，切到分离页并入列。"""
        if self._busy or not raw_paths:
            return 0
        found: list[Path] = []
        for raw in raw_paths:
            p = Path(raw)
            if p.is_dir():
                try:
                    found.extend(scan_audio_files(p))
                except OSError:
                    continue
            elif p.is_file() and is_audio(p):
                found.append(p)
        if not found:
            return 0
        if self.mode_tabs.currentIndex() != MODE_SEPARATE:
            self.mode_tabs.setCurrentIndex(MODE_SEPARATE)
        return self._add_paths(found)

    def _on_activate_requested(self, raw_paths: list[str]) -> None:
        self._restore_from_tray()
        if raw_paths and not self._busy:
            self.intake_external_paths(raw_paths)

    def _build_mix_page(self, lay: QVBoxLayout) -> None:
        """合成页：音轨列表（自动配对）+ 增益/格式参数 + 输出目录。"""
        self.mix_file_box = QGroupBox(self._tr("mix.files_box"), self.mix_page)
        self.mix_file_box.setObjectName("files")
        fl = QVBoxLayout(self.mix_file_box)
        fl.setContentsMargins(18, 18, 18, 17)
        fl.setSpacing(8)
        self.mix_stack = QStackedWidget(self.mix_file_box)
        self.mix_stack.setMinimumHeight(170)
        self.mix_drop_hint = DropZone(self._tr("mix.drop_hint"), self.mix_stack)
        self.mix_drop_hint.clicked.connect(self._mix_add_files_dialog)
        self.mix_list = ToggleSelectList(self.mix_stack)
        self.mix_list.setIconSize(QSize(16, 16))
        self.mix_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.mix_list.customContextMenuRequested.connect(
            lambda pos: self._show_queue_context_menu(self.mix_list, pos, is_mix=True)
        )
        self.mix_list.itemDoubleClicked.connect(self._on_queue_item_double_clicked)
        self.mix_stack.addWidget(self.mix_drop_hint)
        self.mix_stack.addWidget(self.mix_list)
        fl.addWidget(self.mix_stack, 1)
        btn_row = QHBoxLayout()
        self.mix_btn_add_files = QPushButton(self._tr("mix.btn_add_files"), self.mix_file_box)
        self.mix_btn_add_folder = QPushButton(self._tr("sep.btn_add_folder"), self.mix_file_box)
        self.mix_btn_remove = QPushButton(self._tr("sep.btn_remove"), self.mix_file_box)
        self.mix_btn_clear = QPushButton(self._tr("sep.btn_clear"), self.mix_file_box)
        for b in (self.mix_btn_add_files, self.mix_btn_add_folder,
                  self.mix_btn_remove, self.mix_btn_clear):
            btn_row.addWidget(b)
        btn_row.insertStretch(2, 1)
        fl.addLayout(btn_row)
        self.mix_btn_add_files.clicked.connect(self._mix_add_files_dialog)
        self.mix_btn_add_folder.clicked.connect(self._mix_add_folder_dialog)
        self.mix_btn_remove.clicked.connect(self._mix_remove_selected)
        self.mix_btn_clear.clicked.connect(self._mix_clear_list)
        workspace = QHBoxLayout()
        workspace.setSpacing(16)
        lay.addLayout(workspace, 1)
        workspace.addWidget(self.mix_file_box, 3)

        self.mix_param_box = QGroupBox(self._tr("mix.param_box"), self.mix_page)
        form = QVBoxLayout(self.mix_param_box)
        form.setContentsMargins(18, 18, 18, 17)
        form.setSpacing(10)
        self.spin_vocal_gain = QDoubleSpinBox(self.mix_param_box)
        self.spin_vocal_gain.setRange(0.0, 4.0)
        self.spin_vocal_gain.setSingleStep(0.05)
        self.spin_vocal_gain.setDecimals(2)
        self.spin_vocal_gain.setValue(1.0)
        self.spin_inst_gain = QDoubleSpinBox(self.mix_param_box)
        self.spin_inst_gain.setRange(0.0, 4.0)
        self.spin_inst_gain.setSingleStep(0.05)
        self.spin_inst_gain.setDecimals(2)
        self.spin_inst_gain.setValue(1.0)
        self.mix_combo_format = QComboBox(self.mix_param_box)
        self.mix_combo_format.addItems(FORMAT_CHOICES)
        self.mix_combo_format.currentTextChanged.connect(self._sync_pcm_enabled)
        self.mix_combo_pcm = QComboBox(self.mix_param_box)
        self.mix_combo_pcm.addItems(["24", "16"])
        self.check_normalize = QCheckBox(self._tr("mix.check_normalize"), self.mix_param_box)
        self.mix_lbl_vocal_gain = QLabel(self._tr("mix.label_vocal_gain"), self.mix_param_box)
        self.mix_lbl_inst_gain = QLabel(self._tr("mix.label_inst_gain"), self.mix_param_box)
        self.mix_lbl_format = QLabel(self._tr("sep.label_format"), self.mix_param_box)
        self.mix_lbl_pcm = QLabel(self._tr("sep.label_pcm"), self.mix_param_box)
        self._field_pair(form, self.mix_lbl_vocal_gain, self.spin_vocal_gain,
                         self.mix_lbl_inst_gain, self.spin_inst_gain)
        self.gain_sliders = []
        sliders = QHBoxLayout()
        sliders.setSpacing(12)
        for spin, label in ((self.spin_vocal_gain, self.mix_lbl_vocal_gain),
                            (self.spin_inst_gain, self.mix_lbl_inst_gain)):
            slider = QSlider(Qt.Horizontal, self.mix_param_box)
            slider.setAccessibleName(label.text())
            slider.setRange(0, 400)
            slider.setValue(round(spin.value() * 100))
            slider.setPageStep(5)
            slider.setCursor(Qt.PointingHandCursor)
            slider.valueChanged.connect(lambda value, target=spin: target.setValue(value / 100))
            spin.valueChanged.connect(
                lambda value, target=slider: target.setValue(round(value * 100)))
            sliders.addWidget(slider, 1)
            self.gain_sliders.append(slider)
        form.addLayout(sliders)
        form.addWidget(self.check_normalize)
        form.addStretch()
        self._field_pair(form, self.mix_lbl_format, self.mix_combo_format,
                         self.mix_lbl_pcm, self.mix_combo_pcm)
        workspace.addWidget(self.mix_param_box, 2)

        self.mix_out_box = QGroupBox(self._tr("out.box"), self.mix_page)
        out_row = QHBoxLayout(self.mix_out_box)
        out_row.setContentsMargins(18, 18, 18, 17)
        self.mix_edit_out = QLineEdit(self.mix_out_box)
        self.mix_edit_out.setPlaceholderText(self._tr("out.placeholder"))
        self.mix_btn_out = QPushButton(self._tr("out.btn_choose"), self.mix_out_box)
        out_row.addWidget(self.mix_edit_out)
        out_row.addWidget(self.mix_btn_out)
        lay.addWidget(self.mix_out_box)
        self.mix_btn_out.clicked.connect(self._mix_choose_out_dir)

    # ---------- 文件列表操作 ----------

    def _add_paths(self, paths: list[Path]) -> int:
        """去重追加路径并重建列表；返回本次新增条数（供调用方拼状态栏文案）。"""
        new = dedup_paths(self._paths + paths)
        added = len(new) - len(self._paths)
        self._paths = new
        self._rebuild_list()
        self.label_status.setText(
            self._tr("status.added_files", added=added, total=len(self._paths))
        )
        return added

    def _rebuild_list(self) -> None:
        """按 self._paths 重建列表项（行与 _paths 一一对应，状态前缀保留基础名）。"""
        self._rejected_paths.clear()
        self.list_files.clear()
        for p in self._paths:
            item = QListWidgetItem(p.name, self.list_files)
            item.setData(Qt.UserRole, str(p))
        self.file_stack.setCurrentWidget(
            self.list_files if self._paths else self.drop_hint)

    def _find_sep_item(self, path: Path) -> QListWidgetItem | None:
        target = str(path)
        for i in range(self.list_files.count()):
            item = self.list_files.item(i)
            if item.data(Qt.UserRole) == target:
                return item
        return None

    def _set_item_state(
        self, path: Path, prefix: str, note: str = "", icon: QIcon | None = None,
    ) -> QListWidgetItem | None:
        """更新列表中某文件的显示：icon 用于排队/动态沙漏，prefix 用于 ✓/✗。"""
        item = self._find_sep_item(path)
        if item is None:
            return None
        base = Path(str(path)).name
        item.setText(f"{prefix}{base}{note}")
        item.setIcon(icon if icon is not None else QIcon())
        if icon is None and item is self._active_item:
            self._active_item = None
        return item

    def _set_active_item(self, item: QListWidgetItem | None) -> None:
        """切换当前正在推理/合成的列表项并重置沙漏翻转帧。"""
        self._active_item = item
        self._anim_frame = 0
        if item is not None:
            _, frames = _hourglass_icons()
            item.setIcon(frames[0])

    def _tick_hourglass(self) -> None:
        if not self._busy or self._active_item is None:
            return
        _, frames = _hourglass_icons()
        self._anim_frame = (self._anim_frame + 1) % len(frames)
        self._active_item.setIcon(frames[self._anim_frame])

    def _clear_pending_icons(self, job_mode: str) -> None:
        """取消或收尾时清理尚未完成项的沙漏图标，避免停留在静态沙漏。"""
        self._active_item = None
        if job_mode == "mix":
            for row in range(self.mix_list.count()):
                item = self.mix_list.item(row)
                if item is not None and not item.icon().isNull():
                    self._set_mix_item_state(row, _PREFIX_OK)
        else:
            for i in range(self.list_files.count()):
                item = self.list_files.item(i)
                if item is not None and not item.icon().isNull():
                    item.setIcon(QIcon())

    def _add_files_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, self._tr("dialog.add_audio_title"), str(self.settings.value("last_dir", "")),
            self._tr("dialog.audio_filter"),
        )
        if files:
            added = self._add_paths([Path(f) for f in files])
            if not added:
                self.label_status.setText(
                    self._tr("status.no_new_files", total=len(self._paths))
                )
            self.settings.setValue("last_dir", str(Path(files[0]).resolve().parent))

    def _add_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, self._tr("dialog.add_folder_title"), str(self.settings.value("last_dir", "")))
        if folder:
            try:
                found = scan_audio_files(Path(folder))
            except OSError:
                # 不可读目录：异常不能冒到 Qt 事件循环里被吞掉，用户会以为按钮没反应
                self.label_status.setText(
                    self._tr("status.folder_unreadable", name=Path(folder).name))
                return
            if not found:
                self.label_status.setText(self._tr("status.folder_no_audio"))
                return
            added = self._add_paths(found)
            if not added:
                self.label_status.setText(
                    self._tr("status.no_new_files", total=len(self._paths)))
            self.settings.setValue("last_dir", str(Path(folder).resolve()))

    def _remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.list_files.selectedIndexes()}, reverse=True)
        for r in rows:
            del self._paths[r]
        self._rebuild_list()

    def _clear_list(self) -> None:
        self._paths.clear()
        self._rebuild_list()

    def _choose_out_dir(self) -> None:
        start = self.edit_out.text() or str(self.settings.value("last_dir", ""))
        folder = QFileDialog.getExistingDirectory(self, self._tr("dialog.out_dir_title"), start)
        if folder:
            self.edit_out.setText(folder)

    # ---------- 合成列表操作（文件池 → 每次重建自动配对） ----------

    def _mix_add_paths(self, paths: list[Path]) -> int:
        """去重追加音轨并重建配对列表；返回新增条数（供调用方拼状态栏文案）。"""
        new = dedup_paths(self._mix_files + paths)
        added = len(new) - len(self._mix_files)
        self._mix_files = new
        self._mix_rebuild_list()
        return added

    def _mix_rebuild_list(self) -> None:
        """按当前文件池重新配对并重建列表：成对、缺另一半、非分离音轨。

        ignored 也要出行，否则拖入普通 song.mp3 会「已添加」但列表空白，
        文件还留在池里删不掉。这类行不是可合成的一对。
        """
        result = pair_stems(self._mix_files)
        self._mix_pairs = result.pairs
        self._mix_unmatched = result.unmatched
        self._mix_ignored = list(result.ignored)
        self.mix_list.clear()
        self._mix_row_paths = []
        for pair in self._mix_pairs:
            base = self._mix_pair_label(pair)
            item = QListWidgetItem(f"{_PREFIX_OK}{base}", self.mix_list)
            item.setData(Qt.UserRole, str(pair.vocals))
            item.setData(Qt.UserRole + 1, base)  # 无前缀原文，用于状态切换
            self._mix_row_paths.append([pair.vocals, pair.instrumental])
        for p in self._mix_unmatched:
            split = split_stem(p)
            missing_key = (
                "mix.missing_inst" if split is not None and split[1] == "vocals"
                else "mix.missing_vocals"
            )
            base = self._tr("mix.item_unmatched", name=p.name, missing=self._tr(missing_key))
            item = QListWidgetItem(f"{_PREFIX_BAD}{base}", self.mix_list)
            item.setData(Qt.UserRole, str(p))
            item.setData(Qt.UserRole + 1, base)
            self._mix_row_paths.append([p])
        for p in self._mix_ignored:
            base = self._tr("mix.item_ignored", name=p.name)
            item = QListWidgetItem(f"{_PREFIX_BAD}{base}", self.mix_list)
            item.setData(Qt.UserRole, str(p))
            item.setData(Qt.UserRole + 1, base)
            self._mix_row_paths.append([p])
        self.mix_stack.setCurrentWidget(
            self.mix_list if self._mix_files else self.mix_drop_hint)

    def _mix_pair_label(self, pair: StemPair) -> str:
        split = split_stem(pair.vocals)
        base = split[0] if split is not None else pair.vocals.stem
        return self._tr(
            "mix.pair_label",
            base=base, vocals=pair.vocals.name, inst=pair.instrumental.name,
        )

    def _set_mix_item_state(
        self, row: int, prefix: str, note: str = "", icon: QIcon | None = None,
    ) -> QListWidgetItem | None:
        """切换合成列表某一行的状态前缀/图标（保留无前缀原文，避免前缀叠加）。"""
        if not (0 <= row < self.mix_list.count()):
            return None
        item = self.mix_list.item(row)
        base = item.data(Qt.UserRole + 1) or item.text()
        item.setText(f"{prefix}{base}{note}")
        item.setIcon(icon if icon is not None else QIcon())
        if icon is None and item is self._active_item:
            self._active_item = None
        return item

    def _mix_report_added(self, added: int) -> None:
        if added:
            self.label_status.setText(
                self._tr("status.mix_added", added=added, pairs=len(self._mix_pairs)))
        else:
            self.label_status.setText(
                self._tr("status.mix_no_new", pairs=len(self._mix_pairs)))

    def _mix_add_files_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, self._tr("dialog.mix_files_title"),
            str(self.settings.value("mix_last_dir", "")),
            self._tr("dialog.audio_filter"),
        )
        if files:
            added = self._mix_add_paths([Path(f) for f in files])
            self._mix_report_added(added)
            self.settings.setValue("mix_last_dir", str(Path(files[0]).resolve().parent))

    def _mix_add_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, self._tr("dialog.mix_folder_title"),
            str(self.settings.value("mix_last_dir", "")))
        if not folder:
            return
        try:
            result = find_stem_pairs(Path(folder))
        except OSError:
            # 不可读目录不能把异常冒到 Qt 事件循环（与分离页同款处理）
            self.label_status.setText(
                self._tr("status.folder_unreadable", name=Path(folder).name))
            return
        if not result.pairs and not result.unmatched and not result.ignored:
            self.label_status.setText(self._tr("status.mix_folder_empty"))
            return
        paths = (
            [p.vocals for p in result.pairs]
            + [p.instrumental for p in result.pairs]
            + list(result.unmatched)
            + list(result.ignored)
        )
        added = self._mix_add_paths(paths)
        self.settings.setValue("mix_last_dir", str(Path(folder).resolve()))
        self._mix_report_added(added)

    def _mix_remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.mix_list.selectedIndexes()}, reverse=True)
        if not rows:
            return
        drop: set[Path] = set()
        for r in rows:
            drop.update(self._mix_row_paths[r])
        self._mix_files = [p for p in self._mix_files if p not in drop]
        self._mix_rebuild_list()

    def _mix_clear_list(self) -> None:
        self._mix_files.clear()
        self._mix_rebuild_list()

    def _mix_choose_out_dir(self) -> None:
        start = self.mix_edit_out.text() or str(self.settings.value("mix_last_dir", ""))
        folder = QFileDialog.getExistingDirectory(self, self._tr("dialog.out_dir_title"), start)
        if folder:
            self.mix_edit_out.setText(folder)

    # ---------- 拖拽 ----------

    def dragEnterEvent(self, event) -> None:
        if self._busy:
            event.ignore()
            return
        if event.mimeData().hasUrls():
            self._set_drop_target(True)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self._set_drop_target(False)
        event.accept()

    def dropEvent(self, event) -> None:
        """按当前功能页分流拖入项：分离页进分离队列，合成页进配对池。

        每一项分流：目录走 scan_audio_files（与「选择文件夹」同一条路），
        文件走 is_audio 过滤。修前只收 is_file() 的项，拖入目录既不扫描也无
        反馈——用户看不出是没处理还是程序坏了。现在目录与文件混拖也能全部入列
        （跨文件夹去重交给 _add_paths）。非本地 URL（http/ftp 等）的
        toLocalFile() 是空串，Path("") 会被当成当前目录扫进去，必须先按
        isLocalFile() 过滤掉。
        """
        self._set_drop_target(False)
        if self._busy:
            event.ignore()
            return
        if self.stack.currentWidget() is self.mix_page:
            self._drop_to_mix(event)
            return
        files, empty_dirs, failed_dirs, ignored, ncm_count, local_items = (
            self._scan_dropped(event)
        )

        parts: list[str] = []
        sep = self._tr("list.sep")
        if files:
            # 列表为空时不调 _add_paths：否则会先写「已添加 0 个文件」噪音。
            # 非空时用返回值拼文案，全重复（added=0）要给「无新增」说明。
            added = self._add_paths(files)
            if added:
                parts.append(self._tr("status.added_files", added=added, total=len(self._paths)))
            else:
                parts.append(self._tr("status.no_new_files", total=len(self._paths)))
        if empty_dirs:
            names = sep.join(d.name for d in empty_dirs[:3])
            more = (
                self._tr("status.drop_more", count=len(empty_dirs))
                if len(empty_dirs) > 3 else ""
            )
            parts.append(self._tr("status.drop_empty_dirs", names=names, more=more))
        if failed_dirs:
            names = sep.join(d.name for d in failed_dirs[:3])
            more = (
                self._tr("status.drop_more", count=len(failed_dirs))
                if len(failed_dirs) > 3 else ""
            )
            parts.append(self._tr("status.drop_failed_dirs", names=names, more=more))
        if ncm_count:
            parts.append(self._tr("status.drop_ncm", count=ncm_count))
        if ignored:
            parts.append(self._tr("status.drop_ignored", count=ignored))
        if not parts and local_items:
            parts.append(self._tr("status.drop_none"))
        if parts:
            joiner = " " if self._lang == LANG_EN else ""
            self.label_status.setText(joiner.join(p.strip() for p in parts if p.strip()))

    def _scan_dropped(self, event):
        """拖放项分流（分离/合成共用）：返回 (文件, 空目录, 不可读目录, 忽略, ncm, 本地项数)。"""
        files: list[Path] = []
        empty_dirs: list[Path] = []
        failed_dirs: list[Path] = []
        ignored = 0
        ncm_count = 0
        local_items = 0
        for u in event.mimeData().urls():
            if not u.isLocalFile() or not u.toLocalFile():
                continue  # 非本地 URL 直接跳过：不计入任何扫描，也不报「没有音频」
            local_items += 1
            p = Path(u.toLocalFile())
            if p.is_dir():
                try:
                    found = scan_audio_files(p)
                except OSError:
                    # 不可读目录（PermissionError 等）：原先异常冲出 dropEvent 被
                    # Qt 打印后吞掉，用户毫无反馈——审计缺陷的原始症状
                    failed_dirs.append(p)
                    continue
                if found:
                    files.extend(found)
                else:
                    empty_dirs.append(p)
            elif p.is_file():
                if is_audio(p):
                    files.append(p)
                elif p.suffix.lower() == ".ncm":
                    ncm_count += 1
                else:
                    ignored += 1
        return files, empty_dirs, failed_dirs, ignored, ncm_count, local_items

    def _drop_to_mix(self, event) -> None:
        """合成页拖放：收集音频后交配对池，并给状态栏反馈。"""
        files, empty_dirs, failed_dirs, ignored, ncm_count, local_items = (
            self._scan_dropped(event)
        )
        parts: list[str] = []
        sep = self._tr("list.sep")
        if files:
            added = self._mix_add_paths(files)
            if added:
                parts.append(self._tr("status.drop_mix_added", added=added))
            else:
                parts.append(self._tr("status.drop_mix_no_new"))
            parts.append(self._tr("status.drop_mix_pairs", pairs=len(self._mix_pairs)))
        if empty_dirs:
            names = sep.join(d.name for d in empty_dirs[:3])
            more = (
                self._tr("status.drop_more", count=len(empty_dirs))
                if len(empty_dirs) > 3 else ""
            )
            parts.append(self._tr("status.drop_empty_dirs", names=names, more=more))
        if failed_dirs:
            names = sep.join(d.name for d in failed_dirs[:3])
            more = (
                self._tr("status.drop_more", count=len(failed_dirs))
                if len(failed_dirs) > 3 else ""
            )
            parts.append(self._tr("status.drop_failed_dirs", names=names, more=more))
        if ncm_count:
            parts.append(self._tr("status.drop_ncm", count=ncm_count))
        if ignored:
            parts.append(self._tr("status.drop_ignored", count=ignored))
        if not parts and local_items:
            parts.append(self._tr("status.drop_none"))
        if parts:
            joiner = " " if self._lang == LANG_EN else ""
            self.label_status.setText(joiner.join(p.strip() for p in parts if p.strip()))

    def _set_drop_target(self, active: bool) -> None:
        is_mix = self.stack.currentWidget() is self.mix_page
        box = self.mix_file_box if is_mix else self.file_box
        drop_zone = self.mix_drop_hint if is_mix else self.drop_hint
        box.setProperty("dragging", "true" if active else "false")
        box.style().unpolish(box)
        box.style().polish(box)
        drop_zone.set_dragging(active)

    def _sync_action_state(self) -> None:
        """集中同步底部栏与下载/开始/取消按钮的可用性，防止切换页面或并发下载错位。"""
        idx = self.mode_tabs.currentIndex()
        dl_running = self._is_thread_running(getattr(self, "_dl_thread", None))
        cuda_running = self._is_thread_running(getattr(self, "_cuda_thread", None))
        self.footer.setVisible(idx != MODE_SETTINGS or self._busy)
        self.btn_start.setVisible(not self._busy)
        self.btn_start.setEnabled(not self._busy and (idx == MODE_COMBINE or not dl_running))
        self.btn_cancel.setVisible(self._busy)
        self.btn_cancel.setEnabled(self._busy and not self._cancelling)
        self.combo_model.setEnabled(not self._busy and not dl_running)
        # 下载进行中即使 _busy 也允许点击取消下载
        self.btn_download.setEnabled((dl_running or not self._busy) and not self._dl_cancelling)
        self.btn_model_action.setEnabled(not self._busy and not dl_running)
        self.btn_import_model.setEnabled(not self._busy and not dl_running)
        for key, btn in self._table_action_btns.items():
            if dl_running and self._dl_model == key:
                btn.setEnabled(not self._dl_cancelling)
            else:
                btn.setEnabled(not self._busy and not dl_running)
        self.btn_cuda.setEnabled(
            (cuda_running or (not self._busy and self._cuda_button_allowed()))
            and not self._cuda_cancelling
        )
        upd_checking = self._is_thread_running(getattr(self, "_upd_check_thread", None))
        upd_downloading = self._is_thread_running(getattr(self, "_upd_dl_thread", None))
        self.btn_check_update.setEnabled(not upd_checking and not upd_downloading)
        self.btn_update_action.setEnabled(not upd_checking and not upd_downloading)
        self.btn_update_banner_action.setEnabled(not upd_downloading)
        self.btn_update_cancel.setEnabled(upd_downloading and not self._upd_cancelling)
        self.setAcceptDrops(not self._busy and idx != MODE_SETTINGS)

    def _sync_nav_icons(self) -> None:
        """同步顶部 3 个导航图标的选中态琥珀高亮（Fusion QTabBar 不自动用 Selected 态）。"""
        cur = self.mode_tabs.currentIndex()
        for i, (normal, selected) in enumerate(_build_nav_icons()):
            self.mode_tabs.setTabIcon(i, selected if i == cur else normal)

    def _on_mode_changed(self, index: int) -> None:
        """功能页切换：内容、图标高亮、开始按钮文案与状态提示一起换。"""
        combine = index == MODE_COMBINE
        self.stack.setCurrentIndex(index)
        self._sync_nav_icons()
        self._sync_action_state()
        if index == MODE_SETTINGS:
            return
        self._last_mode = index
        self.btn_start.setText(
            self._tr("action.btn_start_mix" if combine else "action.btn_start_sep")
        )
        if not self._busy:
            self.label_status.setText(
                self._tr("status.ready_mix" if combine else "status.ready_sep")
            )

    # ---------- 参数记忆 ----------

    def _restore_settings(self) -> None:
        s = self.settings
        saved_model = s.value("model", None)
        if saved_model is None or not str(saved_model).strip():
            model_key = "bs_revive2" if cuda_torch_installed() else DEFAULT_MODEL
        else:
            model_key = resolve_model_name(str(saved_model))
        self._select_data(self.combo_model, model_key)
        self._select_data(self.combo_device, s.value("device", "auto"))
        self._select_data(self.combo_format, s.value("format", "auto"))
        self._select_data(self.combo_pcm, str(s.value("pcm", "24")))
        self.spin_bigshifts.setValue(_settings_int(
            s.value("bigshifts", 1), 1,
            self.spin_bigshifts.minimum(), self.spin_bigshifts.maximum()))
        self.spin_batch.setValue(_settings_int(
            s.value("batch_size", 0), 0,
            self.spin_batch.minimum(), self.spin_batch.maximum()))
        self.check_tta.setChecked(_settings_flag(s.value("tta", False)))
        self.check_minimize_tray.setChecked(
            _settings_flag(s.value("minimize_to_tray", False)))
        upd_mode = str(s.value("update_mode", "notify") or "notify").strip().lower()
        self._select_data(
            self.combo_update_mode, upd_mode if upd_mode in UPDATE_MODES else "notify"
        )
        out = s.value("out_dir", "")
        if out:
            self.edit_out.setText(str(out))
        # 合成页参数（含上次所在功能页）
        mode = _settings_int(
            s.value("mode", MODE_SEPARATE), MODE_SEPARATE, 0, MODE_COMBINE)
        self._last_mode = mode
        self.mode_tabs.setCurrentIndex(mode)
        self._select_data(self.mix_combo_format, s.value("mix_format", "auto"))
        self._select_data(self.mix_combo_pcm, str(s.value("mix_pcm", "24")))
        self.spin_vocal_gain.setValue(_settings_float(
            s.value("mix_vocal_gain", 1.0), 1.0,
            self.spin_vocal_gain.minimum(), self.spin_vocal_gain.maximum()))
        self.spin_inst_gain.setValue(_settings_float(
            s.value("mix_inst_gain", 1.0), 1.0,
            self.spin_inst_gain.minimum(), self.spin_inst_gain.maximum()))
        self.check_normalize.setChecked(_settings_flag(s.value("mix_normalize", False)))
        mix_out = s.value("mix_out_dir", "")
        if mix_out:
            self.mix_edit_out.setText(str(mix_out))
        self._sync_pcm_enabled()

    def _sync_pcm_enabled(self) -> None:
        """仅无损 PCM 格式（auto/flac/wav/aiff）支持位深选择，有损格式自动禁用。"""
        if self._busy:
            return
        self.combo_pcm.setEnabled(self.combo_format.currentText() in PCM_FORMATS)
        self.mix_combo_pcm.setEnabled(self.mix_combo_format.currentText() in PCM_FORMATS)

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("model", self.combo_model.currentData())
        s.setValue("device", self.combo_device.currentText())
        s.setValue("format", self.combo_format.currentText())
        s.setValue("pcm", self.combo_pcm.currentText())
        s.setValue("bigshifts", self.spin_bigshifts.value())
        s.setValue("batch_size", self.spin_batch.value())
        s.setValue("tta", self.check_tta.isChecked())
        s.setValue("minimize_to_tray", self.check_minimize_tray.isChecked())
        s.setValue("out_dir", self.edit_out.text())
        s.setValue("mode", self._last_mode)
        s.setValue("mix_format", self.mix_combo_format.currentText())
        s.setValue("mix_pcm", self.mix_combo_pcm.currentText())
        s.setValue("mix_vocal_gain", self.spin_vocal_gain.value())
        s.setValue("mix_inst_gain", self.spin_inst_gain.value())
        s.setValue("mix_normalize", self.check_normalize.isChecked())
        s.setValue("mix_out_dir", self.mix_edit_out.text())
        s.setValue("language", self._lang)
        s.setValue("update_mode", self._update_mode())

    @staticmethod
    def _select_data(combo: QComboBox, value) -> None:
        # addItem(label, data) 的项用 data 匹配；addItems 的项无 data，回退 findText
        idx = combo.findData(value)
        if idx < 0:
            idx = combo.findText(str(value))
        if idx >= 0:
            combo.setCurrentIndex(idx)

    # ---------- 推理引擎（torch 二进制）切换 ----------

    def _on_device_changed(self) -> None:
        """设备选择 → 写 torch.ini（启动时据此加载 CPU/CUDA 版 torch）。

        仅安装场景（{base}/torch_cpu|torch_cuda 存在）生效；开发场景（用环境
        里已装的 torch）忽略。切换在下次启动时生效（torch 已在进程内加载）。

        根目录必须走 repo_root()：安装布局是 {inst}/app/uvr_lite/ui/main.py，
        按 __file__ 上推只会到 {inst}/app，而 torch_cpu/torch_cuda 在 {inst}
        下（installer/install.iss [Files]），判断会恒为假 → 切换静默失效。
        """
        base = repo_root()
        if (base / "torch_cpu").exists() or (base / "torch_cuda").exists():
            device = self.combo_device.currentText()
            if device == "cuda" and (base / "torch_cpu").is_dir() and not cuda_torch_installed():
                # 尚未安装 CUDA 引擎时不写 use=cuda，避免把 torch_cpu 从 sys.path 摘掉并误报切换成功
                self._device_note_key = "engine.cuda_missing_status"
                self.device_note.setText(self._tr(self._device_note_key))
                self.device_note.show()
                return
            try:
                (base / "torch.ini").write_text(f"use={device}\n", encoding="utf-8")
            except OSError:
                # 原先静默吞掉（只读安装目录时会发生），用户只会看到"切换没生效"
                log_exception("写 torch.ini 失败（推理引擎切换未生效）")
                return
            applied = refresh_torch_paths()
            self._device_note_key = "engine.switched_live" if applied else "engine.switched"
            self.device_note.setText(self._tr(self._device_note_key))
            self.device_note.show()

    # ---------- 模型管理、自定义导入、下载与硬件推荐 ----------

    def _model_size_mb(self, key: str, installed: bool, disk_bytes: int) -> int:
        if installed and disk_bytes > 0:
            return max(1, round(disk_bytes / 1e6))
        if is_custom_model(key):
            entry = get_custom_model(key)
            return int(entry["size_mb"]) if entry else 0
        return int(MODELS[key]["size_mb"])

    def _model_display_text(self, key: str, custom_entry: dict | None = None) -> str:
        if is_custom_model(key):
            entry = custom_entry or get_custom_model(key)
            if entry is None:
                return key
            installed = bool(entry["installed"])
            mb = max(1, int(entry["size_mb"])) if entry["size_mb"] else 1
            tag = self._tr("model.tag_installed" if installed else "model.tag_missing", mb=mb)
            name = self._tr("custom.prefix_label", name=entry["display_name"])
            return f"{name}  [{tag}]"
        installed, disk_bytes, _ = model_status(key)
        mb = self._model_size_mb(key, installed, disk_bytes)
        tag = self._tr("model.tag_installed" if installed else "model.tag_missing", mb=mb)
        return f"{model_label(key, self._lang)}  [{tag}]"

    def _refresh_models_ui(self, *, update_banner: bool = True) -> None:
        """同步模型下拉（内置 + 自定义）、当前模型硬件提示、以及设置页硬件推荐表。"""
        customs = list_custom_models()
        prev_key = str(self.combo_model.currentData() or DEFAULT_MODEL)
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        for key in MODEL_ORDER:
            self.combo_model.addItem(self._model_display_text(key), key)
        for entry in customs:
            self.combo_model.addItem(self._model_display_text(entry["key"], entry), entry["key"])
        idx = self.combo_model.findData(prev_key)
        if idx < 0:
            idx = self.combo_model.findData(DEFAULT_MODEL)
        self.combo_model.setCurrentIndex(max(0, idx))
        self.combo_model.blockSignals(False)
        self._refresh_model_banner(update_banner=update_banner)
        self._refresh_models_table(customs)

    def _refresh_models_table(self, customs: list[dict] | None = None) -> None:
        """刷新设置页「模型管理与硬件性能推荐」环境摘要与内置+自定义矩阵。"""
        if customs is None:
            customs = list_custom_models()
        cuda_installed = cuda_torch_installed()
        if cuda_uninstall_pending():
            cuda_state = self._tr("models.cuda_state_pending")
        elif cuda_installed:
            cuda_state = self._tr("models.cuda_state_installed")
        else:
            cuda_state = self._tr("models.cuda_state_missing")
        cores = os.cpu_count() or 1
        if self._gpu is not None:
            env_text = self._tr(
                "models.env_line_gpu",
                cores=cores,
                gpu=self._gpu.name,
                vram=self._gpu.vram_gb,
                cuda_state=cuda_state,
            )
        else:
            env_text = self._tr(
                "models.env_line_nogpu", cores=cores, cuda_state=cuda_state
            )
        self.label_hw_env.setText(env_text)
        self.table_models.setHorizontalHeaderLabels([
            self._tr("models.col_model"),
            self._tr("models.col_role"),
            self._tr("models.col_size"),
            self._tr("models.col_hw"),
            self._tr("models.col_action"),
        ])
        dl_running = self._is_thread_running(getattr(self, "_dl_thread", None))
        rec_key = recommended_model_key(self._gpu, cuda_installed)
        total_rows = len(MODEL_ORDER) + len(customs)
        row_h = 38
        self.table_models.setRowCount(total_rows)
        self.table_models.setFixedHeight(34 + row_h * total_rows + 4)
        self._table_action_btns.clear()

        for r, key in enumerate(MODEL_ORDER):
            self.table_models.setRowHeight(r, row_h)
            installed, disk_bytes, _ = model_status(key)
            mb = self._model_size_mb(key, installed, disk_bytes)
            name_text = model_label(key, self._lang)
            if key == rec_key:
                name_text = f"{name_text}  {self._tr('models.badge_recommended')}"
            full_hw = self._tr(f"hw.{key}")
            cells = (
                name_text,
                self._tr(f"table.{key}.role"),
                self._tr("models.size_mb", mb=mb),
                self._tr(f"table.{key}.hw"),
            )
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 0 and key == rec_key:
                    item.setForeground(QColor(TOKENS["accent"]))
                elif c == 2:
                    item.setTextAlignment(Qt.AlignCenter)
                elif c == 3:
                    item.setToolTip(full_hw)
                self.table_models.setItem(r, c, item)
            btn = QPushButton(self.table_models)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self._on_table_model_action(k))
            if dl_running and self._dl_model == key:
                btn.setText(self._tr("models.btn_cancel_dl"))
                btn.setObjectName("quiet")
            elif installed:
                btn.setText(self._tr("models.btn_uninstall"))
                btn.setObjectName("quiet")
            else:
                btn.setText(self._tr("models.btn_install"))
                btn.setObjectName("add")
            self.table_models.setCellWidget(r, 4, btn)
            self._table_action_btns[key] = btn

        for offset, entry in enumerate(customs):
            r = len(MODEL_ORDER) + offset
            self.table_models.setRowHeight(r, row_h)
            key = entry["key"]
            mb = max(1, int(entry["size_mb"])) if entry["size_mb"] else 1
            hw_key = "custom.hw_cpu" if entry["cpu_viable"] else "custom.hw_gpu"
            hw_text = self._tr(
                hw_key, arch=entry["model_type"], mb=mb, vram=entry["vram_min_gb"],
            )
            cells = (
                self._tr("custom.prefix_label", name=entry["display_name"]),
                self._tr("custom.role", arch=entry["model_type"]),
                self._tr("models.size_mb", mb=mb),
                hw_text,
            )
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 2:
                    item.setTextAlignment(Qt.AlignCenter)
                elif c == 3:
                    item.setToolTip(hw_text)
                self.table_models.setItem(r, c, item)
            btn = QPushButton(self._tr("custom.btn_remove"), self.table_models)
            btn.setObjectName("quiet")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self._on_table_model_action(k))
            self.table_models.setCellWidget(r, 4, btn)
            self._table_action_btns[key] = btn

    def _refresh_model_banner(self, _index: int = 0, *, update_banner: bool = True) -> None:
        model = str(self.combo_model.currentData() or DEFAULT_MODEL)
        if is_custom_model(model):
            entry = get_custom_model(model)
            if entry is None:
                self._select_data(self.combo_model, DEFAULT_MODEL)
                model = DEFAULT_MODEL
            else:
                mb = max(1, int(entry["size_mb"])) if entry["size_mb"] else 1
                self.preset_note.setText(
                    entry["note"] or self._tr("custom.hint_default", arch=entry["model_type"])
                )
                hw_key = "custom.hw_cpu" if entry["cpu_viable"] else "custom.hw_gpu"
                hw_text = self._tr(
                    hw_key, arch=entry["model_type"], mb=mb, vram=entry["vram_min_gb"],
                )
                warn = (not entry["cpu_viable"]) and (not cuda_torch_installed())
                self.preset_hw_note.setText(
                    self._tr("model.hw_cpu_warn", hw=hw_text) if warn else hw_text
                )
                warn_val = "true" if warn else "false"
                if self.preset_hw_note.property("warn") != warn_val:
                    self.preset_hw_note.setProperty("warn", warn_val)
                    self.preset_hw_note.style().unpolish(self.preset_hw_note)
                    self.preset_hw_note.style().polish(self.preset_hw_note)
                self.btn_model_action.setText(self._tr("custom.btn_remove_size", mb=mb))
                if update_banner:
                    self._dl_failed_model = None
                    self.banner.setVisible(not entry["installed"])
                    self.btn_download.setVisible(False)
                    if not entry["installed"]:
                        self.label_banner.setText(
                            self._tr("custom.missing_banner", label=entry["display_name"])
                        )
                        self.label_banner.setToolTip("")
                return

        self.preset_note.setText(self._tr(f"hint.{model}"))
        hw_text = self._tr(f"hw.{model}")
        warn = (not MODELS[model]["cpu_viable"]) and (not cuda_torch_installed())
        self.preset_hw_note.setText(
            self._tr("model.hw_cpu_warn", hw=hw_text) if warn else hw_text
        )
        warn_val = "true" if warn else "false"
        if self.preset_hw_note.property("warn") != warn_val:
            self.preset_hw_note.setProperty("warn", warn_val)
            self.preset_hw_note.style().unpolish(self.preset_hw_note)
            self.preset_hw_note.style().polish(self.preset_hw_note)
        installed, disk_bytes, _ = model_status(model)
        mb = self._model_size_mb(model, installed, disk_bytes)
        if installed:
            self.btn_model_action.setText(self._tr("model.btn_uninstall_size", mb=mb))
        else:
            self.btn_model_action.setText(self._tr("model.btn_download_size", mb=mb))
        if update_banner:
            self._dl_failed_model = None
            self.btn_download.setVisible(True)
            self.banner.setVisible(not installed)
            self.label_banner.setToolTip("")
            if not installed:
                label = model_label(model, self._lang)
                self.label_banner.setText(self._tr("banner.missing", label=label))

    def _open_hw_guide(self) -> None:
        self.mode_tabs.setCurrentIndex(MODE_SETTINGS)
        self.settings_scroll.ensureWidgetVisible(self.models_box)

    def _import_custom_model_clicked(self) -> None:
        if self._busy or self._is_thread_running(getattr(self, "_dl_thread", None)):
            return
        dlg = _CustomModelDialog(self, self._lang)
        if dlg.exec() != QDialog.Accepted or dlg.created_entry is None:
            return
        entry = dlg.created_entry
        self._refresh_models_ui()
        self._select_data(self.combo_model, entry["key"])
        self._sync_action_state()
        if not self._busy:
            self.label_status.setText(
                self._tr(
                    "custom.imported_status",
                    name=entry["display_name"],
                    mb=max(1, int(entry["size_mb"])),
                )
            )

    def _on_model_action_clicked(self) -> None:
        model = str(self.combo_model.currentData() or DEFAULT_MODEL)
        if is_custom_model(model) or model_status(model)[0]:
            self._uninstall_model_clicked(model)
        else:
            self._start_download(model)

    def _on_table_model_action(self, model_key: str) -> None:
        if (
            self._is_thread_running(getattr(self, "_dl_thread", None))
            and self._dl_model == model_key
        ):
            self._cancel_download()
            return
        if is_custom_model(model_key) or model_status(model_key)[0]:
            self._uninstall_model_clicked(model_key)
        else:
            self._start_download(model_key)

    def _uninstall_model_clicked(self, model_key: str) -> None:
        if self._busy or self._is_thread_running(getattr(self, "_dl_thread", None)):
            return
        if is_custom_model(model_key):
            entry = get_custom_model(model_key)
            if entry is None:
                self._refresh_models_ui()
                return
            mb = max(1, int(entry["size_mb"])) if entry["size_mb"] else 1
            name = entry["display_name"]
            ans = QMessageBox.question(
                self,
                self._tr("custom.remove_title"),
                self._tr("custom.remove_confirm", name=name, mb=mb),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            freed = uninstall_model(model_key)
            freed_mb = max(1, round(freed / 1e6)) if freed > 0 else mb
            self._refresh_models_ui()
            self._sync_action_state()
            if not self._busy:
                self.label_status.setText(
                    self._tr("custom.removed_status", name=name, mb=freed_mb)
                )
            return

        installed, disk_bytes, _ = model_status(model_key)
        if not installed:
            self._refresh_models_ui()
            return
        mb = self._model_size_mb(model_key, installed, disk_bytes)
        label = model_label(model_key, self._lang)
        ans = QMessageBox.question(
            self,
            self._tr("model.uninstall_title"),
            self._tr("model.uninstall_confirm", label=label, mb=mb),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        freed = uninstall_model(model_key)
        freed_mb = max(1, round(freed / 1e6)) if freed > 0 else mb
        self._refresh_models_ui()
        self._sync_action_state()
        if not self._busy:
            self.label_status.setText(
                self._tr("model.uninstalled_status", label=label, mb=freed_mb)
            )

    def _on_banner_download_clicked(self) -> None:
        if self._is_thread_running(getattr(self, "_dl_thread", None)):
            self._cancel_download()
        else:
            self._start_download(self._dl_failed_model)

    def _start_download(self, model_name: str | None = None) -> None:
        if self._is_thread_running(getattr(self, "_dl_thread", None)):
            return
        model = str(model_name or self.combo_model.currentData() or DEFAULT_MODEL)
        if is_custom_model(model):
            return
        self._release_thread(getattr(self, "_dl_thread", None), 3000)
        self._dl_model = model
        self._dl_failed_model = None
        self._dl_worker = ModelDownloadWorker(model, lang=self._lang)
        self._dl_thread = QThread(self)
        self._dl_worker.moveToThread(self._dl_thread)
        self._dl_thread.started.connect(self._dl_worker.run)
        self._dl_worker.progress.connect(self._on_dl_progress)
        self._dl_worker.finished.connect(self._on_dl_finished)
        self._dl_thread.finished.connect(self._dl_thread.deleteLater)
        self._dl_thread.finished.connect(self._dl_worker.deleteLater)

        self._dl_cancelling = False
        self.banner.setVisible(True)
        self.btn_download.setVisible(True)
        self.btn_download.setText(self._tr("banner.btn_cancel"))
        self.dl_progress.setVisible(True)
        self.dl_progress.setValue(0)
        self._dl_speed.reset()
        self.label_banner.setText(self._tr("banner.downloading"))
        self.label_banner.setToolTip("")
        self.label_models_dl.setText(self._tr("banner.downloading"))
        self.label_models_dl.show()
        self._dl_thread.start()
        self._refresh_models_table()
        self._sync_action_state()

    def _cancel_download(self) -> None:
        if self._dl_worker is not None:
            self._dl_cancelling = True
            self._dl_worker.cancel()
            self._sync_action_state()
            self.label_banner.setText(self._tr("banner.cancelling"))
            self.label_models_dl.setText(self._tr("banner.cancelling"))

    def _on_dl_progress(self, done, total) -> None:
        pct = int(done / total * 100) if total else 0
        self.dl_progress.setValue(pct)
        spd = format_speed(self._dl_speed.update(int(done)))
        speed_txt = f" · {spd}" if spd else ""
        self.label_banner.setText(
            self._tr(
                "banner.downloading_pct",
                done=done / 1e6, total=total / 1e6, pct=pct, speed=speed_txt,
            )
        )
        if self._dl_model:
            self.label_models_dl.setText(
                self._tr(
                    "models.dl_progress_inline",
                    label=model_label(self._dl_model, self._lang),
                    done=done / 1e6,
                    total=total / 1e6,
                    pct=pct,
                    speed=speed_txt,
                )
            )
            btn = self._table_action_btns.get(self._dl_model)
            if btn is not None and not self._dl_cancelling:
                btn.setText(self._tr("models.btn_cancel_pct", pct=pct))

    def _on_dl_finished(self, ok, error) -> None:
        self._release_thread(getattr(self, "_dl_thread", None), 3000)
        failed_model = self._dl_model
        self._dl_cancelling = False
        self._dl_model = None
        if self._closing:
            return
        self.dl_progress.setVisible(False)
        self.label_models_dl.hide()
        self.btn_download.setVisible(True)
        self.btn_download.setText(self._tr("banner.btn_download"))
        if ok:
            self._dl_failed_model = None
            self._refresh_models_ui()
            if not self._busy:
                self.label_status.setText(self._tr("banner.done_status"))
        else:
            self._dl_failed_model = failed_model
            self._refresh_models_ui(update_banner=False)
            self.banner.setVisible(True)
            self.label_banner.setText(
                self._tr("banner.failed", err=_short_error(error, self._lang))
            )
            self.label_banner.setToolTip(self._tr("banner.failed_tooltip"))
            _log().warning("模型下载失败: %s", error)
        self._sync_action_state()

    # ---------- CUDA 引擎下载 / 卸载 ----------

    def _refresh_engine_status(self) -> None:
        """按安装状态刷新「推理引擎」区：待重启卸载 / 已装（可卸载）/ 不支持 / 可下载。"""
        if cuda_uninstall_pending():
            self.label_engine.setText(self._tr("engine.pending_uninstall"))
            self.label_engine.setToolTip("")
            self.btn_cuda.setText(self._tr("engine.btn_pending_uninstall"))
            self.btn_cuda.setToolTip("")
            self.btn_cuda.setEnabled(False)
        elif cuda_torch_installed():
            disk_bytes = cuda_torch_disk_size()
            self.label_engine.setText(self._tr("engine.installed"))
            self.label_engine.setToolTip("")
            if disk_bytes > 0:
                self.btn_cuda.setText(
                    self._tr("engine.btn_uninstall_size", gb=disk_bytes / 1e9)
                )
            else:
                self.btn_cuda.setText(self._tr("engine.btn_uninstall"))
            self.btn_cuda.setToolTip("")
            self.btn_cuda.setEnabled(not self._busy)
        elif not cuda_engine_supported():
            reason = cuda_engine_block_reason(lang=self._lang)
            self.label_engine.setText(self._tr("engine.unsupported"))
            self.label_engine.setToolTip(reason)
            self.btn_cuda.setText(self._tr("engine.btn_unavailable"))
            self.btn_cuda.setEnabled(False)
            self.btn_cuda.setToolTip(reason)
        else:
            self.label_engine.setText(self._tr("engine.not_installed"))
            self.label_engine.setToolTip("")
            self.btn_cuda.setText(self._tr("engine.btn_download"))
            self.btn_cuda.setEnabled(not self._busy)
            self.btn_cuda.setToolTip("")

    def _on_cuda_button_clicked(self) -> None:
        if self._is_thread_running(getattr(self, "_cuda_thread", None)):
            self._cancel_cuda_download()
        elif cuda_torch_installed():
            self._uninstall_cuda_clicked()
        else:
            self._start_cuda_download()

    def _uninstall_cuda_clicked(self) -> None:
        if self._busy or self._is_thread_running(getattr(self, "_cuda_thread", None)):
            return
        disk_bytes = cuda_torch_disk_size()
        gb = max(0.1, disk_bytes / 1e9) if disk_bytes > 0 else 4.7
        ans = QMessageBox.question(
            self,
            self._tr("engine.uninstall_title"),
            self._tr("engine.uninstall_confirm", gb=gb),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        result = uninstall_cuda_torch()
        if self.combo_device.currentText() == "cuda":
            self._select_data(self.combo_device, "auto")
            self._save_settings()
        self._refresh_engine_status()
        self._refresh_models_ui(
            update_banner=not self._is_thread_running(getattr(self, "_dl_thread", None))
        )
        self._sync_action_state()
        if result == "removed":
            QMessageBox.information(
                self, self._tr("engine.uninstall_title"), self._tr("engine.uninstall_removed")
            )
        elif result == "pending_restart":
            QMessageBox.information(
                self,
                self._tr("engine.uninstall_title"),
                self._tr("engine.uninstall_pending_msg", gb=gb),
            )

    def _start_cuda_download(self) -> None:
        if self._is_thread_running(getattr(self, "_cuda_thread", None)):
            return
        self._release_thread(getattr(self, "_cuda_thread", None), 3000)
        self._cuda_worker = CudaTorchWorker(repo_root(), lang=self._lang)
        self._cuda_thread = QThread(self)
        self._cuda_worker.moveToThread(self._cuda_thread)
        self._cuda_thread.started.connect(self._cuda_worker.run)
        self._cuda_worker.progress.connect(self._on_cuda_progress)
        self._cuda_worker.finished.connect(self._on_cuda_finished)
        self._cuda_thread.finished.connect(self._cuda_thread.deleteLater)
        self._cuda_thread.finished.connect(self._cuda_worker.deleteLater)

        self._cuda_cancelling = False
        self.btn_cuda.setText(self._tr("banner.btn_cancel"))
        self.cuda_progress.setVisible(True)
        self.cuda_progress.setValue(0)
        self._cuda_speed.reset()
        self.label_engine.setText(self._tr("engine.downloading"))
        self.label_engine.setToolTip("")
        self._cuda_thread.start()
        self._sync_action_state()

    def _cancel_cuda_download(self) -> None:
        if self._cuda_worker is not None:
            self._cuda_cancelling = True
            self._cuda_worker.cancel()
            self._sync_action_state()
            self.label_engine.setText(self._tr("banner.cancelling"))

    def _on_cuda_progress(self, done, total) -> None:
        pct = int(done / total * 100) if total else 0
        self.cuda_progress.setValue(pct)
        spd = format_speed(self._cuda_speed.update(int(done)))
        speed_txt = f" · {spd}" if spd else ""
        self.label_engine.setText(
            self._tr("engine.installing_pct", pct=pct, speed=speed_txt)
        )

    def _on_cuda_finished(self, ok, error) -> None:
        self._release_thread(getattr(self, "_cuda_thread", None), 3000)
        self._cuda_cancelling = False
        if self._closing:
            return
        self.cuda_progress.setVisible(False)
        self._refresh_engine_status()
        self._refresh_models_ui(
            update_banner=not self._is_thread_running(getattr(self, "_dl_thread", None))
        )
        self._sync_action_state()
        if ok:
            applied = refresh_torch_paths() and self.combo_device.currentText() != "cpu"
            if applied:
                self.device_note.hide()
            msg_key = "engine.installed_ready_msg" if applied else "engine.installed_msg"
            QMessageBox.information(
                self, self._tr("engine.installed_title"),
                self._tr(msg_key))
        else:
            self.label_engine.setText(
                self._tr("engine.failed", err=_short_error(error, self._lang))
            )
            self.label_engine.setToolTip(self._tr("banner.failed_tooltip"))
            _log().warning("CUDA 引擎下载失败: %s", error)

    # ---------- GitHub 覆盖更新 ----------

    def _update_mode(self) -> str:
        val = str(self.combo_update_mode.currentData() or "notify")
        return val if val in UPDATE_MODES else "notify"

    def _on_update_mode_changed(self) -> None:
        self.settings.setValue("update_mode", self._update_mode())

    def _can_overlay_update(self) -> bool:
        return bool(
            self._upd_info
            and self._upd_info.asset_url
            and self._upd_info.asset_sha256
            and is_installed_app()
        )

    def _refresh_update_ui(self) -> None:
        """同步设置页更新状态文案、操作按钮及顶部跨页更新提醒条。"""
        checking = self._is_thread_running(getattr(self, "_upd_check_thread", None))
        downloading = self._is_thread_running(getattr(self, "_upd_dl_thread", None))
        self.btn_check_update.setText(
            self._tr("update.btn_checking" if checking else "update.btn_check")
        )
        self.btn_update_cancel.setText(self._tr("update.btn_cancel"))
        self.btn_update_cancel.setVisible(downloading)

        if checking:
            self.label_update_status.setText(self._tr("update.status_checking"))
            self.btn_update_action.hide()
            return
        if downloading:
            self.btn_update_action.hide()
            return

        if self._upd_status_state == "failed":
            self.label_update_status.setText(
                self._tr("update.status_failed", err=_short_error(self._upd_last_err, self._lang))
            )
            if self._upd_info is not None:
                ver = self._upd_info.version
                btn_key = (
                    "update.btn_install_now"
                    if self._can_overlay_update()
                    else "update.btn_open_release"
                )
                self.btn_update_action.setText(self._tr(btn_key))
                self.btn_update_action.show()
                self.label_update_banner.setText(self._tr("update.banner_available", version=ver))
                self.btn_update_banner_action.setText(self._tr(btn_key))
            else:
                self.btn_update_action.hide()
            return

        if self._upd_info is not None:
            ver = self._upd_info.version
            ready = bool(self._upd_ready_path and self._upd_ready_path.is_file())
            if ready and self._can_overlay_update():
                self.label_update_status.setText(self._tr("update.status_ready", version=ver))
                self.btn_update_action.setText(self._tr("update.btn_restart_install"))
                self.label_update_banner.setText(self._tr("update.banner_ready", version=ver))
                self.btn_update_banner_action.setText(self._tr("update.btn_restart_install"))
            elif self._can_overlay_update():
                self.label_update_status.setText(self._tr("update.status_available", version=ver))
                self.btn_update_action.setText(self._tr("update.btn_install_now"))
                self.label_update_banner.setText(self._tr("update.banner_available", version=ver))
                self.btn_update_banner_action.setText(self._tr("update.btn_install_now"))
            else:
                self.label_update_status.setText(self._tr("update.status_available", version=ver))
                self.btn_update_action.setText(self._tr("update.btn_open_release"))
                self.label_update_banner.setText(self._tr("update.banner_available", version=ver))
                self.btn_update_banner_action.setText(self._tr("update.btn_open_release"))
            self.btn_update_action.show()
            return

        self.btn_update_action.hide()
        if self._upd_status_state == "latest":
            self.label_update_status.setText(
                self._tr("update.status_latest", version=__version__)
            )
        else:
            self.label_update_status.setText(
                self._tr("update.status_idle", version=__version__)
            )

    def _check_update_silent(self) -> None:
        self._start_update_check(manual=False)

    def _check_update_manual(self) -> None:
        self._start_update_check(manual=True)

    def _start_update_check(self, *, manual: bool) -> None:
        if self._is_thread_running(getattr(self, "_upd_check_thread", None)):
            return
        if self._is_thread_running(getattr(self, "_upd_dl_thread", None)):
            return
        self._release_thread(getattr(self, "_upd_check_thread", None), 1500)
        self._upd_manual = manual
        self._upd_check_worker = UpdateCheckWorker(timeout=15.0 if manual else 6.0)
        self._upd_check_thread = QThread(self)
        self._upd_check_worker.moveToThread(self._upd_check_thread)
        self._upd_check_thread.started.connect(self._upd_check_worker.run)
        self._upd_check_worker.checked.connect(self._on_update_checked)
        self._upd_check_thread.finished.connect(self._upd_check_thread.deleteLater)
        self._upd_check_thread.finished.connect(self._upd_check_worker.deleteLater)
        self._upd_check_thread.start()
        self._refresh_update_ui()
        self._sync_action_state()

    def _on_update_checked(self, info: UpdateInfo | None, error: str) -> None:
        self._release_thread(self._upd_check_thread, 1500)
        if self._closing:
            return
        if error:
            _log().warning("检查更新失败: %s", error)
            if self._upd_manual:
                self._upd_status_state = "failed"
                self._upd_last_err = error
        elif info is None:
            self._upd_info = None
            self._upd_ready_path = None
            self.update_banner.hide()
            if self._upd_manual:
                self._upd_status_state = "latest"
        else:
            self._upd_info = info
            self._upd_ready_path = None
            self._upd_status_state = "available"
            self._refresh_update_ui()
            if self._update_mode() == "auto" and self._can_overlay_update():
                self._start_update_download()
                return
            self.update_banner.show()
        self._refresh_update_ui()
        self._sync_action_state()

    def _start_update_download(self) -> None:
        if self._upd_info is None or not self._can_overlay_update():
            return
        if self._is_thread_running(getattr(self, "_upd_dl_thread", None)):
            return
        self._release_thread(getattr(self, "_upd_dl_thread", None), 3000)
        self._upd_dl_worker = UpdateDownloadWorker(self._upd_info, lang=self._lang)
        self._upd_dl_thread = QThread(self)
        self._upd_dl_worker.moveToThread(self._upd_dl_thread)
        self._upd_dl_thread.started.connect(self._upd_dl_worker.run)
        self._upd_dl_worker.progress.connect(self._on_update_dl_progress)
        self._upd_dl_worker.finished.connect(self._on_update_dl_finished)
        self._upd_dl_thread.finished.connect(self._upd_dl_thread.deleteLater)
        self._upd_dl_thread.finished.connect(self._upd_dl_worker.deleteLater)
        self._upd_cancelling = False
        self._upd_speed.reset()
        ver = self._upd_info.version
        self.label_update_status.setText(self._tr("update.status_downloading", version=ver))
        self.label_update_banner.setText(
            self._tr("update.banner_downloading", version=ver, pct=0, speed="")
        )
        self.btn_update_banner_action.setText(self._tr("update.btn_download"))
        self.update_banner.show()
        self._upd_dl_thread.start()
        self._refresh_update_ui()
        self._sync_action_state()

    def _cancel_update_download(self) -> None:
        if self._upd_dl_worker is not None:
            self._upd_cancelling = True
            self._upd_dl_worker.cancel()
            self._sync_action_state()

    def _on_update_dl_progress(self, done, total) -> None:
        if self._upd_info is None or self._closing:
            return
        ver = self._upd_info.version
        pct = int(done / total * 100) if total else 0
        spd = format_speed(self._upd_speed.update(int(done)))
        speed_txt = f" · {spd}" if spd else ""
        self.label_update_status.setText(
            self._tr(
                "update.status_downloading_pct",
                version=ver,
                done=done / 1e6,
                total=total / 1e6,
                pct=pct,
                speed=speed_txt,
            )
        )
        self.label_update_banner.setText(
            self._tr("update.banner_downloading", version=ver, pct=pct, speed=speed_txt)
        )

    def _on_update_dl_finished(self, ok: bool, payload: str) -> None:
        self._release_thread(self._upd_dl_thread, 3000)
        self._upd_cancelling = False
        if self._closing:
            return
        if ok and payload:
            self._upd_ready_path = Path(payload)
            self._upd_status_state = "ready"
            self._refresh_update_ui()
            self.update_banner.show()
        else:
            self._upd_ready_path = None
            self._upd_status_state = "failed"
            self._upd_last_err = payload
            self._refresh_update_ui()
        self._sync_action_state()

    def _apply_or_download_update(self) -> None:
        if self._upd_info is None:
            return
        if not self._can_overlay_update():
            QDesktopServices.openUrl(QUrl(self._upd_info.release_url))
            return
        if not (self._upd_ready_path and self._upd_ready_path.is_file()):
            self._start_update_download()
            return
        if self._busy or self._any_task_thread_running():
            QMessageBox.information(
                self, self._tr("update.busy_title"), self._tr("update.busy_body")
            )
            return
        ans = QMessageBox.question(
            self,
            self._tr("update.confirm_title"),
            self._tr("update.confirm_body", version=self._upd_info.version),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        try:
            launch_overlay_installer(self._upd_ready_path)
        except Exception as e:
            log_exception("启动覆盖更新安装程序失败")
            QMessageBox.warning(
                self,
                self._tr("update.confirm_title"),
                self._tr("update.launch_fail", err=str(e)),
            )
            return
        self.close()
        if not self._close_after_stop:
            QApplication.quit()

    # ---------- 任务控制 ----------

    def _start_clicked(self) -> None:
        if self.mode_tabs.currentIndex() == MODE_COMBINE:
            self._mix_start_clicked()
            return
        if not self._paths:
            QMessageBox.information(self, self._tr("msg.info_title"), self._tr("msg.no_files"))
            return
        model = str(self.combo_model.currentData() or DEFAULT_MODEL)
        if is_custom_model(model):
            entry = get_custom_model(model)
            if entry is None or not entry["installed"]:
                QMessageBox.warning(
                    self,
                    self._tr("custom.missing_msg_title"),
                    self._tr("custom.missing_msg_body"),
                )
                self._refresh_models_ui()
                return
        elif not model_file(model).exists():
            QMessageBox.information(
                self, self._tr("msg.model_missing_title"),
                self._tr("msg.model_missing_body"))
            self._refresh_model_banner()
            return
        out_dir = self.edit_out.text().strip() or str(Path.cwd() / "output")
        out_dir = str(Path(out_dir).resolve())
        self._save_settings()

        device = self.combo_device.currentText()
        # 安装包只含 CPU torch 时先提示下载；源码安装由引擎验证环境里的 torch，
        # 不能以不存在的 bundle 目录拒绝用户通过 PyPI 安装的 CUDA 版。
        # 主线程仍不 import torch。auto/cpu 不拦截。
        bundled_cpu = (repo_root() / "torch_cpu").is_dir()
        if device == "cuda" and bundled_cpu and not cuda_torch_installed():
            self.label_status.setText(self._tr("engine.cuda_missing_status"))
            return
        if bundled_cpu:
            refresh_torch_paths()
        if device == "cuda" and loaded_torch_is_cpu_only():
            msg = self._tr("engine.cuda_restart_required")
            self.label_status.setText(msg)
            QMessageBox.warning(self, self._tr("msg.info_title"), msg)
            return

        params = SeparationParams(
            model_name=model,
            device=device,
            fmt=self.combo_format.currentText(),
            pcm=f"PCM_{self.combo_pcm.currentText()}",
            bigshifts=self.spin_bigshifts.value(),
            # 0 值（"默认（模型配置）"）→ None：让引擎回落模型自带配置
            batch_size=self.spin_batch.value() or None,
            tta=self.check_tta.isChecked(),
        )
        # 预检在 worker.run() 里、加载模型之前。这里先把整表交出去。
        self._sep_paths = list(self._paths)
        self._ok_paths = list(self._sep_paths)
        self._precheck_aborted = False
        self._worker = SeparationWorker(
            list(self._sep_paths), out_dir, params, lang=self._lang,
        )
        # 上一轮若没走到完成槽，这里仍占着事件循环；先退出再换指针，避免变成孤儿。
        self._release_thread(self._thread)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.file_rejected.connect(self._on_file_rejected)
        self._worker.precheck_ready.connect(self._on_precheck_ready)
        self._worker.file_done.connect(self._on_file_done)
        self._worker.file_failed.connect(self._on_file_failed)
        self._worker.all_finished.connect(self._on_all_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.finished.connect(self._worker.deleteLater)

        self._out_dir = out_dir
        self._rejected_paths.clear()
        self._t_job = time.monotonic()
        self._t_file = self._t_job
        self._file_times: list[float] = []
        self._failed_names: list[str] = []
        self._job_mode = "sep"
        self._job_state = {}
        self._cancelling = False
        self._taskbar.clear(self._hwnd())
        for i in range(self.list_files.count()):
            item = self.list_files.item(i)
            if item is not None:
                item.setData(_ROLE_OUTPUT, None)
        self._set_busy(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.label_status.setText(self._tr("status.preparing"))
        self._thread.start()

    def _mix_start_clicked(self) -> None:
        """合成任务：校验有配对，构建 CombineWorker（不加载模型）。"""
        self._mix_rebuild_list()
        if not self._mix_pairs:
            if self._mix_files:
                QMessageBox.information(
                    self, self._tr("msg.mix_no_pairs_title"),
                    self._tr("msg.mix_no_pairs_body"))
            else:
                QMessageBox.information(
                    self, self._tr("msg.info_title"), self._tr("msg.mix_no_files_body"))
            return
        out_dir = self.mix_edit_out.text().strip() or str(Path.cwd() / "output")
        out_dir = str(Path(out_dir).resolve())
        self._save_settings()

        params = CombineParams(
            vocal_gain=self.spin_vocal_gain.value(),
            inst_gain=self.spin_inst_gain.value(),
            fmt=self.mix_combo_format.currentText(),
            pcm=f"PCM_{self.mix_combo_pcm.currentText()}",
            normalize=self.check_normalize.isChecked(),
        )
        self._mix_queue = list(self._mix_pairs)
        self._mix_worker = CombineWorker(
            [(p.vocals, p.instrumental) for p in self._mix_queue],
            out_dir, params, lang=self._lang,
        )
        self._release_thread(self._mix_thread)
        self._mix_thread = QThread(self)
        self._mix_worker.moveToThread(self._mix_thread)
        self._mix_thread.started.connect(self._mix_worker.run)
        self._mix_worker.progress.connect(self._on_mix_progress)
        self._mix_worker.file_done.connect(self._on_mix_file_done)
        self._mix_worker.file_failed.connect(self._on_mix_file_failed)
        self._mix_worker.all_finished.connect(self._on_mix_finished)
        self._mix_thread.finished.connect(self._mix_thread.deleteLater)
        self._mix_thread.finished.connect(self._mix_worker.deleteLater)

        self._mix_out_dir = out_dir
        self._t_job = time.monotonic()
        self._mix_t_file = self._t_job
        self._mix_file_times = []
        self._mix_failed_names = []
        self._job_mode = "mix"
        self._job_state = {}
        self._cancelling = False
        self._taskbar.clear(self._hwnd())
        queued_icon, _ = _hourglass_icons()
        for idx in range(len(self._mix_queue)):
            item = self._set_mix_item_state(idx, "", icon=queued_icon)
            if item is not None:
                item.setData(_ROLE_OUTPUT, None)
        self._set_active_item(self.mix_list.item(0) if self._mix_queue else None)
        self._set_busy(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.label_status.setText(self._tr("status.preparing"))
        self._mix_thread.start()

    def _cancel_clicked(self) -> None:
        self._cancelling = True
        if self._job_mode == "mix":
            if self._mix_worker is not None:
                self._mix_worker.cancel()
        elif self._worker is not None:
            self._worker.cancel()
        self._sync_action_state()
        self.label_status.setText(self._tr("status.cancelling"))

    @staticmethod
    def _short_name(name: str, limit: int = 28) -> str:
        if len(name) <= limit:
            return name
        stem, dot, ext = name.rpartition(".")
        if dot and len(ext) <= 6:
            keep = max(6, limit - len(ext) - 2)
            return f"{stem[:keep]}…{dot}{ext}"
        return name[: limit - 1] + "…"

    def _refresh_job_status(self) -> None:
        """按当前进度快照 + 实时秒级计时刷新底部工作条文案。"""
        if not self._busy or self._cancelling or not self._job_state:
            return
        now = time.monotonic()
        elapsed_txt = format_duration(now - self._t_job, self._lang)
        phase = str(self._job_state.get("phase", ""))
        if phase == "load":
            model_txt = str(self._job_state.get("model", ""))
            self.label_status.setText(
                self._tr("progress.loading", model=model_txt, elapsed=elapsed_txt)
            )
            return

        file_idx = int(self._job_state.get("file_idx", 0))
        file_total = max(1, int(self._job_state.get("file_total", 1)))
        file_pct = int(self._job_state.get("file_pct", 0))
        cur_name = self._short_name(str(self._job_state.get("name", "")))
        eta_anchor = self._job_state.get("eta_anchor")
        eta_anchor_t = self._job_state.get("eta_anchor_t")
        if eta_anchor is not None and eta_anchor_t is not None:
            eta_now = max(0.0, float(eta_anchor) - (now - float(eta_anchor_t)))
            eta_txt = format_duration(eta_now, self._lang)
        else:
            eta_txt = self._tr("progress.eta_calc")
        key = "progress.mix" if self._job_mode == "mix" else "progress.sep"
        self.label_status.setText(
            self._tr(
                key,
                idx=file_idx + 1,
                total=file_total,
                name=cur_name,
                phase=phase_label(phase, self._lang),
                pct=file_pct,
                elapsed=elapsed_txt,
                eta=eta_txt,
            )
        )

    def _hwnd(self) -> int:
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return 0
        try:
            return int(self.winId())
        except Exception:
            return 0

    def _on_progress(self, phase, done, total, file_idx, file_total, file_pct) -> None:
        now = time.monotonic()
        if phase == "load":
            self.progress.setRange(0, 0)
            self._taskbar.set_indeterminate(self._hwnd())
            model_key = str(self.combo_model.currentData() or "")
            if is_custom_model(model_key):
                entry = get_custom_model(model_key)
                m_label = entry["display_name"] if entry else model_key
            else:
                m_label = model_label(model_key, self._lang)
            self._job_state = {
                "phase": "load",
                "model": m_label,
                "file_idx": 0,
                "file_total": max(1, file_total),
                "file_pct": 0,
            }
            self._refresh_job_status()
            return

        if self.progress.maximum() == 0:
            self.progress.setRange(0, 100)
        if self._job_state.get("started_file_idx") != file_idx:
            self._t_file = now
            if 0 <= file_idx < len(self._ok_paths):
                self._set_active_item(self._find_sep_item(self._ok_paths[file_idx]))
        global_pct = int((file_idx + file_pct / 100.0) / max(1, file_total) * 100)
        self.progress.setValue(global_pct)
        self._taskbar.set_progress(self._hwnd(), global_pct, 100)
        eta = estimate_eta(
            self._file_times, file_idx, file_total, file_pct / 100.0,
            file_elapsed=max(0.0, now - self._t_file),
        )
        cur_name = (
            self._ok_paths[file_idx].name
            if 0 <= file_idx < len(self._ok_paths)
            else ""
        )
        self._job_state = {
            "phase": phase,
            "file_idx": file_idx,
            "file_total": file_total,
            "file_pct": file_pct,
            "name": cur_name,
            "started_file_idx": file_idx,
            "eta_anchor": eta,
            "eta_anchor_t": now if eta is not None else None,
        }
        self._refresh_job_status()

    def _on_file_rejected(self, file_idx: int) -> None:
        """预检未过：标「格式不支持」，这一项不进分离队列。"""
        if not (0 <= file_idx < len(self._sep_paths)):
            return
        path = self._sep_paths[file_idx]
        self._rejected_paths.add(path)
        self._set_item_state(path, _PREFIX_BAD, self._tr("item.unsupported"))

    def _on_precheck_ready(self, ok_indices) -> None:
        """预检结束。合格项才标成待处理；一个都没有就不该再加载模型。"""
        if self._closing:
            return
        try:
            indices = [int(i) for i in ok_indices]
        except TypeError:
            indices = []
        ok_set = set(indices)
        bad = [p for i, p in enumerate(self._sep_paths) if i not in ok_set]
        for p in bad:
            self._rejected_paths.add(p)
            self._set_item_state(p, _PREFIX_BAD, self._tr("item.unsupported"))
        if bad:
            sep = self._tr("list.sep")
            names = sep.join(p.name for p in bad[:5]) + ("…" if len(bad) > 5 else "")
            self.label_status.setText(
                self._tr("status.precheck_skipped", count=len(bad), names=names)
            )
            _log().warning("%d 个文件预检失败（非音频或已损坏）: %s", len(bad), names)
        self._ok_paths = [
            self._sep_paths[i] for i in indices if 0 <= i < len(self._sep_paths)]
        queued_icon, _ = _hourglass_icons()
        for p in self._ok_paths:
            self._set_item_state(p, "", icon=queued_icon)
        if self._ok_paths:
            self._set_active_item(self._find_sep_item(self._ok_paths[0]))
            return
        # 必须先于弹窗置位：warning 的嵌套事件循环会把紧随其后的 all_finished 抽走
        self._precheck_aborted = True
        QMessageBox.warning(
            self, self._tr("msg.precheck_none_title"),
            self._tr("msg.precheck_none_body") + log_hint(self._lang))

    def _on_file_done(self, file_idx, written) -> None:
        now = time.monotonic()
        self._file_times.append(max(0.1, now - self._t_file))
        self._t_file = now
        if 0 <= file_idx < len(self._ok_paths):
            item = self._set_item_state(self._ok_paths[file_idx], _PREFIX_OK)
            if item is not None and written:
                item.setData(_ROLE_OUTPUT, str(written[0]))

    def _on_file_failed(self, file_idx, error) -> None:
        # 先判范围再索引（与 _on_file_done 一致）：槽函数里抛 IndexError 会直接冒到
        # Qt 事件循环，用户看到的是崩溃而不是"某个文件失败"
        path = self._ok_paths[file_idx] if 0 <= file_idx < len(self._ok_paths) else None
        name = path.name if path is not None else self._tr("item.unknown_file", idx=file_idx)
        self._failed_names.append(name)
        if path is not None:
            self._set_item_state(path, _PREFIX_BAD)
        # 状态栏只显示 80 字摘要，完整错误（含引擎原始异常）进日志才有得查
        _log().warning("分离失败 %s: %s", name, error)
        self.label_status.setText(
            self._tr("status.sep_failed", name=name, err=error[:80])
        )

    @staticmethod
    def _is_thread_running(thread) -> bool:
        """线程是否仍在运行；C++ 对象已被回收时算「不在运行」。

        finished 连着 deleteLater，任务跑完一轮后 self._thread / _mix_thread
        只剩 Python 包装器，裸调 isRunning() 会抛 RuntimeError。closeEvent
        里没兜住就会跳过后面所有线程的 cancel+wait，而带活销毁运行中的
        QThread 会让进程 abort（0xC0000409），写了一半的输出也可能被截断。
        """
        if thread is None:
            return False
        try:
            return thread.isRunning()
        except RuntimeError:
            return False

    def _release_thread(self, thread, timeout: int = 5000) -> None:
        """让仍停在 exec() 的任务线程退出。未启动或已销毁则不动。

        started 接到 worker.run：run() 返回后线程还在事件循环里，
        isRunning() 仍为真，finished/deleteLater 不会发生。
        """
        if self._is_thread_running(thread):
            thread.quit()
            thread.wait(timeout)

    def _on_all_finished(self, ok, failed, cancelled) -> None:
        self._release_thread(self._thread)
        if self._closing:
            return
        self._clear_pending_icons("sep")
        self._set_busy(False)
        if self._precheck_aborted and not cancelled:
            # 全部预检失败：弹窗和状态栏已在 _on_precheck_ready 里处理，不再套完成框
            self._precheck_aborted = False
            return
        if failed and not cancelled:
            self._taskbar.set_error(self._hwnd())
        else:
            self._taskbar.clear(self._hwnd())
        msg = summary_text(ok, self._failed_names, lang=self._lang)
        if cancelled:
            msg = self._tr("msg.cancelled_prefix", msg=msg)
        if failed:
            # 报错弹窗带上日志路径：非专业用户报障时可以直接把文件发过来
            msg += log_hint(self._lang)
        title = self._tr("msg.sep_done_title" if not cancelled else "msg.cancelled_title")
        if not cancelled:
            self._notify_completion(
                title, summary_text(ok, self._failed_names, lang=self._lang), self._out_dir
            )
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(msg)
        box.setIcon(QMessageBox.Information if not failed else QMessageBox.Warning)
        btn_open = box.addButton(self._tr("msg.btn_open_out"), QMessageBox.ActionRole)
        box.addButton(self._tr("msg.btn_ok"), QMessageBox.AcceptRole)
        box.exec()
        if box.clickedButton() is btn_open:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._out_dir))
        self.label_status.setText(self._tr("status.ready"))

    # ---------- 合成任务的进度 / 完成槽 ----------

    def _on_mix_progress(self, phase, done, total, file_idx, file_total, file_pct) -> None:
        now = time.monotonic()
        if self.progress.maximum() == 0:
            self.progress.setRange(0, 100)
        if self._job_state.get("started_file_idx") != file_idx:
            self._mix_t_file = now
            if 0 <= file_idx < self.mix_list.count():
                self._set_active_item(self.mix_list.item(file_idx))
        global_pct = int((file_idx + file_pct / 100.0) / max(1, file_total) * 100)
        self.progress.setValue(global_pct)
        self._taskbar.set_progress(self._hwnd(), global_pct, 100)
        eta = estimate_eta(
            self._mix_file_times, file_idx, file_total, file_pct / 100.0,
            file_elapsed=max(0.0, now - self._mix_t_file),
        )
        cur_name = (
            self._mix_queue[file_idx].vocals.stem
            if 0 <= file_idx < len(self._mix_queue)
            else ""
        )
        self._job_state = {
            "phase": phase,
            "file_idx": file_idx,
            "file_total": file_total,
            "file_pct": file_pct,
            "name": cur_name,
            "started_file_idx": file_idx,
            "eta_anchor": eta,
            "eta_anchor_t": now if eta is not None else None,
        }
        self._refresh_job_status()

    def _on_mix_file_done(self, file_idx, written) -> None:
        now = time.monotonic()
        self._mix_file_times.append(max(0.1, now - self._mix_t_file))
        self._mix_t_file = now
        item = self._set_mix_item_state(file_idx, _PREFIX_OK)
        if item is not None and written:
            item.setData(_ROLE_OUTPUT, str(written[0]))

    def _on_mix_file_failed(self, file_idx, error) -> None:
        name = (self._mix_queue[file_idx].vocals.name
                if 0 <= file_idx < len(self._mix_queue)
                else self._tr("item.unknown_stem", idx=file_idx))
        self._mix_failed_names.append(name)
        self._set_mix_item_state(file_idx, _PREFIX_BAD)
        _log().warning("合成失败 %s: %s", name, error)
        self.label_status.setText(
            self._tr("status.mix_failed", name=name, err=error[:80])
        )

    def _on_mix_finished(self, ok, failed, cancelled) -> None:
        self._release_thread(self._mix_thread)
        if self._closing:
            return
        self._clear_pending_icons("mix")
        self._set_busy(False)
        if failed and not cancelled:
            self._taskbar.set_error(self._hwnd())
        else:
            self._taskbar.clear(self._hwnd())
        msg = summary_text(ok, self._mix_failed_names, lang=self._lang)
        if cancelled:
            msg = self._tr("msg.cancelled_prefix", msg=msg)
        if failed:
            msg += log_hint(self._lang)
        title = self._tr("msg.mix_done_title" if not cancelled else "msg.cancelled_title")
        if not cancelled:
            self._notify_completion(
                title, summary_text(ok, self._mix_failed_names, lang=self._lang), self._mix_out_dir
            )
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(msg)
        box.setIcon(QMessageBox.Information if not failed else QMessageBox.Warning)
        btn_open = box.addButton(self._tr("msg.btn_open_out"), QMessageBox.ActionRole)
        box.addButton(self._tr("msg.btn_ok"), QMessageBox.AcceptRole)
        box.exec()
        if box.clickedButton() is btn_open:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._mix_out_dir))
        self.label_status.setText(self._tr("status.ready"))

    def _cuda_button_allowed(self) -> bool:
        """与 _refresh_engine_status 一致：待重启卸载或不支持且未装时不可点。"""
        if cuda_uninstall_pending():
            return False
        return cuda_torch_installed() or cuda_engine_supported()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.progress.setVisible(busy)
        for w in (self.drop_hint, self.mix_drop_hint,
                  self.btn_add_files, self.btn_add_folder, self.btn_remove, self.btn_clear,
                  self.combo_model, self.combo_device, self.combo_format, self.combo_pcm,
                  self.spin_bigshifts, self.spin_batch, self.check_tta,
                  self.edit_out, self.btn_out,
                  # 任务期间允许自由切换顶部页面浏览，但锁住表单/队列/语言防并发冲突
                  self.combo_lang,
                  self.mix_btn_add_files, self.mix_btn_add_folder, self.mix_btn_remove,
                  self.mix_btn_clear, self.mix_combo_format, self.mix_combo_pcm,
                  self.spin_vocal_gain, self.spin_inst_gain, *self.gain_sliders,
                  self.check_normalize,
                  self.mix_edit_out, self.mix_btn_out):
            w.setEnabled(not busy)
        self.progress.setEnabled(busy)
        self.list_files.setEnabled(not busy)
        self.mix_list.setEnabled(not busy)
        if busy:
            self._tick_timer.start()
            self._anim_timer.start()
        else:
            self._tick_timer.stop()
            self._anim_timer.stop()
            self._active_item = None
            self._job_mode = ""
            self._job_state = {}
            self._cancelling = False
            self.progress.setRange(0, 100)
            self._sync_pcm_enabled()
        self._sync_action_state()

    # ---------- 查看日志 ----------

    def _open_log_dir(self) -> None:
        """打开日志所在文件夹（失败排错的统一入口）。

        打开文件夹而不是 .log 文件：日志在用户机器上未必有关联程序，打开
        文件夹一定可用，用户也能顺手把文件发出去。目录不可用（只读安装目录
        等）时不抛异常——"想看日志"不能反过来再崩一次。
        """
        try:
            target = ensure_log_dir()  # 日志文件还没生成时，先把它所在的目录建出来
            opened = target is not None and QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(target)))
        except Exception as e:  # repo_root 抛错/打开失败都降级成一句提示
            opened = False
            log_exception("打开日志文件夹失败", e)
        if opened:
            return
        QMessageBox.information(
            self, self._tr("msg.log_open_fail_title"),
            self._tr("msg.log_open_fail_body"))

    # ---------- 最小化到托盘 ----------

    def _setup_tray(self) -> None:
        """托盘图标不常驻：只有最小化且勾选时才出现。系统没有托盘则禁用勾选。"""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.check_minimize_tray.setEnabled(False)
            return
        tray = QSystemTrayIcon(QIcon(str(_ICON)), self)
        tray.setToolTip(self._tr("tray.tooltip"))
        # setContextMenu 不接管所有权，菜单必须挂住，否则右键是空的
        menu = QMenu(self)
        act_show = menu.addAction(self._tr("tray.show"))
        act_quit = menu.addAction(self._tr("tray.quit"))
        act_show.triggered.connect(self._restore_from_tray)
        # 窗口已经隐藏，关掉它不是最后一个可见窗口，quitOnLastWindowClosed 不会结束事件循环。
        act_quit.triggered.connect(self._quit_from_tray)
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.messageClicked.connect(self._on_tray_message_clicked)
        self._tray = tray
        self._tray_menu = menu
        self._tray_act_show = act_show
        self._tray_act_quit = act_quit

    def _notify_completion(self, title: str, msg: str, out_dir: str) -> None:
        """后台/托盘/未聚焦状态完成任务时推送系统托盘气泡通知。"""
        if self._tray is None or not QSystemTrayIcon.isSystemTrayAvailable():
            return
        if self.isVisible() and self.isActiveWindow():
            return
        self._last_notify_out_dir = out_dir
        if not self._tray.isVisible():
            self._tray.show()
        self._tray.showMessage(title, msg, QSystemTrayIcon.MessageIcon.Information, 5000)

    def _on_tray_message_clicked(self) -> None:
        self._restore_from_tray()
        if self._last_notify_out_dir and Path(self._last_notify_out_dir).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._last_notify_out_dir))

    def _on_tray_activated(self, reason) -> None:
        # Windows 左键是 Trigger，双击才是 DoubleClick。两种都回到主窗口。
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._restore_from_tray()

    def _should_minimize_to_tray(self) -> bool:
        if self._tray is None or not QSystemTrayIcon.isSystemTrayAvailable():
            return False
        return self.check_minimize_tray.isChecked()

    def _hide_to_tray(self) -> None:
        # hide 而不是 close：分离线程和事件循环继续跑；真正退出仍走 closeEvent。
        # 未勾选或系统没有托盘时什么都不做，最小化仍留在任务栏。
        if not self._should_minimize_to_tray():
            return
        self._tray.show()
        self.hide()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.setWindowState(self.windowState() & ~Qt.WindowMinimized)
        self.raise_()
        self.activateWindow()
        if self._tray is not None:
            self._tray.hide()

    def _quit_from_tray(self) -> None:
        self._quit_after_close = True
        self.close()
        # 关窗被 wait 超时拦住时先不 quit，等线程结束回调里的 close() 成功后再退。
        if self._quit_after_close and not self._close_after_stop:
            self._quit_after_close = False
            QApplication.quit()

    # ---------- 生命周期 ----------

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            if not self._busy:
                self._taskbar.clear(self._hwnd())
            if self._tray is not None and self._tray.isVisible() and self.isVisible():
                self._tray.hide()
            return
        if event.type() != QEvent.Type.WindowStateChange:
            return
        if not (self.isMinimized() and self._should_minimize_to_tray()):
            return
        # changeEvent 里直接 hide() 会把最小化状态机弄乱，等这一轮事件结束再藏
        QTimer.singleShot(0, self._hide_to_tray)

    def _stop_thread_for_close(self, worker, thread, timeout: int) -> bool:
        """cancel/quit/wait 的返回值都要看。线程已停（含已回收）返回 True。

        只有 wait 返回 False 才表示还在跑。cancel/quit 的 None 不是失败。
        已回收线程走 _is_thread_running，不再 quit/wait。
        """
        if not self._is_thread_running(thread):
            return True
        cancelled = worker.cancel() if worker is not None else None
        quitted = thread.quit()
        waited = thread.wait(timeout)
        # wait 成功说明线程已经停了，cancel/quit 的 False 不能把窗口卡住。
        still_running = waited is False or self._is_thread_running(thread)
        stop_failed = waited is False or cancelled is False or quitted is False
        if stop_failed and still_running:
            self._listen_for_thread_exit(thread)
            return False
        return True

    def _listen_for_thread_exit(self, thread) -> None:
        key = id(thread)
        if key in self._close_listened:
            return
        finished = getattr(thread, "finished", None)
        connect = getattr(finished, "connect", None)
        if connect is None:
            self._close_listened.add(key)
            return
        self._close_listened.add(key)
        single = getattr(Qt, "SingleShotConnection", None)
        try:
            if single is not None:
                connect(self._on_task_thread_finished, single)
            else:
                connect(self._on_task_thread_finished)
        except TypeError:
            connect(self._on_task_thread_finished)

    def _any_task_thread_running(self) -> bool:
        for attr in (
            "_thread",
            "_mix_thread",
            "_dl_thread",
            "_cuda_thread",
            "_upd_dl_thread",
        ):
            if self._is_thread_running(getattr(self, attr, None)):
                return True
        return False

    def _detach_silent_update_check(self) -> None:
        """关窗时不让静默 GitHub 检查卡住退出：取消关联并托管到线程自然结束。"""
        thread = getattr(self, "_upd_check_thread", None)
        if not self._is_thread_running(thread):
            return
        thread.quit()
        if thread.wait(100):
            return
        thread.setParent(None)
        _DETACHED_THREADS.append(thread)

        def _cleanup(t=thread):
            if t in _DETACHED_THREADS:
                _DETACHED_THREADS.remove(t)

        thread.finished.connect(_cleanup)
        self._upd_check_thread = None
        self._upd_check_worker = None

    def _on_task_thread_finished(self) -> None:
        """线程真正结束：若关窗还挂着，再 close 一次。同步重入交给定时器。"""
        if not self._close_after_stop or self._any_task_thread_running():
            return
        if self._close_guard:
            QTimer.singleShot(0, self._on_task_thread_finished)
            return
        self.close()
        if self._quit_after_close and not self._close_after_stop:
            self._quit_after_close = False
            QApplication.quit()

    def closeEvent(self, event) -> None:
        # wait 超时的回调里会再 close()。同步重入时不要再走一遍 cancel/wait。
        if self._close_guard:
            event.ignore()
            return
        self._close_guard = True
        try:
            self._closing = True
            self._tick_timer.stop()
            self._anim_timer.stop()
            self._active_item = None
            self._taskbar.clear(self._hwnd())
            if self._tray is not None:
                self._tray.hide()
            self._save_settings()
            self._detach_silent_update_check()
            # 统一走 _is_thread_running：任务跑完后 QThread 已被 deleteLater 回收，
            # 裸调 isRunning() 抛的 RuntimeError 会逃出 closeEvent，后面几个线程就
            # 不再 cancel+wait（运行中的 QThread 带活销毁 → 进程 abort）。
            jobs = (
                (getattr(self, "_worker", None), getattr(self, "_thread", None), 5000),
                (getattr(self, "_mix_worker", None), getattr(self, "_mix_thread", None), 5000),
                (getattr(self, "_dl_worker", None), getattr(self, "_dl_thread", None), 3000),
                (getattr(self, "_cuda_worker", None), getattr(self, "_cuda_thread", None), 3000),
                (
                    getattr(self, "_upd_dl_worker", None),
                    getattr(self, "_upd_dl_thread", None),
                    3000,
                ),
            )
            pending = False
            for worker, thread, timeout in jobs:
                if not self._stop_thread_for_close(worker, thread, timeout):
                    pending = True
            if pending:
                self._close_after_stop = True
                self._cancelling = True
                self.btn_cancel.setEnabled(False)
                self.label_status.setText(self._tr("status.stopping"))
                if not self.isVisible():
                    self._restore_from_tray()
                event.ignore()
                return
            self._close_after_stop = False
            self._taskbar.release()
            super().closeEvent(event)
        finally:
            self._close_guard = False


def run(
    cli_paths: list[str] | None = None,
    bind_activate: Callable[[Callable[[list[str]], None]], None] | None = None,
) -> int:
    # 安装场景：--model-dir 指向安装目录下的 models（环境变量让 uvr_lite.download 复用）
    if "--model-dir" in sys.argv:
        idx = sys.argv.index("--model-dir")
        if idx + 1 < len(sys.argv):
            os.environ["UVR_MODEL_DIR"] = sys.argv[idx + 1]
    # Windows 任务栏图标跟随窗口图标（否则显示 Python 默认图标）
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("uvr-lite")
    app = QApplication(sys.argv)
    app.setApplicationName("uvr-lite")
    app.setWindowIcon(QIcon(str(_ICON)))
    win = MainWindow()
    apply_theme(app, win, lang=win._lang)
    if bind_activate is not None:
        bind_activate(win.activate_requested.emit)
    initial_paths = cli_paths if cli_paths is not None else extract_cli_paths(sys.argv[1:])
    if initial_paths:
        win.intake_external_paths(initial_paths)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run())
