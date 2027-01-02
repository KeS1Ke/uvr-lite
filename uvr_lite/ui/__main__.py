"""无控制台启动入口：pythonw.exe -m uvr_lite.ui

日志在这里初始化：UI 由 pythonw 启动，没有控制台（未捕获异常的 traceback
打出来也没人看得见，等于丢弃），不先落盘就无从排错。
"""

import os
import sys
import threading
import traceback
from collections.abc import Callable

from ..log import ensure_log_dir, get_logger
from .desktop import SingleInstanceGuard, detect_gpu_info, format_diagnostics
from .i18n import detect_system_lang, normalize_lang, tr
from .main import extract_cli_paths, run

_in_excepthook = False


def _show_crash_dialog(exc_text: str) -> None:
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    try:
        from PySide6.QtCore import QSettings, QUrl
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance()
        if app is None:
            return
        saved = normalize_lang(QSettings("uvr-lite", "uvr-lite").value("language", None))
        lang = saved if saved is not None else detect_system_lang()
        from ..download import cuda_torch_installed

        diag = format_diagnostics(
            exc_text, gpu=detect_gpu_info(), cuda_installed=cuda_torch_installed()
        )
        box = QMessageBox()
        box.setIcon(QMessageBox.Critical)
        box.setWindowTitle(tr("crash.title", lang))
        box.setText(tr("crash.body", lang))
        box.setDetailedText(diag)
        btn_log = box.addButton(tr("crash.btn_open_log", lang), QMessageBox.ActionRole)
        btn_copy = box.addButton(tr("crash.btn_copy", lang), QMessageBox.ActionRole)
        box.addButton(tr("msg.btn_ok", lang), QMessageBox.AcceptRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_log:
            target = ensure_log_dir()
            if target is not None:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
        elif clicked is btn_copy and app.clipboard() is not None:
            app.clipboard().setText(diag)
    except Exception:
        pass


def _install_excepthook() -> None:
    """未捕获异常先写日志并弹出脱敏诊断对话框，再交回原 hook。"""
    original = sys.excepthook

    def hook(etype, value, tb):
        global _in_excepthook
        if issubclass(etype, KeyboardInterrupt):
            if original is not None:
                original(etype, value, tb)
            return
        get_logger("uvr_lite.ui").exception(
            "界面发生未捕获异常", exc_info=(etype, value, tb)
        )
        if not _in_excepthook:
            _in_excepthook = True
            try:
                exc_text = "".join(traceback.format_exception(etype, value, tb))
                _show_crash_dialog(exc_text)
            finally:
                _in_excepthook = False
        if original is not None:
            original(etype, value, tb)

    sys.excepthook = hook


def main() -> int:
    ensure_log_dir()
    _install_excepthook()
    cli_paths = extract_cli_paths(sys.argv[1:])

    guard: SingleInstanceGuard | None = None
    lock = threading.Lock()
    pending: list[list[str]] = []
    handler_ref: list[Callable[[list[str]], None]] = []

    def _on_activate(paths: list[str]) -> None:
        with lock:
            cb = handler_ref[0] if handler_ref else None
            if cb is None:
                pending.append(paths)
                return
        cb(paths)

    allow_multi = (
        os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        or os.environ.get("UVR_ALLOW_MULTI") == "1"
    )
    if not allow_multi:
        guard = SingleInstanceGuard()
        if not guard.try_acquire(_on_activate, paths=cli_paths):
            return 0

    def _bind(callback: Callable[[list[str]], None]) -> None:
        with lock:
            handler_ref.append(callback)
            queued = list(pending)
            pending.clear()
        for paths in queued:
            callback(paths)

    try:
        return run(cli_paths=cli_paths, bind_activate=_bind)
    finally:
        if guard is not None:
            guard.close()


if __name__ == "__main__":
    sys.exit(main())
