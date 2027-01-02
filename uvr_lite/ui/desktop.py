"""Windows-first desktop integration helpers (stdlib + ctypes only).

Provides GPU hardware probing, Windows taskbar progress (ITaskbarList3 COM),
single-instance IPC guard, file-manager reveal, and sanitized diagnostics.
Zero extra pip dependencies, zero QtNetwork, zero top-level torch import.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import platform
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .. import __version__

# ---------- 1. GPU hardware probe ----------


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_mb: int

    @property
    def vram_gb(self) -> float:
        return round(self.vram_mb / 1024.0, 1)


_UNSET = object()
_gpu_cache: GpuInfo | object | None = _UNSET


def detect_gpu_info(*, force: bool = False) -> GpuInfo | None:
    """Probe NVIDIA GPU name and VRAM via nvidia-smi (cached, fail-safe)."""
    global _gpu_cache
    if not force and _gpu_cache is not _UNSET:
        return _gpu_cache  # type: ignore[return-value]

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    best: GpuInfo | None = None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=flags,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line or "," not in line:
                    continue
                name_part, mem_part = line.rsplit(",", 1)
                name = name_part.strip()
                vram_mb = round(float(mem_part.strip()))
                if name and vram_mb > 0 and (best is None or vram_mb > best.vram_mb):
                    best = GpuInfo(name=name, vram_mb=vram_mb)
    except (OSError, subprocess.SubprocessError, ValueError):
        best = None

    _gpu_cache = best
    return best


def recommended_model_key(gpu: GpuInfo | None, cuda_installed: bool) -> str:
    """Recommend the best vocal separation tier for detected hardware."""
    if not cuda_installed or gpu is None or gpu.vram_mb < 3500:
        return "scnet_cpu"
    if gpu.vram_mb < 5800:
        return "mel_kim"
    if gpu.vram_mb < 7600:
        return "bs_revive2"
    return "bs_resurrection"


# ---------- 2. Windows Native Taskbar Progress (ITaskbarList3) ----------

_TBPF_NOPROGRESS = 0x0
_TBPF_INDETERMINATE = 0x1
_TBPF_NORMAL = 0x2
_TBPF_ERROR = 0x4

_COINIT_APARTMENTTHREADED = 0x2
_CLSCTX_INPROC_SERVER = 0x1
_RPC_E_CHANGED_MODE = 0x80010106


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


_CLSID_TASKBAR_LIST = _GUID(
    0x56FDF344, 0xFD6D, 0x11D0, (ctypes.c_ubyte * 8)(0x95, 0x8A, 0x00, 0x60, 0x97, 0xC9, 0xA0, 0x90)
)
_IID_ITASKBAR_LIST3 = _GUID(
    0xEA1AFB91, 0x9E28, 0x4B86, (ctypes.c_ubyte * 8)(0x90, 0xE9, 0x9E, 0x9F, 0x8A, 0x5E, 0xEF, 0xAF)
)


class TaskbarProgress:
    """Fail-safe ctypes COM wrapper for Windows ITaskbarList3 taskbar progress."""

    def __init__(self) -> None:
        self._obj: ctypes.c_void_p | None = None
        self._ole32 = None
        self._com_init = False
        self._failed = sys.platform != "win32"
        self._fn_release = None
        self._fn_set_value = None
        self._fn_set_state = None

    def _ensure_init(self) -> bool:
        if self._obj is not None:
            return True
        if self._failed or sys.platform != "win32":
            return False
        try:
            ole32 = ctypes.WinDLL("ole32")
            ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            ole32.CoInitializeEx.restype = ctypes.c_long
            ole32.CoCreateInstance.argtypes = [
                ctypes.POINTER(_GUID),
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            ole32.CoCreateInstance.restype = ctypes.c_long
            ole32.CoUninitialize.argtypes = []
            ole32.CoUninitialize.restype = None

            hr_init = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
            hr_u = hr_init & 0xFFFFFFFF
            if hr_init >= 0:
                self._com_init = True
            elif hr_u != _RPC_E_CHANGED_MODE:
                self._failed = True
                return False

            obj = ctypes.c_void_p()
            hr_create = ole32.CoCreateInstance(
                ctypes.byref(_CLSID_TASKBAR_LIST),
                None,
                _CLSCTX_INPROC_SERVER,
                ctypes.byref(_IID_ITASKBAR_LIST3),
                ctypes.byref(obj),
            )
            if hr_create < 0 or not obj.value:
                if self._com_init:
                    ole32.CoUninitialize()
                    self._com_init = False
                self._failed = True
                return False

            # IUnknown(0..2), ITaskbarList::HrInit(3)..SetActiveAlt(7),
            # ITaskbarList2::MarkFullscreenWindow(8),
            # ITaskbarList3::SetProgressValue(9), SetProgressState(10).
            vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
            fn_release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
            fn_hr_init = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtable[3])
            if fn_hr_init(obj) < 0:
                fn_release(obj)
                if self._com_init:
                    ole32.CoUninitialize()
                    self._com_init = False
                self._failed = True
                return False

            self._fn_release = fn_release
            self._fn_set_value = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64
            )(vtable[9])
            self._fn_set_state = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
            )(vtable[10])
            self._ole32 = ole32
            self._obj = obj
            return True
        except Exception:
            self._failed = True
            return False

    def set_progress(self, hwnd: int, value: int, maximum: int = 100) -> None:
        if not hwnd or not self._ensure_init():
            return
        total = max(1, int(maximum))
        done = max(0, min(int(value), total))
        with contextlib.suppress(Exception):
            self._fn_set_state(self._obj, ctypes.c_void_p(hwnd), _TBPF_NORMAL)
            self._fn_set_value(self._obj, ctypes.c_void_p(hwnd), done, total)

    def set_indeterminate(self, hwnd: int) -> None:
        if not hwnd or not self._ensure_init():
            return
        with contextlib.suppress(Exception):
            self._fn_set_state(self._obj, ctypes.c_void_p(hwnd), _TBPF_INDETERMINATE)

    def set_error(self, hwnd: int) -> None:
        if not hwnd or not self._ensure_init():
            return
        with contextlib.suppress(Exception):
            self._fn_set_state(self._obj, ctypes.c_void_p(hwnd), _TBPF_ERROR)

    def clear(self, hwnd: int) -> None:
        if not hwnd or not self._ensure_init():
            return
        with contextlib.suppress(Exception):
            self._fn_set_state(self._obj, ctypes.c_void_p(hwnd), _TBPF_NOPROGRESS)

    def release(self) -> None:
        if self._obj is not None and self._fn_release is not None:
            with contextlib.suppress(Exception):
                self._fn_release(self._obj)
        self._obj = None
        self._fn_release = None
        self._fn_set_value = None
        self._fn_set_state = None
        if self._com_init and self._ole32 is not None:
            with contextlib.suppress(Exception):
                self._ole32.CoUninitialize()
        self._com_init = False
        self._ole32 = None


# ---------- 3. Single-Instance Guard ----------


class SingleInstanceGuard:
    """Loopback TCP + lock-file single-instance coordinator."""

    def __init__(self, lock_path: Path | None = None) -> None:
        self.lock_path = (
            Path(lock_path)
            if lock_path is not None
            else Path(tempfile.gettempdir()) / "uvr-lite" / "instance.json"
        )
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._token = ""

    def _notify_existing(self, paths: list[str]) -> bool:
        if not self.lock_path.is_file():
            return False
        try:
            meta = json.loads(self.lock_path.read_text(encoding="utf-8"))
            port = int(meta["port"])
            token = str(meta["token"])
            if not (1 <= port <= 65535) or not token:
                return False
        except (OSError, ValueError, KeyError, TypeError):
            return False

        payload = (json.dumps({"token": token, "paths": paths}, ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3) as conn:
                conn.settimeout(0.3)
                conn.sendall(payload)
                reply = conn.recv(64)
                return reply.strip() == b"OK"
        except OSError:
            return False

    def try_acquire(
        self,
        on_activate: Callable[[list[str]], None],
        paths: list[str] | None = None,
    ) -> bool:
        """Acquire primary lock or forward activation + paths to running instance."""
        forward_paths = [str(p) for p in (paths or [])]
        if self._notify_existing(forward_paths):
            return False

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            sock.listen(8)
            sock.settimeout(0.25)
            port = sock.getsockname()[1]
        except OSError:
            sock.close()
            return True  # Fail open: do not block app startup if loopback bind fails.

        token = secrets.token_hex(16)
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.lock_path.with_name(f"{self.lock_path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(
                json.dumps({"port": port, "token": token}) + "\n", encoding="utf-8"
            )
            os.replace(tmp, self.lock_path)
        except OSError:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            sock.close()
            return True

        self._sock = sock
        self._token = token
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._serve,
            args=(on_activate,),
            name="uvr-lite-single-instance",
            daemon=True,
        )
        self._thread.start()
        return True

    def _serve(self, on_activate: Callable[[list[str]], None]) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop.is_set():
            try:
                conn, _ = sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            self._handle_client(conn, on_activate)

    def _handle_client(
        self, conn: socket.socket, on_activate: Callable[[list[str]], None]
    ) -> None:
        with conn:
            conn.settimeout(0.5)
            chunks = bytearray()
            try:
                while len(chunks) < 65536:
                    part = conn.recv(4096)
                    if not part:
                        break
                    chunks.extend(part)
                    if b"\n" in part:
                        break
                line = chunks.split(b"\n", 1)[0].decode("utf-8", errors="replace")
                msg = json.loads(line)
            except (OSError, ValueError):
                return
            if not isinstance(msg, dict):
                return
            if not secrets.compare_digest(str(msg.get("token") or ""), self._token):
                return
            raw_paths = msg.get("paths")
            paths = [str(p) for p in raw_paths] if isinstance(raw_paths, list) else []
            with contextlib.suppress(OSError):
                conn.sendall(b"OK\n")
            with contextlib.suppress(Exception):
                on_activate(paths)

    def close(self) -> None:
        self._stop.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        token, self._token = self._token, ""
        if token and self.lock_path.is_file():
            try:
                meta = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if meta.get("token") == token:
                    self.lock_path.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass


# ---------- 4. File Manager Reveal & Diagnostics ----------


def reveal_in_explorer(path: Path) -> bool:
    """Reveal a file in the OS file manager, falling back to its parent directory."""
    target = Path(path)
    try:
        if sys.platform == "win32":
            if target.exists():
                subprocess.Popen(["explorer", "/select,", str(target.resolve())])
                return True
            if target.parent.is_dir():
                subprocess.Popen(["explorer", str(target.parent.resolve())])
                return True
            return False
        if sys.platform == "darwin":
            if target.exists():
                subprocess.Popen(["open", "-R", str(target.resolve())])
                return True
            if target.parent.is_dir():
                subprocess.Popen(["open", str(target.parent.resolve())])
                return True
            return False
        folder = target.parent if target.is_file() or not target.exists() else target
        if folder.is_dir():
            subprocess.Popen(["xdg-open", str(folder.resolve())])
            return True
    except OSError:
        return False
    return False


def _sanitize_text(text: str) -> str:
    home = str(Path.home())
    if not home:
        return text
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    return re.sub(re.escape(home), "<USER_HOME>", text, flags=flags)


def format_diagnostics(
    exc_text: str,
    *,
    gpu: GpuInfo | None = None,
    cuda_installed: bool = False,
) -> str:
    """Build a concise, sanitized diagnostic block for error dialogs / bug reports."""
    gpu_desc = f"{gpu.name} ({gpu.vram_gb} GB)" if gpu is not None else "None detected"
    cuda_desc = "installed" if cuda_installed else "not installed"
    lines = [
        f"uvr-lite: {__version__}",
        f"OS: {platform.system()} {platform.release()} ({platform.machine()})",
        f"Python: {platform.python_version()}",
        f"CPU: {os.cpu_count() or 1} threads",
        f"GPU: {gpu_desc}",
        f"CUDA engine: {cuda_desc}",
    ]
    cleaned = _sanitize_text((exc_text or "").strip())
    if cleaned:
        lines.extend(["", "Traceback:", cleaned])
    return "\n".join(lines)
