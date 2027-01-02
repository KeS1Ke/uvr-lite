"""Launch the desktop app from a configured source checkout."""

import subprocess
import sys
from pathlib import Path


def _maybe_reexec_venv() -> None:
    if sys.platform != "win32":
        return
    venv_dir = (Path(__file__).resolve().parent / ".venv").resolve()
    venv_pyw = venv_dir / "Scripts" / "pythonw.exe"
    if not venv_pyw.is_file():
        return
    try:
        Path(sys.executable).resolve().relative_to(venv_dir)
    except ValueError:
        subprocess.Popen([str(venv_pyw), str(Path(__file__).resolve()), *sys.argv[1:]])
        raise SystemExit(0) from None


if __name__ == "__main__":
    _maybe_reexec_venv()
    from uvr_lite.ui.__main__ import main

    raise SystemExit(main())
