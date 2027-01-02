"""Build the dependency-free Rust audio library beside its ctypes binding."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    if shutil.which("rustc") is None:
        raise SystemExit(
            "rustc not found on PATH. Install Rust 1.73+ (https://rustup.rs) and retry."
        )
    target = ROOT / ".artifacts" / "native"
    target.mkdir(parents=True, exist_ok=True)
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    lib = target / ("uvr_dsp" + suffix)
    compiler = ["rustc"]
    if sys.platform == "win32" and shutil.which("rustup"):
        # LLVM-MinGW needs the gnullvm target instead of GCC's libgcc.
        tools = subprocess.check_output(["rustup", "toolchain", "list"], text=True)
        if "stable-x86_64-pc-windows-gnullvm" in tools and shutil.which("x86_64-w64-mingw32-clang"):
            compiler.append("+stable-x86_64-pc-windows-gnullvm")
    subprocess.run(
        [*compiler, "--edition=2021", "--crate-type=cdylib", "-O", "-C", "panic=abort",
         str(ROOT / "native/lib.rs"), "-o", str(lib)],
        env=dict(os.environ, TMP=str(target), TEMP=str(target), TMPDIR=str(target)),
        check=True,
    )
    dest = ROOT / "uvr_lite" / lib.name
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.copyfile(lib, tmp)
    try:
        os.replace(tmp, dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    build()
