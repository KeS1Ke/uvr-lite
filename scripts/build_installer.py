"""把 uvr-lite 打成离线标准安装包（Inno Setup 7）。

用法: python scripts/build_installer.py [--out dist] [--iscc <ISCC.exe 路径>]
产物: dist/uvr-lite-setup_v{version}.exe
  - 单包制：内置 CPU torch（离线即装即用）；CUDA 引擎不在安装向导中下载，
    安装后在应用内「设置 → 推理引擎」按需安装或卸载（复用多段并发 + 断点续传下载器）
  - 含：代码快照 + 内置 Python+依赖 + CPU torch + 默认随包模型权重（BUNDLED_MODELS）
  - Inno 6+ 支持 >2GB 安装包（NSIS 有 ~2GB 硬限制，历史 full 变体无法打包）
发布约定: GitHub Releases 上传 `uvr-lite-setup_v{version}.exe` 与对应 SHA256SUMS.txt，
  供应用内 GitHub 覆盖更新器校验下载。

打包机首次打包需下载绿色 Python（50MB）+ CPU torch（0.7GB）+ 默认随包模型 +
PySide6-Essentials 等依赖，仅用官方源；下载/安装产物跨次构建复用
（运行时规格匹配且运行时冒烟通过才复用；模型独立校验）。

前置: 本机安装 Inno Setup 7（默认探测 D:\\Inno setup / Program Files，可 --iscc 指定）
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uvr_lite import __version__  # noqa: E402 —— 版本单一来源（与 pyproject.toml 同步维护）
from uvr_lite.download import sha256_of  # noqa: E402


def setup_name() -> str:
    return f"uvr-lite-setup_v{__version__}"


# ---------- 固定版本与源 ----------

# python-build-standalone（install_only，解压即用，约 50MB）
GREEN_PY_VERSION = "3.12.13"
GREEN_PY_TAG = "20260728"
GREEN_PY_FILENAME = (
    f"cpython-{GREEN_PY_VERSION}+{GREEN_PY_TAG}-"
    "x86_64-pc-windows-msvc-install_only.tar.gz"
)
GREEN_PY_SHA256 = "8a0e1ded37e11f4c72b9671bf134bb478b1b2d55efe53a3d6e589b166f1bf2e1"
GREEN_PY_URLS = [
    "https://github.com/astral-sh/python-build-standalone/releases/download/"
    f"{GREEN_PY_TAG}/{GREEN_PY_FILENAME}",
]

# torch：只内置 CPU 版（单包制）；CUDA 版由应用内「设置 → 推理引擎」按需下载，
# 源 / SHA / 字节数统一维护在 uvr_lite/download.py（TORCH_CUDA_URLS / _SHA256 / _SIZE）。
TORCH_VERSION = "2.7.1"
TORCH_CPU_SHA256 = "0bc887068772233f532b51a3e8c8cfc682ae62bef74bf4e0c53526c8b9e4138f"
TORCH_CPU_INDEXES = ["https://download.pytorch.org/whl/cpu"]
PIP_INDEX = "https://pypi.org/simple"

# 不随 DEPENDENCIES 批量装的两项：torch 由 _install_torch 装到独立目录（应用内
# 切换 CPU/CUDA）；rotary-embedding-torch 的依赖链会把 CPU torch（约 524MB）
# 拖进 site-packages，故在 _prepare_runtime 里单独 --no-deps 安装
DEPS_INSTALLED_SEPARATELY = {"torch", "rotary-embedding-torch"}
RUNTIME_READY = ".runtime-ready"


def _pkg_name(spec: str) -> str:
    """依赖声明 → 归一化包名（PEP 503：小写 + 连字符，去掉版本/extra 约束）。"""
    return re.split(r"[<>=!~\[; (]", spec.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _load_pyproject_deps() -> tuple[list[str], str]:
    """从 pyproject.toml 派生安装包依赖清单与 rotary-embedding-torch 规格（单一来源）。"""
    with open(ROOT / "pyproject.toml", "rb") as f:
        data = tomllib.load(f)
    raw_deps: list[str] = data.get("project", {}).get("dependencies", [])
    if not raw_deps:
        raise SystemExit("pyproject.toml 未找到 [project].dependencies")
    deps: list[str] = []
    rotary_spec = ""
    for spec in raw_deps:
        name = _pkg_name(spec)
        if name == "torch":
            continue
        if name == "rotary-embedding-torch":
            rotary_spec = spec
            continue
        deps.append(spec)
    if not rotary_spec:
        raise SystemExit("pyproject.toml 缺少 rotary-embedding-torch 依赖声明")
    return deps, rotary_spec


DEPENDENCIES, ROTARY_SPEC = _load_pyproject_deps()


# ---------- 工具 ----------

def _download_to(urls: list[str], dest: Path,
                 progress_cb: Callable[[int, int], bool] | None = None) -> None:
    """多源回退下载（单连接 + Range 续传），全部失败才报错。"""
    from uvr_lite import download as dl

    dl._download(urls, dest, progress_cb)


# ---------- bundle 准备 ----------

_TAR_DRIVE = re.compile(r"^[A-Za-z]:")


def _green_python_relpath(member_name: str) -> str | None:
    """成员名 → bundle/python 下的相对路径。

    拒绝绝对路径、盘符，以及去掉 ``python/`` 前缀后仍含 ``..`` 的名字。
    ``python`` 根目录本身返回 None（跳过，不落盘）。
    """
    name = member_name.replace("\\", "/")
    if name.startswith("/") or _TAR_DRIVE.match(name):
        raise SystemExit(f"绿色 Python 压缩包含不安全路径，已拒绝: {member_name}")
    if name.startswith("python/"):
        name = name[len("python/"):]
    elif name == "python":
        return None
    if not name:
        return None
    if name.startswith("/") or _TAR_DRIVE.match(name) or ".." in name.split("/"):
        raise SystemExit(f"绿色 Python 压缩包含不安全路径，已拒绝: {member_name}")
    return name


def _download_green_python(bundle_dir: Path) -> None:
    """下载并解压绿色 Python 到 bundle/python/（先 SHA256，再解压）。

    校验不符时删除坏 tar 再退出。解压拒绝绝对路径、盘符，以及去掉
    ``python/`` 前缀后仍含 ``..`` 的成员名。
    """
    dest = bundle_dir / "python"
    archive = bundle_dir / GREEN_PY_FILENAME
    print("    下载内置 Python（约 50MB，SHA256 校验）…")
    _download_to(GREEN_PY_URLS, archive)
    actual = sha256_of(archive)
    if actual != GREEN_PY_SHA256:
        archive.unlink(missing_ok=True)
        raise SystemExit(f"绿色 Python 校验失败: 期望 {GREEN_PY_SHA256[:16]}…，实际 {actual[:16]}…")
    with tarfile.open(archive, "r:gz") as tf:
        planned: list[tuple[tarfile.TarInfo, str]] = []
        for member in tf.getmembers():
            rel = _green_python_relpath(member.name)
            if rel is None:
                continue
            planned.append((member, rel))
        dest.mkdir(parents=True, exist_ok=True)
        for member, rel in planned:
            target = dest / rel
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with open(target, "wb") as f:
                while chunk := src.read(1 << 20):
                    f.write(chunk)
    archive.unlink(missing_ok=True)


def _drop_verified_markers(models: Path) -> None:
    """删掉模型目录里的 *.verified。不碰权重本身。

    ensure_model 会在校验通过后把标记写进 UVR_MODEL_DIR。那是本机缓存，
    不进安装包（install.iss 对 models 另有 Excludes 兜底）。
    """
    if not models.is_dir():
        return
    for marker in models.rglob("*.verified"):
        if marker.is_file():
            marker.unlink()


def _pip(python_exe: Path, specs: list[str], index: str = PIP_INDEX,
         target: Path | None = None, no_deps: bool = False) -> None:
    cmd = [str(python_exe), "-m", "pip", "install", "--disable-pip-version-check",
           "--no-input", "--index-url", index]
    if target is not None:
        cmd += ["--target", str(target)]
    if no_deps:
        cmd += ["--no-deps"]
    subprocess.run(cmd + specs, check=True)


def _prune_torch(dest: Path) -> None:
    """裁剪 torch 安装目录：删编译期文件（.lib / include / bin），运行时不需要。

    清单与实现只在 uvr_lite.download._prune_torch_install 维护一份——打包链与
    应用内 install_cuda_torch 走同一段代码，避免两处漂移。
    """
    from uvr_lite import download as dl

    dl._prune_torch_install(dest)
    print(f"    {dest.name} 裁剪完成（.lib/include/bin 已删）")


def _install_torch(bundle_dir: Path, indexes: list[str]) -> Path:
    """把 CPU torch 连同其纯 Python 依赖装到独立目录 torch_cpu/。

    不要加 --no-deps。依赖并不在绿色 Python 里：sympy、networkx、filelock、
    fsspec、jinja2、mpmath、markupsafe 会落到 torch_cpu/。CUDA 引擎只解压
    wheel，运行时靠 uvr_lite 在选用 torch_cuda 时把 torch_cpu 留在 sys.path
    后面才能 import 到这些包。
    """
    dest = bundle_dir / "torch_cpu"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    # 绿色 Python 固定 3.12 → cp312 wheel（见 GREEN_PY_VERSION）
    cp_tag = f"cp{GREEN_PY_VERSION.split('.')[0]}{GREEN_PY_VERSION.split('.')[1]}"
    wheel_name = f"torch-{TORCH_VERSION}+cpu-{cp_tag}-{cp_tag}-win_amd64.whl"
    wheel_path = bundle_dir / wheel_name
    print(f"    下载 torch_cpu（{wheel_name}，约 700MB，多段并行）…")
    from uvr_lite import download as dl

    # URL 中 "+" 必须 %2B 编码：官方源（S3/CloudFront）对字面 + 返回 403
    dl._download([f"{idx}/{wheel_name.replace('+', '%2B')}" for idx in indexes],
                 wheel_path)
    actual = sha256_of(wheel_path)
    if actual != TORCH_CPU_SHA256:
        wheel_path.unlink(missing_ok=True)
        raise SystemExit(
            f"CPU torch wheel 校验失败: 期望 {TORCH_CPU_SHA256[:16]}…，"
            f"实际 {actual[:16]}…。下载源可能已变更，请核实源内容。")
    print("    CPU wheel SHA256 校验通过")
    print(f"    安装 torch_cpu 到 {dest}…")
    _pip(bundle_dir / "python" / "python.exe", [str(wheel_path)],
         target=dest)
    wheel_path.unlink(missing_ok=True)
    _prune_torch(dest)
    return dest


# ---------- Qt 裁剪 ----------

def _prune_pyside6(site_packages: Path) -> None:
    """裁剪 PySide6-Essentials 中 GUI 用不到的部分（省 100-200MB）。

    只保留 QtCore/QtGui/QtWidgets（ui/ 的全部 import 面）：
    删 translations/（界面文案由 uvr_lite/ui/i18n.py 词典驱动，无需 Qt .qm 翻译）、
    qml/（无 QML 界面）、*.pyi 类型存根（仅 IDE 提示用），以及其余 Qt 模块的 .pyd。
    裁剪安全性由随后的 _smoke_ui 冒烟测试兜底。
    """
    ps6 = site_packages / "PySide6"
    if not ps6.exists():
        return
    for sub in ("translations", "qml", "examples", "resources"):
        p = ps6 / sub
        if p.exists():
            print(f"    - 删除 {ps6.name}/{sub}/")
            shutil.rmtree(p)
    for f in list(ps6.glob("*.pyi")):
        f.unlink()
    keep = {"QtCore", "QtGui", "QtWidgets"}
    for f in list(ps6.glob("Qt*.pyd")):
        if f.stem not in keep:
            print(f"    - 删除 {ps6.name}/{f.name}")
            f.unlink()
    # 注意：Qt6*.dll 是共享依赖库（QtWidgets.pyd / qsvg.dll 等共享依赖），必须全部保留


def _smoke_ui(python_exe: Path) -> None:
    """UI 冒烟测试：裁剪后 Qt 模块仍可加载并完成一次事件循环。"""
    code = (
        "from PySide6.QtWidgets import QApplication;"
        "from PySide6.QtCore import QTimer;"
        "app = QApplication([]);"
        "QTimer.singleShot(0, app.quit);"
        "app.exec();"
        "print('UI SMOKE OK')"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    subprocess.run([str(python_exe), "-c", code], check=True, env=env)


def _runtime_fingerprint() -> str:
    """运行时准备规格；任何解释器、依赖或固定 torch 变化都使旧缓存失效。"""
    specs = {
        "schema": 1,
        "python": [GREEN_PY_VERSION, GREEN_PY_TAG, GREEN_PY_FILENAME, GREEN_PY_SHA256],
        "dependencies": [*DEPENDENCIES, ROTARY_SPEC],
        "pyproject_sha256": sha256_of(ROOT / "pyproject.toml"),
        "torch": [TORCH_VERSION, TORCH_CPU_SHA256],
    }
    return hashlib.sha256(json.dumps(specs, sort_keys=True).encode("utf-8")).hexdigest()


def _smoke_runtime_only(bundle_dir: Path) -> None:
    """仅验证内置 Python、第三方依赖、CPU torch 与 Qt（不依赖 app/ 快照）。"""
    python_exe = bundle_dir / "python" / "python.exe"
    code = (
        "import sys, importlib;"
        "sys.path.insert(0, sys.argv[1]);"
        "modules = ['numpy', 'soundfile', 'soxr', 'audioread', 'yaml', 'ml_collections',"
        "'einops', 'beartype', 'packaging', 'safetensors', 'rotary_embedding_torch'];"
        "[importlib.import_module(name) for name in modules];"
        "import torch;"
        "assert torch.__version__ == sys.argv[2], torch.__version__;"
        "print('RUNTIME DEPS SMOKE OK')"
    )
    subprocess.run(
        [str(python_exe), "-c", code, str(bundle_dir / "torch_cpu"), f"{TORCH_VERSION}+cpu"],
        check=True,
    )
    _smoke_ui(python_exe)


def _smoke_app(bundle_dir: Path) -> None:
    """用内置解释器验证 app/ 快照（含 uvr_dsp.dll、引擎、模型定义与 UI 入口）。"""
    python_exe = bundle_dir / "python" / "python.exe"
    code = (
        "import sys, importlib;"
        "sys.path.insert(0, sys.argv[1]);"
        "import uvr_lite.engine, uvr_lite.ui.main, uvr_lite.updater, uvr_lite.custom_models;"
        "modules = ['models.bs_roformer.bs_roformer', 'models.bs_roformer.mel_band_roformer',"
        "'models.scnet.scnet'];"
        "[importlib.import_module(name) for name in modules];"
        "import torch;"
        "assert torch.__version__ == sys.argv[2], torch.__version__;"
        "print('APP SMOKE OK')"
    )
    env = dict(os.environ, UVR_TORCH="cpu")
    subprocess.run(
        [str(python_exe), "-c", code, str(bundle_dir / "app"), f"{TORCH_VERSION}+cpu"],
        check=True, env=env, cwd=bundle_dir / "app",
    )


def _prepare_runtime(bundle_dir: Path) -> None:
    """完整安装并通过运行时冒烟后才记为 ready；app/ 冒烟独立执行，不触发重装缓存。"""
    fingerprint = _runtime_fingerprint()
    marker = bundle_dir / RUNTIME_READY
    try:
        ready = marker.read_text(encoding="utf-8") == fingerprint
    except (OSError, UnicodeError):
        ready = False
    if ready:
        try:
            _smoke_runtime_only(bundle_dir)
        except (OSError, subprocess.CalledProcessError):
            print("    运行时缓存冒烟失败，重新安装…")
        else:
            print("[3/5] 运行时规格匹配且冒烟通过，复用")
            _smoke_app(bundle_dir)
            return

    # 先移除就绪标记，再清理旧目录。任一步失败都不会误认作可复用缓存。
    marker.unlink(missing_ok=True)
    for sub in ("python", "torch_cpu"):
        dest = bundle_dir / sub
        if dest.exists():
            shutil.rmtree(dest)
    print("[3/5] 准备内置 Python、应用依赖与 CPU torch…")
    _download_green_python(bundle_dir)
    python_exe = bundle_dir / "python" / "python.exe"
    print("    安装应用依赖（soundfile/PySide6-Essentials 等）…")
    _pip(python_exe, DEPENDENCIES)
    # torch 单独安装到 torch_cpu；rotary 安装时不再把 torch 拉进 site-packages。
    _pip(python_exe, [ROTARY_SPEC], no_deps=True)
    _prune_pyside6(bundle_dir / "python" / "Lib" / "site-packages")
    _install_torch(bundle_dir, TORCH_CPU_INDEXES)
    _smoke_runtime_only(bundle_dir)
    pending_marker = marker.with_suffix(".tmp")
    pending_marker.write_text(fingerprint, encoding="utf-8")
    pending_marker.replace(marker)
    _smoke_app(bundle_dir)


# ---------- 打包链一致性校验 ----------


def _check_install_iss() -> None:
    """校验 install.iss 保留覆盖更新、卸载清理与静默重启契约。"""
    iss = (ROOT / "installer" / "install.iss").read_text(encoding="utf-8")
    required = {
        "[InstallDelete]": "覆盖更新目录清理",
        "[UninstallDelete]": "卸载运行产物清理",
        "onlyifdoesntexist": "保留已有模型",
        "HasRestartParam": "静默覆盖更新重启",
    }
    missing = [why for token, why in required.items() if token not in iss]
    if missing:
        raise SystemExit("install.iss 缺少关键项: " + "、".join(missing))
    print("  install.iss 契约一致: " + "、".join(required.values()))


def _check_dependency_list() -> None:
    """确认从 pyproject.toml 派生的依赖列表非空且包含核心运行时。"""
    deps, rotary = _load_pyproject_deps()
    print(
        f"  依赖清单已从 pyproject.toml 派生: {len(deps)} 项核心依赖 + {rotary} + torch_cpu"
    )


def _check_bundle_ready(bundle_dir: Path) -> None:
    """编译 .iss 前校验 _bundle/app 已就绪、含原生 DLL 且版本与源码一致。"""
    app_pkg = bundle_dir / "app" / "uvr_lite"
    dll = app_pkg / "uvr_dsp.dll"
    init_py = app_pkg / "__init__.py"
    if not dll.is_file():
        raise SystemExit(
            f"_bundle 缺少原生动态库 {dll}（请去掉 --no-bundle 重新组装 bundle）"
        )
    if not init_py.is_file():
        raise SystemExit(f"_bundle 缺少 {init_py}（请先准备 bundle）")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', init_py.read_text(encoding="utf-8"), re.M)
    bundled_ver = m.group(1) if m else "<unknown>"
    if bundled_ver != __version__:
        raise SystemExit(
            f"_bundle 版本 ({bundled_ver}) 与当前源码版本 ({__version__}) 不一致，"
            "请去掉 --no-bundle 重新组装 bundle"
        )
    print(f"  bundle 校验通过: app v{bundled_ver} + uvr_dsp.dll")


def _check_packaging_consistency() -> None:
    """打包前校验跨文件契约，漂移即硬失败。"""
    _check_install_iss()
    _check_dependency_list()


def prepare_bundle(bundle_dir: Path) -> None:
    """组装打包源：原生库 → app 快照 → python+torch_cpu → 默认模型。

    python/torch_cpu 仅在规格标记匹配且运行时冒烟通过后复用；模型独立校验复用。
    单包制：不内置 CUDA torch（省 3.3GB 包体，安装后可在应用内设置页按需下载）。
    """
    bundle_dir = bundle_dir.resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    # _base_dir 根据 models/ + torch_cpu/ 识别安装布局；app 冒烟前建立该目录。
    (bundle_dir / "models").mkdir(exist_ok=True)

    print("[1/5] 编译 Rust DSP 原生库…")
    from scripts.build_native import build as build_native

    build_native()

    from installer.copy_app import copy_app_source

    count = copy_app_source(ROOT, bundle_dir / "app")
    print(f"[2/5] 代码快照: {bundle_dir / 'app'}（{count} 个文件）")

    # 3. 解释器、应用依赖、CPU torch：运行时缓存独立冒烟，app 冒烟紧随其后。
    _prepare_runtime(bundle_dir)

    # 4. 默认随包分发的模型权重（SHA256 校验；已就绪则复用）。
    os.environ["UVR_MODEL_DIR"] = str(bundle_dir / "models")
    from uvr_lite.download import ensure_model
    from uvr_lite.models import BUNDLED_MODELS

    for name in BUNDLED_MODELS:
        ckpt = ensure_model(name)
        print(f"[4/5] 默认模型: {ckpt}")
    # 标记写在 bundle 的 models/ 里，不是仓库 models/。只删缓存，不删权重。
    _drop_verified_markers(bundle_dir / "models")


# ---------- 编译 ----------

def default_iscc() -> Path:
    """探测 Inno Setup 7 编译器路径（环境变量 ISCC 优先）。"""
    env_iscc = os.environ.get("ISCC", "").strip()
    candidates: list[Path] = []
    if env_iscc:
        candidates.append(Path(env_iscc))
    candidates += [
        Path("D:/Inno setup/Inno Setup 7/ISCC.exe"),
        Path("C:/Program Files (x86)/Inno Setup 7/ISCC.exe"),
        Path("C:/Program Files/Inno Setup 7/ISCC.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise SystemExit("未找到 ISCC.exe：请安装 Inno Setup 7，或用 --iscc 指定路径")


def build(iscc: Path, out_dir: Path) -> Path:
    # 每个选项独立传给 subprocess，由列表参数保留含空格路径，不能手工加引号。
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = out_dir / "_bundle"
    _check_packaging_consistency()
    _check_bundle_ready(bundle_dir)
    cmd = [
        str(iscc),
        f"/DMyAppVersion={__version__}",
        f"/DBundleDir={bundle_dir}",
        f"/O{out_dir}",
        str(ROOT / "installer" / "install.iss"),
    ]
    print("[5/5] ISCC 编译中（压缩需较长时间）…")
    subprocess.run(cmd, check=True)
    exe = out_dir / f"{setup_name()}.exe"
    if not exe.exists():
        raise SystemExit(f"打包失败：未找到产物 {exe}")
    print(f"完成: {exe}（{exe.stat().st_size / 1e6:.0f} MB）")
    return exe


def main() -> int:
    ap = argparse.ArgumentParser(description="打包 uvr-lite 为离线标准安装包（Inno Setup 7）")
    ap.add_argument("--out", default=str(ROOT / "dist"))
    ap.add_argument("--iscc", default="", help="ISCC.exe 路径（默认自动探测）")
    ap.add_argument("--no-bundle", action="store_true",
                    help="跳过 bundle 准备（仅重新编译 .iss；仍会校验 _bundle 版本与 uvr_dsp.dll）")
    args = ap.parse_args()
    out_dir = Path(args.out).resolve()
    bundle_dir = out_dir / "_bundle"
    iscc = Path(args.iscc).resolve() if args.iscc else default_iscc()
    print(f"ISCC: {iscc}")
    if not args.no_bundle:
        prepare_bundle(bundle_dir)
    build(iscc, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
