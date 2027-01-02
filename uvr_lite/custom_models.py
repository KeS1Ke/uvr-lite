"""用户自定义分离模型管理：校验、拷贝、注册与卸载。

所有导入的模型拷贝至 `{models_dir}/custom/<slug>/`，注册表持久化在
`{models_dir}/custom_models.json`，覆盖更新安装包时随 `models/` 完整保留；
卸载仅删除拷贝目录，不触碰用户原始文件。

本模块顶层不导入 torch（validate_custom_model 按需惰性导入），
保证界面启动零推理引擎开销。
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

from . import _base_dir

CUSTOM_PREFIX = "custom:"
SUPPORTED_CUSTOM_ARCHS: tuple[str, ...] = (
    "bs_roformer",
    "mel_band_roformer",
    "bs_conformer",
    "mel_band_conformer",
    "scnet",
)
WEIGHT_EXTS: frozenset[str] = frozenset({".ckpt", ".safetensors", ".pth", ".pt"})
CONFIG_EXTS: frozenset[str] = frozenset({".yaml", ".yml"})

_CONFORMER_KEYS = frozenset({
    "time_conformer_depth",
    "freq_conformer_depth",
    "linear_conformer_depth",
    "conv_kernel_size",
    "conv_expansion_factor",
})
_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class _SafeTupleLoader(yaml.SafeLoader):
    """SafeLoader 扩展：仅额外放行上游 MSST 配置常见的 `!!python/tuple` 标签。"""


def _construct_python_tuple(loader: yaml.Loader, node: yaml.SequenceNode) -> tuple[Any, ...]:
    return tuple(loader.construct_sequence(node))


_SafeTupleLoader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_python_tuple)


def _log():
    from .log import get_logger

    return get_logger("uvr_lite.custom_models")


def _resolve_models_dir(models_dir: Path | None = None) -> Path:
    if models_dir is not None:
        return Path(models_dir)
    override = os.environ.get("UVR_MODEL_DIR")
    return Path(override) if override else _base_dir() / "models"


def is_custom_model(key: str) -> bool:
    return isinstance(key, str) and key.startswith(CUSTOM_PREFIX)


def custom_root(models_dir: Path | None = None) -> Path:
    return _resolve_models_dir(models_dir) / "custom"


def registry_path(models_dir: Path | None = None) -> Path:
    return _resolve_models_dir(models_dir) / "custom_models.json"


def _load_yaml_safe(yaml_path: Path) -> dict[str, Any]:
    try:
        raw = yaml_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"无法读取配置文件: {yaml_path} ({exc})") from exc
    try:
        data = yaml.load(raw, Loader=_SafeTupleLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"配置文件 YAML 解析失败或包含不安全标签: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("配置文件根节点必须是 YAML 映射（dict）")
    return data


def infer_model_type(yaml_path: Path) -> str | None:
    """从配置 YAML 安全推断模型架构；无法确定时返回 None。"""
    path = Path(yaml_path)
    if not path.is_file():
        return None
    try:
        data = _load_yaml_safe(path)
    except ValueError:
        return None

    training = data.get("training")
    if isinstance(training, dict):
        explicit = training.get("model_type")
        if isinstance(explicit, str) and explicit in SUPPORTED_CUSTOM_ARCHS:
            return explicit

    model = data.get("model")
    if not isinstance(model, dict):
        return None

    is_conformer = any(k in model for k in _CONFORMER_KEYS)
    if "freqs_per_bands" in model:
        return "bs_conformer" if is_conformer else "bs_roformer"
    if "num_bands" in model:
        return "mel_band_conformer" if is_conformer else "mel_band_roformer"
    if "dims" in model and any(k in model for k in ("band_SR", "bandsplit_ratios", "sources")):
        return "scnet"
    return None


def _ensure_msst_on_path() -> None:
    msst_dir = str(Path(__file__).resolve().parent.parent / "msst")
    if msst_dir not in sys.path:
        sys.path.insert(0, msst_dir)


def _check_safetensors_header(weight_path: Path) -> None:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ValueError("当前环境缺少 safetensors 依赖，无法校验 .safetensors 权重") from exc
    try:
        with safe_open(str(weight_path), framework="pt", device="cpu") as handle:
            if not handle.keys():
                raise ValueError("权重文件不含任何张量")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"safetensors 权重文件头校验失败（文件可能已损坏）: {exc}") from exc


def validate_custom_model(
    model_type: str,
    yaml_path: Path,
    weight_path: Path,
) -> dict[str, Any]:
    """校验自定义模型的架构、配置与权重文件，返回摘要信息。

    先用 `_SafeTupleLoader` 安全解析并校验必填结构，再通过 vendored
    `msst/utils/settings.py:get_model_from_config` 实例化校验架构兼容性。
    校验失败抛出包含可行动信息的 `ValueError`。
    """
    if model_type not in SUPPORTED_CUSTOM_ARCHS:
        supported = ", ".join(SUPPORTED_CUSTOM_ARCHS)
        raise ValueError(f"不支持的模型架构: {model_type!r}（仅支持: {supported}）")

    cfg_path = Path(yaml_path)
    wt_path = Path(weight_path)

    if not cfg_path.is_file():
        raise ValueError(f"配置文件不存在: {cfg_path}")
    if cfg_path.suffix.lower() not in CONFIG_EXTS:
        raise ValueError(f"配置文件扩展名不受支持: {cfg_path.suffix or '(无)'}（需 .yaml / .yml）")
    if cfg_path.stat().st_size == 0:
        raise ValueError(f"配置文件为空: {cfg_path}")

    if not wt_path.is_file():
        raise ValueError(f"权重文件不存在: {wt_path}")
    if wt_path.suffix.lower() not in WEIGHT_EXTS:
        exts = " / ".join(sorted(WEIGHT_EXTS))
        raise ValueError(f"权重文件扩展名不受支持: {wt_path.suffix or '(无)'}（需 {exts}）")
    wt_size = wt_path.stat().st_size
    if wt_size == 0:
        raise ValueError(f"权重文件为空: {wt_path}")

    if cfg_path.resolve() == wt_path.resolve():
        raise ValueError("配置文件与权重文件不能是同一个文件")

    data = _load_yaml_safe(cfg_path)
    audio = data.get("audio")
    model_cfg = data.get("model")
    training = data.get("training")
    inference = data.get("inference")

    if not isinstance(audio, dict):
        raise ValueError("配置文件缺少 `audio` 字段")
    if not isinstance(model_cfg, dict) or not model_cfg:
        raise ValueError("配置文件缺少有效的 `model` 字段")
    if not isinstance(training, dict):
        raise ValueError("配置文件缺少 `training` 字段（MSST 引擎推理需要该段）")
    if not isinstance(inference, dict):
        raise ValueError("配置文件缺少 `inference` 字段（MSST 引擎推理需要该段）")

    sample_rate = audio.get("sample_rate")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("配置文件 `audio.sample_rate` 必须为正整数")

    chunk_size = audio.get("chunk_size")
    if chunk_size is None and isinstance(inference, dict):
        chunk_size = inference.get("chunk_size")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("配置文件 `audio.chunk_size` 必须为正整数")

    if wt_path.suffix.lower() == ".safetensors":
        _check_safetensors_header(wt_path)

    # 通过 vendored msst 实例化模型以核验参数签名与结构兼容性（惰性导入 torch）
    _ensure_msst_on_path()
    try:
        from utils.settings import get_model_from_config

        model, _ = get_model_from_config(model_type, str(cfg_path))
        del model
    except Exception as exc:
        raise ValueError(
            f"配置与所选架构 `{model_type}` 不兼容（实例化失败）: {exc}"
        ) from exc

    return {
        "sample_rate": sample_rate,
        "chunk_size": chunk_size,
        "size_mb": max(1, round(wt_size / 1_000_000)),
        "size_bytes": wt_size,
    }


def _hw_profile(model_type: str, size_mb: int) -> tuple[bool, int]:
    """根据架构与体积推导硬件推荐元数据 (cpu_viable, vram_min_gb)。"""
    cpu_viable = model_type == "scnet" and size_mb <= 80
    if cpu_viable:
        return True, 0
    if size_mb <= 250 and model_type != "bs_roformer":
        return False, 4
    if size_mb <= 500:
        return False, 6
    return False, 8


def _read_registry(models_dir: Path | None = None) -> list[dict[str, Any]]:
    path = registry_path(models_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _log().warning("读取自定义模型注册表失败（已忽略）: %s: %s", path, exc)
        return []
    entries = raw.get("models") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        _log().warning("自定义模型注册表格式无效（期望列表）: %s", path)
        return []
    return [item for item in entries if isinstance(item, dict) and isinstance(item.get("key"), str)]


def _write_registry(entries: list[dict[str, Any]], models_dir: Path | None = None) -> None:
    path = registry_path(models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = {"version": 1, "models": entries}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _dir_size(folder: Path) -> int:
    total = 0
    if not folder.is_dir():
        return 0
    for item in folder.rglob("*"):
        if item.is_file():
            with contextlib.suppress(OSError):
                total += item.stat().st_size
    return total


def _enrich_entry(raw: dict[str, Any], models_dir: Path | None = None) -> dict[str, Any]:
    root = custom_root(models_dir)
    slug = str(raw.get("slug") or "")
    if not slug and is_custom_model(str(raw.get("key", ""))):
        slug = str(raw["key"])[len(CUSTOM_PREFIX):]
    folder = root / slug
    weight_name = str(raw.get("weight_file") or "")
    config_name = str(raw.get("config_file") or "")
    weight_path = folder / weight_name if weight_name else folder
    config_path = folder / config_name if config_name else folder

    installed = bool(
        weight_name and config_name and weight_path.is_file() and config_path.is_file()
    )
    size_bytes = _dir_size(folder) if folder.is_dir() else 0
    size_mb = int(raw.get("size_mb") or 0)
    if installed:
        with contextlib.suppress(OSError):
            size_mb = max(1, round(weight_path.stat().st_size / 1_000_000))

    model_type = str(raw.get("model_type") or "")
    cpu_viable, vram_min_gb = _hw_profile(model_type, size_mb)
    return {
        "key": str(raw["key"]),
        "slug": slug,
        "display_name": str(raw.get("display_name") or slug),
        "model_type": model_type,
        "config_path": config_path,
        "weight_path": weight_path,
        "size_mb": size_mb,
        "size_bytes": size_bytes,
        "installed": installed,
        "note": str(raw.get("note") or ""),
        "custom": True,
        "cpu_viable": cpu_viable,
        "vram_min_gb": vram_min_gb,
        "sample_rate": int(raw.get("sample_rate") or 44100),
        "chunk_size": int(raw.get("chunk_size") or 0),
    }


def _make_slug(display_name: str, weight_path: Path, existing_slugs: set[str], root: Path) -> str:
    base = ""
    for candidate in (display_name, weight_path.stem):
        cleaned = _SLUG_RE.sub("-", candidate.strip().lower()).strip("-_")[:48].strip("-_")
        if cleaned and _SAFE_SLUG_RE.match(cleaned):
            base = cleaned
            break
    if not base:
        base = "model"

    slug = base
    idx = 2
    while slug in existing_slugs or (root / slug).exists():
        suffix = f"-{idx}"
        slug = f"{base[: 64 - len(suffix)]}{suffix}"
        idx += 1
    return slug


def list_custom_models(models_dir: Path | None = None) -> list[dict[str, Any]]:
    """列出全部已注册的自定义模型（包含实时 `installed` 与 `size_bytes` 状态）。"""
    return [_enrich_entry(item, models_dir) for item in _read_registry(models_dir)]


def get_custom_model(key: str, models_dir: Path | None = None) -> dict[str, Any] | None:
    """按 `custom:<slug>` 键获取 MODELS 兼容的自定义模型条目，不存在返回 None。"""
    if not is_custom_model(key):
        return None
    for item in _read_registry(models_dir):
        if item.get("key") == key:
            return _enrich_entry(item, models_dir)
    return None


def import_custom_model(
    display_name: str,
    model_type: str,
    weight_path: Path,
    yaml_path: Path,
    *,
    note: str = "",
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """校验并导入自定义模型：拷贝权重与 YAML 至 `{models_dir}/custom/<slug>/` 并落盘注册表。"""
    name = display_name.strip()
    if not name:
        raise ValueError("模型显示名称不能为空")

    wt_src = Path(weight_path)
    cfg_src = Path(yaml_path)
    summary = validate_custom_model(model_type, cfg_src, wt_src)

    root = custom_root(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    entries = _read_registry(models_dir)
    existing_slugs = {
        str(e.get("slug") or str(e.get("key", "")).removeprefix(CUSTOM_PREFIX))
        for e in entries
    }
    slug = _make_slug(name, wt_src, existing_slugs, root)
    target_dir = root / slug
    wt_name = wt_src.name
    cfg_name = cfg_src.name

    try:
        target_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(cfg_src, target_dir / cfg_name)
        shutil.copy2(wt_src, target_dir / wt_name)
    except BaseException:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    record: dict[str, Any] = {
        "key": f"{CUSTOM_PREFIX}{slug}",
        "slug": slug,
        "display_name": name,
        "model_type": model_type,
        "weight_file": wt_name,
        "config_file": cfg_name,
        "size_mb": summary["size_mb"],
        "sample_rate": summary["sample_rate"],
        "chunk_size": summary["chunk_size"],
        "note": note.strip(),
    }
    entries.append(record)
    try:
        _write_registry(entries, models_dir)
    except BaseException:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise
    return _enrich_entry(record, models_dir)


def delete_custom_model(key: str, models_dir: Path | None = None) -> int:
    """卸载自定义模型：安全删除其拷贝子目录并更新注册表，返回释放字节数。"""
    if not is_custom_model(key):
        return 0

    entries = _read_registry(models_dir)
    target_entry = next((e for e in entries if e.get("key") == key), None)
    if target_entry is None:
        return 0

    slug = str(target_entry.get("slug") or key[len(CUSTOM_PREFIX):])
    freed = 0
    if _SAFE_SLUG_RE.match(slug):
        root = custom_root(models_dir).resolve()
        folder = (root / slug).resolve()
        if folder.parent == root and folder.is_dir():
            freed = _dir_size(folder)
            shutil.rmtree(folder)

    remaining = [e for e in entries if e.get("key") != key]
    _write_registry(remaining, models_dir)
    return freed
