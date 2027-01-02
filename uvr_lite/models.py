"""Five vocal-separation presets ordered from fastest CPU tier to flagship quality."""

from .custom_models import get_custom_model, is_custom_model

MODEL_ORDER: tuple[str, ...] = (
    "scnet_cpu",
    "mel_kim",
    "bs_revive2",
    "bs_resurrection",
    "mel_becruily_deux",
)

DEFAULT_MODEL = "scnet_cpu"
BUNDLED_MODELS: tuple[str, ...] = ("scnet_cpu", "bs_revive2")

_LEGACY_ALIASES: dict[str, str] = {
    "mel_preview": "scnet_cpu",
    "bs_roformer_ep317": "bs_revive2",
    "mel_bleedless": "bs_revive2",
    "mel_beta5e": "mel_becruily_deux",
}

MODELS: dict[str, dict] = {
    "scnet_cpu": {
        "model_type": "scnet",
        "config": "scnet_cpu.yaml",
        "checkpoint": "scnet_checkpoint_musdb18.ckpt",
        "url": (
            "https://github.com/ZFTurbo/Music-Source-Separation-Training/"
            "releases/download/v.1.0.6/scnet_checkpoint_musdb18.ckpt"
        ),
        "sha256": "1bc0d1abb20bfdf966dcd07637bafd03e4bc13653d09ef18bc9b3e342eafe2aa",
        "size_mb": 42,
        "tier": 1,
        "vram_min_gb": 0,
        "cpu_viable": True,
        "bundled": True,
        "sdr_label": "10.25 dB",
        "retired": ("model_vocals_mel_band_roformer_sdr_8.42.ckpt",),
        "description": "SCNet Base (CPU-friendly 4-stem vocal separation)",
    },
    "mel_kim": {
        "model_type": "mel_band_roformer",
        "config": "mel_kim.yaml",
        "checkpoint": "vocals_mel_band_roformer.ckpt",
        "url": (
            "https://github.com/nomadkaraoke/python-audio-separator/"
            "releases/download/model-configs/vocals_mel_band_roformer.ckpt"
        ),
        "sha256": "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e",
        "size_mb": 913,
        "tier": 2,
        "vram_min_gb": 4,
        "cpu_viable": False,
        "bundled": False,
        "sdr_label": "11.01 dB",
        "retired": (),
        "description": "Mel-Band RoFormer Kim Vocals",
    },
    "bs_revive2": {
        "model_type": "bs_roformer",
        "config": "bs_revive2.yaml",
        "checkpoint": "bs_roformer_revive2.ckpt",
        "url": "https://huggingface.co/pcunwa/BS-Roformer-Revive/resolve/main/bs_roformer_revive2.ckpt",
        "sha256": "58098850c882a7472dad39f99fb8040ce6eaafe671cfe9881d89aea276bbb5f5",
        "size_mb": 639,
        "tier": 3,
        "vram_min_gb": 6,
        "cpu_viable": False,
        "bundled": True,
        "sdr_label": "11.03 dB",
        "retired": (
            "bs_roformer_ep317.lite.safetensors",
            "bs_roformer_ep317.ckpt",
            "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
        ),
        "description": "BS-RoFormer Revive 2 (ultra-clean low-bleed vocals)",
    },
    "bs_resurrection": {
        "model_type": "bs_roformer",
        "config": "bs_resurrection.yaml",
        "checkpoint": "BS-Roformer-Resurrection.ckpt",
        "url": "https://huggingface.co/pcunwa/BS-Roformer-Resurrection/resolve/main/BS-Roformer-Resurrection.ckpt",
        "sha256": "9dbfe5cb572e4ed32a15ec727d7bd06c8d7aba97509e6fda5bc008bb1e0b2dd5",
        "size_mb": 205,
        "tier": 4,
        "vram_min_gb": 8,
        "cpu_viable": False,
        "bundled": False,
        "sdr_label": "11.34 dB",
        "retired": (),
        "description": "BS-RoFormer Resurrection (flagship precision vocals)",
    },
    "mel_becruily_deux": {
        "model_type": "mel_band_roformer",
        "config": "mel_becruily_deux.yaml",
        "checkpoint": "becruily_deux.ckpt",
        "url": "https://huggingface.co/becruily/mel-band-roformer-deux/resolve/main/becruily_deux.ckpt",
        "sha256": "10255c02295bf3e3865d4ee50ff752d7b19b124ed5fd93b147babc4333eda3aa",
        "size_mb": 435,
        "tier": 5,
        "vram_min_gb": 8,
        "cpu_viable": False,
        "bundled": False,
        "sdr_label": "11.35 dB",
        "retired": ("melband_roformer_big_beta5e.ckpt",),
        "description": "Mel-Band RoFormer Becruily Deux (flagship full-bodied vocals)",
    },
}

def resolve_model_name(name: str | None) -> str:
    """Resolve current, custom, or legacy model key to a valid registry key."""
    if not name:
        return DEFAULT_MODEL
    if is_custom_model(name):
        return name if get_custom_model(name) is not None else DEFAULT_MODEL
    key = _LEGACY_ALIASES.get(name, name)
    return key if key in MODELS else DEFAULT_MODEL


def get_model_info(name: str) -> dict:
    if is_custom_model(name):
        info = get_custom_model(name)
        if info is None:
            raise KeyError(f"未知自定义模型: {name}")
        return info
    if name not in MODELS:
        known = ", ".join(MODELS)
        raise KeyError(f"未知模型: {name}（可用: {known}）")
    return MODELS[name]
