"""音频解码 / 重采样 / 文件发现：soundfile + soxr（m4a 兜底 audioread）。

从 engine.py 抽出且不 import torch——合成（uvr_lite.mix）与批量扫描
不付 torch 导入成本。
替代 librosa.load，连带省掉 scipy/numba/llvmlite 等约 320MB 依赖。
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from .native import directory_names

# 常见主流音频格式：
# - libsndfile 1.2+ 原生直解：wav/flac/mp3/ogg/opus/aiff/aif/caf/w64/rf64
# - audioread 兜底（需系统 ffmpeg）：m4a/aac/wma/alac/ape/wv/webm/mp4
# 注意：与 native/files.rs 的目录扫描后缀表保持一致。
AUDIO_EXTS = {
    ".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus",
    ".aiff", ".aif", ".aac", ".wma", ".alac", ".ape",
    ".wv", ".caf", ".w64", ".rf64", ".webm", ".mp4",
}


def is_audio(path: Path) -> bool:
    return Path(path).suffix.lower() in AUDIO_EXTS


def scan_audio_files(folder: Path) -> list[Path]:
    """扫描文件夹下直接包含的音频文件（非递归），按名称排序。

    - 只取顶层文件（不进入子目录），行为可预期
    - 返回解析后的绝对路径，供列表去重与配对
    """
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return [Path(name).resolve() for name in directory_names(folder)]


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """解码为 (channels, samples) float32 与原生采样率，恒为 2D。

    主路径 soundfile（flac/wav/ogg/mp3 原生解码，libsndfile）；
    m4a 等 libsndfile 不支持的格式回退 audioread（需系统 ffmpeg）。
    兜底若抛出没有正文的 EOFError / NoBackendError，则带上 soundfile
    原文和「文件不是可解码的音频」；兜底异常已有正文时原样抛出。
    """
    try:
        data, orig_sr = sf.read(str(path), dtype="float32", always_2d=True)
    except RuntimeError as sf_err:
        data, orig_sr = _audioread_or_explain(path, sf_err)
    return data.T, orig_sr  # (frames, channels) -> (channels, frames)


def _audioread_or_explain(path: Path, sf_err: Exception) -> tuple[np.ndarray, int]:
    """audioread 兜底。空消息的 EOF/无后端错误改写成带 soundfile 原文的说明。"""
    from audioread.exceptions import NoBackendError

    try:
        return _read_audioread(path)
    except (EOFError, NoBackendError) as err:
        if str(err).strip():
            raise
        sf_text = str(sf_err).strip() or type(sf_err).__name__
        raise RuntimeError(f"文件不是可解码的音频（{sf_text}）") from err


def _read_audioread(path: Path) -> tuple[np.ndarray, int]:
    """audioread 兜底解码（int16 PCM → float32，与 librosa 的 audioread 路径一致）。"""
    import audioread

    with audioread.audio_open(str(path)) as af:
        orig_sr = af.samplerate
        ch = af.channels
        raw = b"".join(af)
    if ch < 1:
        raise RuntimeError("音频声道数无效")
    frame_bytes = 2 * ch
    usable = len(raw) - (len(raw) % frame_bytes)
    if usable == 0:
        return np.empty((0, ch), dtype=np.float32), orig_sr
    data = np.frombuffer(raw[:usable], dtype=np.int16).reshape(-1, ch).astype(np.float32)
    return data / 32768.0, orig_sr


def resample_audio(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """(channels, samples) 重采样。soxr 的 2D 语义为 (samples, channels)。"""
    return soxr.resample(data.T, orig_sr, target_sr, quality="HQ").T


def load_audio(path: Path, sr: int | None = None) -> tuple[np.ndarray, int]:
    """解码并（可选）重采样到 sr；返回 (data, 实际采样率)。

    data 恒为 2D (channels, samples)。engine 只需要数据，取 [0]。
    """
    data, orig_sr = read_audio(Path(path))
    if sr is not None and sr != orig_sr:
        data = resample_audio(data, orig_sr, sr)
        orig_sr = sr
    return data, orig_sr
