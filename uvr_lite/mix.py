"""合成引擎：把分离开的人声与伴奏重新合成为整曲（separate 的逆运算）。

不走模型、不 import torch：解码 → （按需重采样 / 补声道 / 补长度）→ 增益
求和 → 写出。同源分离结果默认精确求和（instrumental = mix − vocals），
不归一化即可近似无损还原原曲。

progress_callback(phase, done, total) -> bool 与分离引擎同契约：
phase 为 "decode" / "mix" / "write"；返回 False 时抛 CancelledError，并删掉
本次已替换成功的成品。半成品只写在 `{最终名}.part`，异常时删掉，不占用成品名。
"""

import os
from collections.abc import Callable
from contextlib import ExitStack, suppress
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from .audio_io import _audioread_or_explain
from .errors import CancelledError
from .native import directory_names, mix_block, normalization
from .output_policy import resolve_output
from .stems import split_stem

BLOCK = 65536


def _open(stack, path):
    try:
        f = stack.enter_context(sf.SoundFile(path))
    except sf.LibsndfileError as sf_err:
        # Preserve audioread support for codecs outside libsndfile (e.g. M4A).
        data, rate = _audioread_or_explain(path, sf_err)
        return data, rate
    return f, f.samplerate


def _blocks(src, rate, target):
    if isinstance(src, np.ndarray):
        channels = src.shape[1]
        chunks = (src[i:i + BLOCK] for i in range(0, len(src), BLOCK))
    else:
        src.seek(0)
        channels = src.channels
        chunks = src.blocks(blocksize=BLOCK, dtype="float32", always_2d=True)
    if rate == target:
        yield from chunks
        return
    stream = soxr.ResampleStream(rate, target, channels, quality="HQ")
    empty = np.empty((0, channels), np.float32)
    pending = empty
    for chunk in chunks:
        data = np.concatenate((pending, stream.resample_chunk(chunk)))
        stop = len(data) // BLOCK * BLOCK
        for i in range(0, stop, BLOCK):
            yield data[i:i + BLOCK]
        pending = data[stop:]
    tail = np.concatenate((pending, stream.resample_chunk(empty, last=True)))
    for i in range(0, len(tail), BLOCK):
        yield tail[i:i + BLOCK]


def _output_stem(vocals: Path, out_name: str | None) -> str:
    """输出主名：优先 out_name，否则从 {stem}-vocals 反推 stem。"""
    if out_name:
        return out_name
    split = split_stem(vocals)
    if split is not None and split[1] == "vocals":
        return split[0]
    return vocals.stem


def _mix_output_path(out_dir: Path, stem: str, codec: str) -> Path:
    """空闲时 `{stem}-mix.{codec}`；已占用则 `{stem}-mix-2`、`-3`……直到空位。

    用 Path.exists()：Windows 上 Song-mix 与 song-mix 是同一个文件，也会让开。
    """
    name, = directory_names(out_dir, stem, codec)
    return out_dir / name


def _unlink_quiet(path: Path) -> None:
    with suppress(OSError):
        path.unlink(missing_ok=True)


def combine(
    vocals: str | Path,
    instrumental: str | Path,
    out_dir: str | Path,
    vocal_gain: float = 1.0,
    inst_gain: float = 1.0,
    pcm: str = "PCM_24",
    fmt: str = "auto",  # auto | flac | wav
    normalize: bool = False,
    out_name: str | None = None,
    verbose: bool = True,
    progress_callback: Callable[[str, int, int], bool] | None = None,
) -> Path:
    """把人声与伴奏合成为一个文件，返回写出路径。

    采样率取两者较高值；声道数取较大者（单声道自动复制）；两侧都不是
    单声道且声道数不同时抛出 ValueError。长度按最长补零/截断（同源分离
    结果天然等长）。normalize=False 时保持精确求和。文件名默认
    `{stem}-mix.{ext}`；该路径已存在时从 `{stem}-mix-2.{ext}` 起递增，
    避免截断已有文件。写出先落 `{最终名}.part`，成功后再替换。
    """
    vocals = Path(vocals)
    instrumental = Path(instrumental)
    if not vocals.exists():
        raise FileNotFoundError(f"人声轨不存在: {vocals}")
    if not instrumental.exists():
        raise FileNotFoundError(f"伴奏轨不存在: {instrumental}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _cb(phase: str, done: int, total: int) -> None:
        if progress_callback is not None and not progress_callback(phase, done, total):
            raise CancelledError(f"用户在 {phase} 阶段取消了任务")

    if verbose:
        print(f"合成: {vocals.name} + {instrumental.name} | 增益: "
              f"人声 {vocal_gain:g} / 伴奏 {inst_gain:g}")

    _cb("decode", 0, 2)
    with ExitStack() as stack:
        voc, sr_v = _open(stack, vocals)
        _cb("decode", 1, 2)
        inst, sr_i = _open(stack, instrumental)
        _cb("decode", 2, 2)
        target_sr = max(sr_v, sr_i)
        ca = voc.shape[1] if isinstance(voc, np.ndarray) else voc.channels
        cb = inst.shape[1] if isinstance(inst, np.ndarray) else inst.channels

        def blocks(gain, out_sr: int = target_sr):
            left = _blocks(voc, sr_v, out_sr)
            right = _blocks(inst, sr_i, out_sr)
            blank_a = np.empty((0, ca), np.float32)
            blank_b = np.empty((0, cb), np.float32)
            while True:
                a, b = next(left, blank_a), next(right, blank_b)
                if not len(a) and not len(b):
                    return
                yield mix_block(a, b, vocal_gain, inst_gain, gain)

        # The global peak chooses the codec before writing. Re-read in bounded
        # blocks to avoid retaining an entire uncompressed track in memory.
        n_voc = round((len(voc) if isinstance(voc, np.ndarray) else voc.frames) * target_sr / sr_v)
        n_inst = round(
            (len(inst) if isinstance(inst, np.ndarray) else inst.frames) * target_sr / sr_i
        )
        est_blocks = max(1, (max(n_voc, n_inst) + BLOCK - 1) // BLOCK)
        peak = 0.0
        count = 0
        _cb("mix", 0, est_blocks)
        for _, local in blocks(None):
            count += 1
            peak = max(peak, local)
            _cb("mix", min(count, est_blocks), est_blocks)
        gain = normalization(peak) if normalize else 1.0
        peak *= gain
        _cb("mix", est_blocks, est_blocks)
        spec = resolve_output(fmt, pcm, peak, target_sr, channels=max(ca, cb))
        if spec.warning and verbose:
            print(f"  警告: {spec.warning}")
        out_path = _mix_output_path(out_dir, _output_stem(vocals, out_name), spec.ext)
        part = out_path.with_name(out_path.name + ".part")
        written = False
        try:
            _cb("write", 0, 1)
            write_total = max(
                1,
                round(count * spec.sample_rate / target_sr) if spec.sample_rate != target_sr
                else count,
            )
            with sf.SoundFile(
                part, "w", spec.sample_rate, max(ca, cb),
                subtype=spec.subtype, format=spec.sf_format, **spec.sf_kwargs,
            ) as dest:
                for i, (data, _) in enumerate(blocks(gain, spec.sample_rate), start=1):
                    dest.write(data)
                    _cb("write", min(i, write_total), write_total)
            os.replace(part, out_path)
            written = True
            _cb("write", 1, 1)
        except BaseException:
            _unlink_quiet(out_path if written else part)
            raise
        return out_path
