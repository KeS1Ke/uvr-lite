"""Synchronous ABI for the Rust DSP library. Torch is imported only for separation."""
import ctypes as ct
import sys
from pathlib import Path

import numpy as np

_size = ct.c_size_t
_float = ct.c_float
_ptr = ct.POINTER(_float)
_predict = ct.CFUNCTYPE(ct.c_int, _ptr, *([_size] * 5))
_suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
_lib = ct.CDLL(str(Path(__file__).with_name("uvr_dsp" + _suffix)))
_lib.separate_v2.argtypes = [_ptr, _ptr, *([_size] * 7), ct.c_bool, _predict]
_lib.separate_v2.restype = ct.c_int
_lib.mix_block.argtypes = [_ptr, _size, _size, _float] * 2 + [_ptr, _float, ct.c_bool]
_lib.residual.argtypes = [_ptr, _ptr, _size, _ptr]
_lib.residual.restype = None
_lib.mix_block.restype = _float
_lib.normalization.argtypes = [_float]
_lib.normalization.restype = _float
normalization = _lib.normalization


def mix_block(a, b, ga, gb, gain):
    a, b = (np.ascontiguousarray(x, dtype=np.float32) for x in (a, b))
    na, ca = a.shape
    nb, cb = b.shape
    if min(ca, cb) < 1 or (ca != cb and min(ca, cb) != 1):
        raise ValueError(f"声道数对不上，无法合成：人声 {ca} 声道，伴奏 {cb} 声道")
    out = np.empty((max(na, nb), max(ca, cb)), np.float32)
    peak = _lib.mix_block(a.ctypes.data_as(_ptr), na, ca, ga,
                          b.ctypes.data_as(_ptr), nb, cb, gb, out.ctypes.data_as(_ptr),
                          1.0 if gain is None else gain, gain is None)
    return out, peak


def residual(audio, voice):
    backing = np.array(audio.T, dtype=np.float32, order="C", copy=True)
    if backing.shape[1] == 1:
        backing = backing.repeat(2, axis=1)
    if voice.shape != backing.shape or voice.dtype != np.float32 or not voice.flags.c_contiguous:
        raise ValueError("音轨缓冲区格式不一致")
    peaks = (_float * 2)()
    _lib.residual(backing.ctypes.data_as(_ptr), voice.ctypes.data_as(_ptr), voice.size, peaks)
    return backing, peaks[0], peaks[1]


def vocals(audio, model, config, device, shifts, tta, progress):
    import torch

    source = np.ascontiguousarray(audio.T, dtype=np.float32)
    frames, channels = source.shape
    out = np.zeros((frames, 2), dtype=np.float32)
    inf = config.inference
    chunk = getattr(inf, "chunk_size", config.audio.chunk_size)
    hop = (
        getattr(config.model, "stft_hop_length", None)
        or getattr(config.model, "hop_size", None)
        or config.audio.hop_length
    )
    batch = inf.batch_size
    if not 1 <= batch <= 64 or not 1 <= shifts <= 8:
        raise ValueError("batch_size 应为 1–64，bigshifts 应为 1–8")
    stems = (
        getattr(config.model, "sources", None)
        or getattr(config.training, "instruments", None)
        or ()
    )
    vocal_idx = next((i for i, s in enumerate(stems) if str(s).lower() == "vocals"), 0)
    norm_mean = norm_std = None
    if getattr(inf, "normalize", False) and frames > 0:
        mono = source.mean(axis=1)
        mean, std = float(mono.mean()), float(mono.std())
        if std > 1e-8:
            source = np.ascontiguousarray((source - mean) / std, dtype=np.float32)
            norm_mean, norm_std = mean, std
    error = None

    @_predict
    def forward(ptr, count, variant, shift, done, total):
        nonlocal error
        try:
            buf = np.ctypeslib.as_array(ptr, shape=(count, 2, chunk))
            tensor = torch.from_numpy(buf)
            prediction = model(tensor.to(device))
            if prediction.ndim == 4 and prediction.shape[1] > 1:
                prediction = prediction[:, vocal_idx]
            prediction = prediction.reshape_as(tensor)
            tensor.copy_(prediction)
            progress("tta_chunk" if variant else "chunk", done, total)
            if done == total:
                if not variant:
                    progress("infer", shift + 1, shifts)
                elif shift + 1 == shifts:
                    progress("tta", variant, 2)
            return 0
        except BaseException as exc:
            # Exceptions must never cross a C callback boundary.
            error = exc
            return 1

    amp = device.startswith("cuda") and getattr(config.training, "use_amp", True)
    with torch.inference_mode(), torch.autocast("cuda", enabled=amp):
        rc = _lib.separate_v2(
            source.ctypes.data_as(_ptr), out.ctypes.data_as(_ptr),
            frames, channels, chunk, inf.num_overlap, hop, batch, shifts, tta, forward,
        )
    if error is not None:
        raise error
    if rc == -2:
        raise FloatingPointError("模型输出包含非有限采样")
    if rc:
        raise ValueError("分离需要非空单声道或双声道音频和有效的重叠参数")
    if norm_std is not None:
        out = out * norm_std + norm_mean
    return out


_emit = ct.CFUNCTYPE(None, ct.c_void_p, _size)
_pair = ct.CFUNCTYPE(None, _size, _size)
_job = ct.CFUNCTYPE(ct.c_int, _size)
_lib.directory_names.argtypes = [ct.c_char_p] * 3 + [_emit]
_lib.split_name.argtypes = [ct.c_char_p, _emit]
_lib.pair_names.argtypes = [ct.POINTER(ct.c_char_p), _size, _pair]
_lib.pair_names.restype = None
_lib.run_batch.argtypes = [_size, _job, ct.POINTER(_size)]
_lib.run_batch.restype = None


def directory_names(folder, stem="", codec=""):
    names = []
    error = None

    @_emit
    def callback(ptr, n):
        nonlocal error
        if error is not None:
            return
        try:
            names.append(ct.string_at(ptr, n).decode())
        except BaseException as exc:
            error = exc

    rc = _lib.directory_names(str(folder).encode(), stem.encode(), codec.encode(), callback)
    if error is not None:
        raise error
    if rc:
        raise OSError(names[-1])
    return names


def split_name(stem):
    base = []
    error = None

    @_emit
    def callback(ptr, n):
        nonlocal error
        if error is not None:
            return
        try:
            base.append(ct.string_at(ptr, n).decode())
        except BaseException as exc:
            error = exc

    kind = _lib.split_name(stem.encode(), callback)
    if error is not None:
        raise error
    return None if kind < 0 else (base[0], ("vocals", "instrumental")[kind])


def pair_indices(paths):
    names = [s.encode() for p in paths for s in (str(p.resolve().parent), p.stem)]
    pairs = []
    error = None

    @_pair
    def callback(a, b):
        nonlocal error
        if error is not None:
            return
        try:
            pairs.append((a, b))
        except BaseException as exc:
            error = exc

    _lib.pair_names((ct.c_char_p * len(names))(*names), len(paths), callback)
    if error is not None:
        raise error
    return pairs


def run_batch(total, process):
    error = None

    @_job
    def job(i):
        nonlocal error
        try:
            return process(i)
        except BaseException as exc:
            error = exc
            return 2

    counts = (_size * 2)()
    _lib.run_batch(total, job, counts)
    if error is not None:
        raise error
    return tuple(counts)
