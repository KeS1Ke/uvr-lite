"""推理接线的纯逻辑（无 Qt 依赖，可单测）。

- VALID_PHASES: 状态栏与 ProgressTracker 共用的合法阶段名集合
- ProgressTracker: 阶段回调 → 文件内进度 0..1
- SpeedTracker / format_speed: 滑动窗口下载速度估算与格式化
- estimate_eta: 单文件实时速率 + 历史平均耗时融合估算剩余时间
- format_duration: 秒数格式化（中/英）
- summary_text: 队列结束汇总文案
"""

import time
from collections import deque

from .i18n import LANG_ZH, tr

# 合法阶段名集合：与 ProgressTracker.on_progress 识别的阶段及 i18n progress.phase.* 保持一致。
VALID_PHASES: frozenset[str] = frozenset({
    "load", "decode", "infer", "chunk", "tta", "tta_chunk", "mix", "write",
})


def phase_label(phase: str, lang: str = LANG_ZH) -> str:
    """Return localized phase name for status bar display."""
    if phase in VALID_PHASES:
        return tr(f"progress.phase.{phase}", lang)
    return phase


class ProgressTracker:
    """把引擎的阶段回调映射为文件内进度。

    分离权重按是否开启 TTA 线性分配（消除未开 TTA 时 50%→90% 跳变）：
    - tta=False：decode 0–5% → chunk/infer 5–90% → write 90–100%。
    - tta=True：decode 0–5% → chunk/infer 5–33%（1 份）→ tta 33–90%（2 份）→ write 90–100%。
    合成权重：decode 0–5% → mix 5–90% → write 90–100%。
    """

    def __init__(self, bigshifts: int = 1, tta: bool = False):
        self.bigshifts = max(1, bigshifts)
        self.tta = bool(tta)
        self._pass_done = 0
        self._tta_pass_done = 0

    def on_progress(self, phase: str, done: int, total: int) -> float:
        # 分支里的阶段名与 VALID_PHASES 保持一致
        infer_span = 0.28 if self.tta else 0.85
        tta_start = 0.05 + infer_span
        tta_span = 0.90 - tta_start

        if phase == "load":
            return 0.0
        if phase == "decode":
            return 0.05 * (done / total if total else 0)
        if phase == "chunk":
            frac = done / total if total else 0
            return 0.05 + (self._pass_done + frac) / self.bigshifts * infer_span
        if phase == "infer":
            self._pass_done = done
            return 0.05 + (done / self.bigshifts) * infer_span
        if phase == "tta_chunk":
            # 两次增强各做 bigshifts 个 pass；每个 pass 的最后一条 chunk 为 done==total。
            # 普通 chunk 与增强 chunk 分开，增强期间不再回到初始推理区间。
            frac = done / total if total else 0
            pct = tta_start + tta_span * (self._tta_pass_done + frac) / (2 * self.bigshifts)
            if total and done >= total:
                self._tta_pass_done += 1
            return pct
        if phase == "tta":
            if total:
                self._tta_pass_done = round(done / total * 2 * self.bigshifts)
            return tta_start + tta_span * (done / total if total else 0)
        if phase == "mix":
            return 0.05 + 0.85 * (done / total if total else 0)
        if phase == "write":
            return 0.90 + 0.10 * (done / total if total else 0)
        return 0.0


def estimate_eta(
    file_seconds: list[float],
    done: int,
    total: int,
    file_pct: float,
    file_elapsed: float | None = None,
) -> float | None:
    """估算队列剩余秒数：融合当前文件实测进度速率与历史已完成文件均值。

    - 即使在首个/单个文件处理期间（file_seconds 为空），只要进入推理阶段
      （file_pct >= 0.06 且 file_elapsed >= 1.0s）即可给出实时预计剩余时间；
    - 多文件队列中，当前文件剩余按进度平滑融合实测值与历史均值，后续未开始
      文件按历史均值（或当前估算时长）外推。
    """
    pct = max(0.0, min(float(file_pct), 1.0))
    remaining_files = max(0, total - done - 1)
    avg = sum(file_seconds) / len(file_seconds) if file_seconds else None

    live_total: float | None = None
    if file_elapsed is not None and file_elapsed >= 1.0 and pct >= 0.06:
        live_total = float(file_elapsed) / pct

    if avg is None and live_total is None:
        return None

    if live_total is not None and avg is not None:
        # 当前文件进度越高，越信任本文件实测总时长；初期平缓过渡防抖动
        w = min(1.0, (pct - 0.06) / 0.34)
        cur_total = w * live_total + (1.0 - w) * avg
        cur_rem = max(0.0, cur_total * (1.0 - pct))
        return cur_rem + avg * remaining_files

    if live_total is not None:
        cur_rem = max(0.0, live_total * (1.0 - pct))
        return cur_rem + live_total * remaining_files

    assert avg is not None
    return avg * (remaining_files + (1.0 - pct))


def format_duration(seconds: float, lang: str = LANG_ZH) -> str:
    """把秒数格式化为可读时长（支持小时/分钟/秒）。"""
    secs = max(0, round(seconds))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return tr("progress.eta_hour_min", lang, h=h, m=m)
    if m:
        return tr("progress.eta_min_sec", lang, m=m, s=s)
    return tr("progress.eta_sec", lang, s=s)


def summary_text(ok: int, failed: list[str], lang: str = LANG_ZH) -> str:
    """队列结束汇总文案：全成功或 成功 N/失败 M + 失败清单。"""
    if not failed:
        return tr("summary.all_ok", lang, ok=ok)
    names = "\n".join(f"  · {n}" for n in failed)
    return tr("summary.partial", lang, ok=ok, failed=len(failed), names=names)


class SpeedTracker:
    """Sliding-window transfer speed estimator (bytes/sec).

    Uses incremental byte deltas inside a recent time window so resumed downloads
    (whose first callback already starts at an existing byte offset) never report
    a bogus initial spike.
    """

    def __init__(self, window_sec: float = 2.5, min_span: float = 0.25):
        self.window_sec = window_sec
        self.min_span = min_span
        self._samples: deque[tuple[float, int]] = deque()
        self._last_speed: float | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._last_speed = None

    def update(self, done: int, now: float | None = None) -> float | None:
        t = time.monotonic() if now is None else float(now)
        done = int(done)
        if self._samples:
            prev_t, prev_done = self._samples[-1]
            # Reset on rollback (retry) or long pause (e.g. SHA256 verify between download/extract).
            if done < prev_done or (t - prev_t) > self.window_sec * 1.5:
                self._samples.clear()
                self._last_speed = None
        self._samples.append((t, done))
        cutoff = t - self.window_sec
        while len(self._samples) > 2 and self._samples[1][0] <= cutoff:
            self._samples.popleft()
        if len(self._samples) < 2:
            return self._last_speed
        oldest_t, oldest_done = self._samples[0]
        dt = t - oldest_t
        if dt < self.min_span:
            return self._last_speed
        delta = done - oldest_done
        if delta < 0:
            return self._last_speed
        self._last_speed = delta / dt
        return self._last_speed


def format_speed(bps: float | None) -> str:
    """Format bytes/sec into a compact human-readable speed string."""
    if bps is None or bps < 0:
        return ""
    if bps >= 1_000_000:
        return f"{bps / 1_000_000:.1f} MB/s"
    if bps >= 1_000:
        return f"{bps / 1_000:.0f} KB/s"
    return f"{bps:.0f} B/s"
