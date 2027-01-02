"""任务 Worker：QThread 中逐文件调用引擎，进度/取消/失败经信号上报。

- SeparationWorker：分离任务，run() 开始时创建一个 Separator（模型只加载
  一次），全部文件共用，避免每文件重载模型（批量场景的主要提速点）。
- CombineWorker：合成任务（人声＋伴奏回混），逐对调用 mix.combine，不加载
  模型；信号与 SeparationWorker 完全一致，主窗口接线可复用。

引擎惰性导入：worker 模块只依赖 Qt/轻量模块，torch（约 2-6s 导入 + 上 GB
内存）推迟到首个分离任务才加载——UI 启动、列表编辑、合成任务零引擎开销。
"""

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..log import log_exception
from ..models import DEFAULT_MODEL
from ..native import run_batch
from .i18n import LANG_ZH, tr
from .progress import ProgressTracker


@dataclass
class SeparationParams:
    """UI 表单 → SeparationWorker 的参数（替代原先手拼的 dict）。

    字段名即引擎调用契约的一部分，默认值与 UI 表单的初始值一致；
    batch_size 为 None 时引擎回落模型自带配置（UI 的 0 值已转成 None）。
    """

    model_name: str = DEFAULT_MODEL
    device: str = "auto"
    fmt: str = "auto"
    pcm: str = "PCM_24"
    bigshifts: int = 1
    batch_size: int | None = None
    tta: bool = False


@dataclass
class CombineParams:
    """UI 合成表单 → CombineWorker 的参数。"""

    vocal_gain: float = 1.0
    inst_gain: float = 1.0
    fmt: str = "auto"
    pcm: str = "PCM_24"
    normalize: bool = False


class SeparationWorker(QObject):
    # phase, done, total, file_idx, file_total, file_pct(0-100, 文件内)
    progress = Signal(str, int, int, int, int, int)
    file_done = Signal(int, list)      # file_idx, 写出文件列表
    file_failed = Signal(int, str)     # file_idx, 错误信息
    file_rejected = Signal(int)        # 预检未过的原始下标（格式不支持）
    precheck_ready = Signal(object)    # 将要分离的原始下标列表；空则不加载模型
    all_finished = Signal(int, int, bool)  # 成功数, 失败数, 是否取消

    def __init__(self, files: list[Path], out_dir: str, params: SeparationParams,
                 lang: str = LANG_ZH):
        super().__init__()
        self.files = files
        self.out_dir = out_dir
        self.params = params
        self.lang = lang
        self._cancel = False
        self._cur_idx = 0
        self._job_total = 0
        self._tracker = ProgressTracker(params.bigshifts, tta=params.tta)

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        # 任何出口恰好一次 all_finished。成功路径靠 emitted 挡住 finally 再发一次。
        emitted = False
        ok = failed = 0

        def finish(ok_n: int, failed_n: int, cancelled: bool) -> None:
            nonlocal emitted, ok, failed
            ok, failed = ok_n, failed_n
            if emitted:
                return
            emitted = True
            self.all_finished.emit(ok_n, failed_n, cancelled)

        try:
            try:
                # 预检不该拉起 torch：引擎 import 放在确认有文件可分离之后
                from .files import precheck_audio
            except Exception as e:
                log_exception("预检模块导入失败")
                msg = friendly_error(e, self.lang)
                for idx in range(len(self.files)):
                    self.file_failed.emit(idx, msg)
                finish(0, len(self.files), False)
                return

            ok_idx: list[int] = []
            for idx, f in enumerate(self.files):
                if self._cancel:
                    break
                try:
                    good = bool(precheck_audio(f))
                except Exception:
                    log_exception(f"预检失败: {f}")
                    good = False
                if good:
                    ok_idx.append(idx)
                else:
                    self.file_rejected.emit(idx)
            if self._cancel:
                finish(0, 0, True)
                return
            if not ok_idx:
                self.precheck_ready.emit([])
                finish(0, len(self.files), False)
                return
            self.precheck_ready.emit(list(ok_idx))

            try:
                # 惰性导入：有文件要分离才加载 torch（单测 patch uvr_lite.engine.Separator）
                from ..engine import CancelledError, Separator
            except Exception as e:
                log_exception(f"加载引擎失败: {self.params.model_name}")
                msg = friendly_error(e, self.lang)
                for compact in range(len(ok_idx)):
                    self.file_failed.emit(compact, msg)
                finish(0, len(ok_idx), False)
                return

            total = len(ok_idx)
            self._job_total = total
            self.progress.emit("load", 0, 1, 0, total, 0)
            try:
                sep = Separator(
                    model_name=self.params.model_name,
                    device=self.params.device,
                    batch_size=self.params.batch_size,
                    verbose=False,
                )
            except Exception as e:
                # 引擎加载失败（权重损坏/CUDA 不可用等）没有控制台可看 traceback，
                # 先落盘再按原样上报给用户（信号语义不变）
                log_exception(f"加载模型失败: {self.params.model_name}")
                msg = friendly_error(e, self.lang)
                for compact in range(total):
                    self.file_failed.emit(compact, msg)
                finish(0, total, False)
                return

            def process(compact):
                src_idx = ok_idx[compact]
                self._cur_idx = compact
                f = self.files[src_idx]
                # 每文件重置 tracker：_pass_done 残留会导致下一文件 chunk 从 50% 起算、
                # infer 回调再把进度打回（进度条回跳）
                self._tracker = ProgressTracker(self.params.bigshifts, tta=self.params.tta)
                if self._cancel:
                    return 2
                try:
                    written = sep.separate(
                        str(f), str(self.out_dir),
                        pcm=self.params.pcm,
                        fmt=self.params.fmt,
                        bigshifts=self.params.bigshifts,
                        tta=self.params.tta,
                        progress_callback=self._on_progress,
                    )
                    self.file_done.emit(compact, written)
                    return 0
                except CancelledError:
                    self._cancel = True
                    return 2
                except Exception as e:
                    log_exception(f"分离失败（第 {compact + 1}/{total} 个）: {f}")
                    self.file_failed.emit(compact, friendly_error(e, self.lang))
                    return 1

            ok, failed = run_batch(total, process)
            finish(ok, failed, self._cancel)
        except Exception:
            log_exception("分离任务异常退出")
            finish(ok, failed, self._cancel)
        finally:
            if not emitted:
                self.all_finished.emit(ok, failed, self._cancel)

    def _on_progress(self, phase: str, done: int, total: int) -> bool:
        pct = round(self._tracker.on_progress(phase, done, total) * 100)
        file_total = self._job_total or len(self.files)
        self.progress.emit(phase, done, total, self._cur_idx, file_total, pct)
        return not self._cancel


class CombineWorker(QObject):
    """合成任务 Worker：逐对（人声, 伴奏）调用 mix.combine，信号与分离一致。"""

    # phase, done, total, file_idx, file_total, file_pct(0-100, 文件内)
    progress = Signal(str, int, int, int, int, int)
    file_done = Signal(int, list)      # file_idx, 写出文件列表
    file_failed = Signal(int, str)     # file_idx, 错误信息
    all_finished = Signal(int, int, bool)  # 成功数, 失败数, 是否取消

    def __init__(self, pairs: list[tuple[Path, Path]], out_dir: str, params: CombineParams,
                 lang: str = LANG_ZH):
        super().__init__()
        self.pairs = pairs
        self.out_dir = out_dir
        self.params = params
        self.lang = lang
        self._cancel = False
        self._cur_idx = 0
        self._tracker = ProgressTracker()

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        emitted = False
        ok = failed = 0

        def finish(ok_n: int, failed_n: int, cancelled: bool) -> None:
            nonlocal emitted, ok, failed
            ok, failed = ok_n, failed_n
            if emitted:
                return
            emitted = True
            self.all_finished.emit(ok_n, failed_n, cancelled)

        try:
            try:
                # 惰性导入：mix 不 import torch，合成任务比分离任务更早可用
                from ..errors import CancelledError
                from ..mix import combine
            except Exception as e:
                log_exception("合成模块导入失败")
                msg = friendly_error(e, self.lang)
                total = len(self.pairs)
                for idx in range(total):
                    self.file_failed.emit(idx, msg)
                finish(0, total, False)
                return

            total = len(self.pairs)

            def process(idx):
                vocals, instrumental = self.pairs[idx]
                self._cur_idx = idx
                self._tracker = ProgressTracker()  # 每对重置，进度不回跳
                if self._cancel:
                    return 2
                try:
                    written = combine(
                        str(vocals), str(instrumental), str(self.out_dir),
                        vocal_gain=self.params.vocal_gain,
                        inst_gain=self.params.inst_gain,
                        pcm=self.params.pcm,
                        fmt=self.params.fmt,
                        normalize=self.params.normalize,
                        verbose=False,
                        progress_callback=self._on_progress,
                    )
                    self.file_done.emit(idx, [str(written)])
                    return 0
                except CancelledError:
                    self._cancel = True
                    return 2
                except Exception as e:
                    log_exception(f"合成失败（第 {idx + 1}/{total} 对）: {vocals}")
                    self.file_failed.emit(idx, friendly_error(e, self.lang))
                    return 1

            ok, failed = run_batch(total, process)
            finish(ok, failed, self._cancel)
        except Exception:
            log_exception("合成任务异常退出")
            finish(ok, failed, self._cancel)
        finally:
            if not emitted:
                self.all_finished.emit(ok, failed, self._cancel)

    def _on_progress(self, phase: str, done: int, total: int) -> bool:
        pct = round(self._tracker.on_progress(phase, done, total) * 100)
        self.progress.emit(phase, done, total, self._cur_idx, len(self.pairs), pct)
        return not self._cancel


class _DownloadWorker(QObject):
    """下载类任务的公共骨架：进度转发、取消标志、完成/失败信号。

    子类只需实现 _install()（调用具体的下载函数）与定制 _cancelled_text；
    取消语义统一为：回调返回 False → 下载函数抛 InterruptedError →
    finished(False, _cancelled_text)。
    """

    # CUDA wheel 和下载＋解压累计值超过 2 GiB；Qt int 只有 32 位，保留 Python 整数。
    progress = Signal(object, object)   # done_bytes, total_bytes
    finished = Signal(bool, str)  # 是否成功, 错误/取消信息

    _cancelled_key = "err.dl_cancelled"

    def __init__(self, lang: str = LANG_ZH):
        super().__init__()
        self.lang = lang
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            result = self._install()
        except InterruptedError:
            # 取消是用户主动行为，不是故障：不写日志（正常路径不该有噪声）
            self.finished.emit(False, tr(self._cancelled_key, self.lang))
        except Exception as e:
            # 下载失败的详细原因（哪个源、第几次重试）落盘，UI 只显示一行摘要
            log_exception(f"下载任务失败: {type(self).__name__}")
            self.finished.emit(False, str(e))
        else:
            self.finished.emit(True, str(result or ""))

    def _install(self) -> str | None:
        raise NotImplementedError

    def _cb(self, done: int, total: int) -> bool:
        self.progress.emit(done, total)
        return not self._cancel


class ModelDownloadWorker(_DownloadWorker):
    """模型权重下载任务（复用 ensure_model：断点续传 + SHA256）。"""

    _cancelled_key = "err.model_dl_cancelled"

    def __init__(self, model_name: str, lang: str = LANG_ZH):
        super().__init__(lang=lang)
        self.model_name = model_name

    def _install(self) -> None:
        from ..download import ensure_model

        ensure_model(self.model_name, progress_callback=self._cb)


class CudaTorchWorker(_DownloadWorker):
    """CUDA 推理引擎下载安装任务（复用 install_cuda_torch：断点续传 + SHA256）。

    进度回调贯穿下载与解压阶段（累计尺度单调递增，进度条不回跳）；可取消
    （wheel 缓存保留，下次直接从解压开始）。
    """

    def __init__(self, base: Path, lang: str = LANG_ZH):
        super().__init__(lang=lang)
        self.base = Path(base)

    def _install(self) -> None:
        from ..download import install_cuda_torch

        install_cuda_torch(self.base, progress_callback=self._cb)


class UpdateCheckWorker(QObject):
    """后台检查 GitHub Releases 最新版本（不阻塞主界面）。"""

    checked = Signal(object, str)  # UpdateInfo | None, error_text

    def __init__(self, timeout: float = 15.0):
        super().__init__()
        self.timeout = timeout

    def run(self) -> None:
        try:
            from ..updater import check_for_update

            info = check_for_update(timeout=self.timeout)
        except Exception as e:
            self.checked.emit(None, str(e))
        else:
            self.checked.emit(info, "")


class UpdateDownloadWorker(_DownloadWorker):
    """后台下载覆盖更新安装器（流式 + 断点续传 + SHA256 校验）。"""

    _cancelled_key = "err.update_dl_cancelled"

    def __init__(self, info, lang: str = LANG_ZH):
        super().__init__(lang=lang)
        self.info = info

    def _install(self) -> str:
        from ..updater import download_update

        dest = download_update(self.info, progress_callback=self._cb)
        return str(dest)


def friendly_error(e: Exception, lang: str = LANG_ZH) -> str:
    """把异常转成非专业用户可读的信息。

    audioread 导入失败必须留在这里，不能冒出 worker.run()。
    """
    no_backend: type | tuple = ()
    try:
        from audioread.exceptions import NoBackendError
        no_backend = NoBackendError
    except Exception:
        no_backend = ()
    try:
        if no_backend and isinstance(e, no_backend):
            return tr("err.no_backend", lang)
    except Exception:
        pass
    try:
        msg = str(e).strip()
    except Exception:
        msg = ""
    if isinstance(e, AssertionError) and "not compiled with cuda enabled" in msg.lower():
        return tr("err.torch_no_cuda", lang)
    name = type(e).__name__
    return f"{name}: {msg}" if msg else name
