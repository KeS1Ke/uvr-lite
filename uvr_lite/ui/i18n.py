"""Desktop UI internationalization (Chinese / English).

Lightweight dictionary-driven i18n with zero external build toolchain (no .ts/.qm
compilation needed, and compatible with PySide6's pruned translations/ directory).
"""

from __future__ import annotations

import locale

LANG_ZH = "zh"
LANG_EN = "en"

# Displayed in the language selector dropdown (always in each language's own name).
LANG_CHOICES: tuple[tuple[str, str], ...] = (
    (LANG_ZH, "中文"),
    (LANG_EN, "English"),
)


def normalize_lang(value: object) -> str | None:
    """Normalize a language identifier (QSettings / Inno Setup / locale) to 'zh' or 'en'."""
    if value is None:
        return None
    text = str(value).strip().lower().replace("-", "_")
    if not text:
        return None
    if text in {"zh", "chinesesimplified", "chinese"} or text.startswith("zh_"):
        return LANG_ZH
    if text in {"en", "english"} or text.startswith("en_"):
        return LANG_EN
    return None


def detect_system_lang(system_locale: str | None = None) -> str:
    """Detect default UI language from OS locale: Chinese systems → 'zh', others → 'en'."""
    loc = system_locale
    if loc is None:
        try:
            from PySide6.QtCore import QLocale

            loc = QLocale.system().name()
        except Exception:
            loc = ""
    if not loc:
        try:
            loc = locale.getlocale()[0] or ""
        except Exception:
            loc = ""
    return LANG_ZH if str(loc).strip().lower().startswith("zh") else LANG_EN


ZH: dict[str, str] = {
    "window.title": "uvr-lite 人声分离/合成 {version}",
    # Models
    "model.scnet_cpu": "1  极速 CPU  ·  SCNet",
    "model.mel_kim": "2  均衡实用  ·  Mel-Kim",
    "model.bs_revive2": "3  超净人声  ·  BS Revive 2",
    "model.bs_resurrection": "4  专业旗舰  ·  BS Resurrection",
    "model.mel_becruily_deux": "5  旗舰丰满  ·  Becruily Deux",
    "mode.settings": "设置",
    "settings.general": "通用",
    "settings.language": "界面语言",
    "settings.advanced": "分离与性能",
    "settings.note": "显存不足时批大小设为 1。时移越多越慢，TTA 额外推理两次。",
    "hint.scnet_cpu": "轻量 4 轨架构（SDR 10.25 dB），普通 CPU 即可 1–2 分钟完成整曲。",
    "hint.mel_kim": "经典通用人声模型（SDR 11.01 dB），兼顾纯净度与人声自然感。",
    "hint.bs_revive2": "极低串音（SDR 11.03 dB · 串音控制顶尖），适合干声提取与清唱素材。",
    "hint.bs_resurrection": "开源综合旗舰（SDR 11.34 dB），体积仅 205 MB，细节与纯净度全面领先。",
    "hint.mel_becruily_deux": (
        "高丰满度旗舰（SDR 11.35 dB），保留更多高频泛音与气声，适合混音回用。"
    ),
    "hw.scnet_cpu": "任意 CPU · 4 GB 内存 · CPU 约 1–2 分钟 · GPU 约 5 秒",
    "hw.mel_kim": "推荐 NVIDIA 4 GB+ 显存 · GPU 约 15–25 秒 · CPU 约 12 分钟",
    "hw.bs_revive2": "推荐 NVIDIA 6 GB+ 显存 · GPU 约 25–40 秒 · 不建议纯 CPU",
    "hw.bs_resurrection": "推荐 NVIDIA 8 GB+ 显存 · GPU 约 20–35 秒 · CPU 约 15 分钟",
    "hw.mel_becruily_deux": "推荐 NVIDIA 8 GB+ 显存 · GPU 约 25–40 秒 · CPU 约 17 分钟",
    "table.scnet_cpu.role": "CPU 首选 · SDR 10.25 dB",
    "table.mel_kim.role": "通用均衡 · SDR 11.01 dB",
    "table.bs_revive2.role": "极低串音 · SDR 11.03 dB",
    "table.bs_resurrection.role": "综合旗舰 · SDR 11.34 dB",
    "table.mel_becruily_deux.role": "丰满细节 · SDR 11.35 dB",
    "table.scnet_cpu.hw": "任意 CPU · 4GB 内存 · 1–2 分",
    "table.mel_kim.hw": "NVIDIA 4GB+ · GPU 15–25s",
    "table.bs_revive2.hw": "NVIDIA 6GB+ · GPU 25–40s",
    "table.bs_resurrection.hw": "NVIDIA 8GB+ · GPU 20–35s",
    "table.mel_becruily_deux.hw": "NVIDIA 8GB+ · GPU 25–40s",
    "model.tag_installed": "已装 · {mb} MB",
    "model.tag_missing": "未装 · {mb} MB",
    "model.btn_download_size": "下载模型（~{mb} MB）",
    "model.btn_uninstall_size": "卸载模型（释放 ~{mb} MB）",
    "model.btn_hw_guide": "硬件性能推荐 ↗",
    "model.hw_cpu_warn": "{hw}（当前未装 CUDA 引擎，纯 CPU 推理会较慢）",
    "model.uninstall_title": "卸载模型",
    "model.uninstall_confirm": "确定卸载「{label}」并释放约 {mb} MB 磁盘空间？\n随时可以重新下载。",
    "model.uninstalled_status": "已卸载模型「{label}」，释放 {mb} MB。",
    "models.box": "模型管理与硬件性能推荐",
    "models.env_line_gpu": (
        "本机环境：CPU {cores} 线程 · {gpu}（{vram:.1f} GB）· CUDA 引擎：{cuda_state}"
    ),
    "models.env_line_nogpu": (
        "本机环境：CPU {cores} 线程 · 未检测到 NVIDIA 显卡 · CUDA 引擎：{cuda_state}"
    ),
    "models.badge_recommended": "[本机推荐]",
    "models.cuda_state_installed": "已安装（推荐 3–5 档 GPU 加速）",
    "models.cuda_state_pending": "待重启卸载",
    "models.cuda_state_missing": "未安装（纯 CPU 推荐 1 档 SCNet）",
    "models.col_model": "档位与模型",
    "models.col_role": "效果 / SDR",
    "models.col_size": "体积",
    "models.col_hw": "推荐硬件与速度",
    "models.col_action": "状态与操作",
    "models.btn_install": "安装",
    "models.btn_uninstall": "卸载",
    "models.btn_cancel_dl": "取消",
    "models.btn_cancel_pct": "取消 ({pct}%)",
    "models.dl_progress_inline": "正在下载「{label}」… {done:.0f}/{total:.0f} MB（{pct}%{speed}）",
    "models.size_mb": "{mb} MB",
    # Custom models
    "custom.btn_import": "＋ 导入自定义模型",
    "custom.dialog_title": "导入自定义分离模型",
    "custom.label_name": "显示名称",
    "custom.placeholder_name": "例如：我的 BS-RoFormer 模型",
    "custom.label_weight": "权重文件（.ckpt / .safetensors / .pth）",
    "custom.label_yaml": "配置文件（.yaml / .yml）",
    "custom.label_arch": "模型架构",
    "custom.label_note": "备注（可选）",
    "custom.placeholder_note": "例如：高纯净人声 / 8 GB 显存推荐",
    "custom.btn_browse": "浏览…",
    "custom.btn_ok": "校验并导入",
    "custom.btn_cancel": "取消",
    "custom.dialog_weight_title": "选择模型权重文件",
    "custom.dialog_weight_filter": "模型权重 (*.ckpt *.safetensors *.pth *.pt);;所有文件 (*)",
    "custom.dialog_yaml_title": "选择模型配置 YAML",
    "custom.dialog_yaml_filter": "YAML 配置 (*.yaml *.yml);;所有文件 (*)",
    "custom.arch_inferred": "已从 YAML 自动识别架构：{arch}",
    "custom.missing_banner": "自定义模型「{label}」的文件已缺失，请移除后重新导入。",
    "custom.missing_msg_title": "自定义模型文件缺失",
    "custom.missing_msg_body": "该自定义模型的权重或配置文件已不存在，请移除后重新导入。",
    "custom.imported_status": "已导入自定义模型「{name}」（{mb} MB）。",
    "custom.prefix_label": "自定义 · {name}",
    "custom.role": "自定义 · {arch}",
    "custom.hint_default": "用户导入的自定义模型（架构：{arch}）。",
    "custom.hw_gpu": "自定义 {arch} · {mb} MB · 建议 NVIDIA {vram} GB+ 显存",
    "custom.hw_cpu": "自定义 {arch} · {mb} MB · 支持 CPU 或 GPU",
    "custom.btn_remove_size": "移除自定义模型（释放 ~{mb} MB）",
    "custom.btn_remove": "移除",
    "custom.remove_title": "移除自定义模型",
    "custom.remove_confirm": (
        "确定移除自定义模型「{name}」并删除应用内拷贝（约 {mb} MB）？\n"
        "不会影响你硬盘上的原始文件。"
    ),
    "custom.removed_status": "已移除自定义模型「{name}」，释放 {mb} MB。",
    # Updates
    "update.policy_label": "软件更新",
    "update.mode_notify": "启动提醒更新",
    "update.mode_auto": "自动后台下载，就绪后提示安装",
    "update.mode_off": "关闭自动检查（仅手动）",
    "update.btn_check": "检查更新",
    "update.btn_checking": "检查中…",
    "update.btn_install_now": "立即覆盖更新",
    "update.btn_restart_install": "立即重启覆盖安装",
    "update.btn_download": "下载更新",
    "update.btn_open_release": "前往 GitHub 下载",
    "update.btn_later": "稍后",
    "update.btn_cancel": "取消下载",
    "update.status_idle": "当前版本 v{version}（覆盖更新保留已装 CUDA 与模型）",
    "update.status_checking": "正在检查 GitHub 最新版本…",
    "update.status_latest": "已是最新版本（v{version}）。",
    "update.status_available": "发现新版本 v{version}（覆盖更新保留已装 CUDA 与模型）",
    "update.status_downloading": "正在下载更新 v{version}…",
    "update.status_downloading_pct": (
        "正在下载更新 v{version}… {done:.1f}/{total:.1f} MB（{pct}%{speed}）"
    ),
    "update.status_ready": "更新 v{version} 已就绪，可立即重启覆盖安装（保留 CUDA 与模型）。",
    "update.status_failed": "检查/下载更新失败：{err}",
    "update.banner_available": "发现新版本 v{version}（保留已装 CUDA 与模型）",
    "update.banner_ready": "新版本 v{version} 已下载就绪，重启即可覆盖安装（保留 CUDA 与模型）",
    "update.banner_downloading": "正在后台下载更新 v{version}… {pct}%{speed}",
    "update.busy_title": "任务进行中",
    "update.busy_body": "请先等待当前分离/合成任务完成或取消后再覆盖更新。",
    "update.confirm_title": "覆盖更新",
    "update.confirm_body": (
        "将覆盖更新至 v{version} 并重启 uvr-lite。\n"
        "已安装的 CUDA 引擎、模型和自定义模型都会完整保留。确定继续？"
    ),
    "update.launch_fail": "无法启动更新安装程序：{err}",
    # Modes
    "mode.separate": "人声分离",
    "mode.combine": "音轨合成",
    # Model banner
    "banner.missing": "模型「{label}」未下载，下载后即可开始分离。",
    "banner.btn_download": "下载模型",
    "banner.btn_cancel": "取消下载",
    "banner.downloading": "正在下载模型…（可取消，断点续传）",
    "banner.downloading_pct": "正在下载模型… {done:.0f}/{total:.0f} MB（{pct}%{speed}，可取消）",
    "banner.cancelling": "正在取消…",
    "banner.done_status": "模型下载完成，可以开始分离了。",
    "banner.failed": "模型下载未完成：{err}（失败原因见日志，点击重试）",
    "banner.failed_tooltip": "前往「设置」页点击「查看日志」可以看到完整失败原因。",
    # Separation page - files
    "sep.files_box": "音频队列",
    "sep.drop_hint": "拖入音频或点击添加\nWAV · FLAC · MP3 · OGG · OPUS · AIFF · M4A · AAC",
    "sep.btn_add_files": "＋ 添加文件",
    "sep.btn_add_folder": "添加文件夹",
    "sep.btn_remove": "移除所选",
    "sep.btn_clear": "清空",
    # Separation page - parameters
    "sep.param_box": "分离选项",
    "sep.label_model": "模型档位",
    "sep.label_device": "设备",
    "sep.label_format": "输出格式",
    "sep.label_pcm": "位深 · bit",
    "sep.label_bigshifts": "时移次数",
    "sep.label_batch": "批大小",
    "sep.batch_default": "自动",
    "sep.check_tta": "测试时增强（TTA）",
    # Quality presets
    # Engine panel
    "engine.box": "推理引擎",
    "engine.hint": (
        "有 6–8 GB+ NVIDIA 显卡时建议安装 CUDA 引擎并选用 3–5 档模型；"
        "无独显时用 1 档 SCNet 即可流畅运行。"
    ),
    "engine.installed": "CUDA 引擎已安装 ✓（设备选「自动」将优先 GPU 加速）",
    "engine.btn_uninstall_size": "卸载 CUDA 引擎（释放 ~{gb:.1f} GB）",
    "engine.btn_uninstall": "卸载 CUDA 引擎",
    "engine.btn_pending_uninstall": "待重启释放",
    "engine.pending_uninstall": "CUDA 引擎已标记卸载，关闭并重启 uvr-lite 后将自动释放磁盘空间。",
    "engine.uninstall_title": "卸载 CUDA 引擎",
    "engine.uninstall_confirm": (
        "确定卸载 CUDA 推理引擎并释放约 {gb:.1f} GB 空间？\n"
        "卸载后仍可使用 CPU 推理，随时可重新下载。"
    ),
    "engine.uninstall_removed": "CUDA 推理引擎已卸载，已释放磁盘空间。",
    "engine.uninstall_pending_msg": (
        "当前窗口已加载 CUDA 引擎，已标记卸载并切回自动设备。"
        "重启 uvr-lite 后将自动清理并释放约 {gb:.1f} GB。"
    ),
    "engine.unsupported": "当前环境不支持内置 CUDA 下载，详情见按钮提示。",
    "engine.btn_unavailable": "不可用",
    "engine.not_installed": "CUDA 引擎未安装 — 下载约 3.3 GB 后可用 GPU 加速（NVIDIA 显卡）",
    "engine.btn_download": "下载 CUDA 引擎",
    "engine.downloading": "正在下载 CUDA 引擎…（可取消，断点续传）",
    "engine.installing_pct": "CUDA 引擎安装中… {pct}%{speed}（下载 + 解压，可取消）",
    "engine.installed_title": "CUDA 引擎已安装",
    "engine.installed_msg": (
        "CUDA 引擎安装完成。当前窗口已加载过旧版引擎，重启 uvr-lite 后即可使用 GPU 加速。"
    ),
    "engine.installed_ready_msg": (
        "CUDA 引擎安装完成，已自动启用，无需重启即可使用 GPU 加速。"
    ),
    "engine.failed": "CUDA 引擎下载未完成：{err}（失败原因见日志，点击重试）",
    "engine.switched": "推理引擎已切换，重启 uvr-lite 后生效。",
    "engine.switched_live": "推理引擎已切换，本次运行立即生效。",
    "engine.cuda_missing_status": (
        "未安装 CUDA 引擎，无法使用 CUDA 设备。请先下载 CUDA 引擎，或改用「自动」/「CPU」。"
    ),
    "engine.cuda_restart_required": (
        "当前窗口已加载 CPU 版推理引擎，请先关闭并重启 uvr-lite 以启用 CUDA 引擎，"
        "或将设备改为「CPU」。"
    ),
    # Output directory
    "out.box": "保存位置",
    "out.placeholder": "默认保存到当前目录下的 output 文件夹",
    "out.btn_choose": "浏览文件夹",
    # Mix page
    "mix.files_box": "音轨队列",
    "mix.drop_hint": "拖入人声与伴奏，自动配对\n文件名以 -vocals 和 -instrumental 结尾",
    "mix.btn_add_files": "＋ 添加音轨",
    "mix.param_box": "合成选项",
    "mix.label_vocal_gain": "人声增益",
    "mix.label_inst_gain": "伴奏增益",
    "mix.check_normalize": "峰值归一化至 −1 dBFS",
    "mix.missing_inst": "伴奏",
    "mix.missing_vocals": "人声",
    "mix.item_unmatched": "{name}（缺少{missing}）",
    "mix.item_ignored": "{name}（非分离音轨）",
    "mix.pair_label": "{base}（人声 {vocals} ＋ 伴奏 {inst}）",
    # Action row & status bar
    "action.btn_start_sep": "开始分离",
    "action.btn_start_mix": "开始合成",
    "action.btn_cancel": "取消",
    "action.check_tray": "最小化到系统托盘",
    "status.ready_sep": "就绪，等待添加音频",
    "status.ready_mix": "就绪，等待配对音轨",
    "status.ready": "就绪。",
    "status.preparing": "准备中…",
    "status.cancelling": "正在取消…",
    "status.stopping": "正在停止，请稍候…",
    "status.btn_open_log": "查看日志",
    "status.log_tooltip": "打开日志所在的文件夹，把里面的 uvr-lite.log 发给支持的人就能定位问题。",
    "status.log_file_line": "\n日志文件：{path}",
    "status.lang_tooltip": "切换界面语言 / Switch UI language",
    # File dialogs
    "dialog.add_audio_title": "选择音频文件",
    "dialog.audio_filter": (
        "音频文件 (*.wav *.flac *.mp3 *.m4a *.ogg *.opus *.aiff *.aif "
        "*.aac *.wma *.alac *.ape *.wv *.caf *.w64 *.rf64 *.webm *.mp4);;所有文件 (*)"
    ),
    "dialog.add_folder_title": "选择输入文件夹（自动扫描其中音频）",
    "dialog.out_dir_title": "选择输出文件夹",
    "dialog.mix_files_title": "选择音轨文件（人声与伴奏）",
    "dialog.mix_folder_title": "选择文件夹（自动配对 *-vocals / *-instrumental）",
    # List / drag-and-drop feedback
    "status.added_files": "已添加 {added} 个文件，共 {total} 个。",
    "status.no_new_files": "共 {total} 个文件（无新增，已在列表中）。",
    "status.folder_unreadable": "无法读取文件夹：{name}（权限不足？）。",
    "status.folder_no_audio": (
        "该文件夹里没有找到支持的音频文件（wav/flac/mp3/ogg/opus/aiff/m4a 等）。"
    ),
    "status.mix_added": "已添加 {added} 个音轨文件，已配对 {pairs} 组。",
    "status.mix_no_new": "无新增音轨（已在列表中），当前已配对 {pairs} 组。",
    "status.mix_folder_empty": "该文件夹里没有找到分离音轨（*-vocals / *-instrumental）。",
    "status.drop_mix_added": "已添加 {added} 个音轨文件。",
    "status.drop_mix_no_new": "无新增音轨（已在列表中）。",
    "status.drop_mix_pairs": "已配对 {pairs} 组。",
    "status.drop_empty_dirs": "文件夹里没有找到支持的音频：{names}{more}。",
    "status.drop_failed_dirs": "无法读取文件夹：{names}{more}（权限不足？）。",
    "status.drop_more": " 等（共 {count} 个）",
    "status.drop_ignored": "已忽略 {count} 个非音频文件。",
    "status.drop_ncm": "跳过 {count} 个 .ncm 加密文件（请先转为 FLAC/MP3 等标准音频再添加）。",
    "status.drop_none": "没有可添加的音频文件（支持 wav/flac/mp3/ogg/opus/aiff/m4a 等）。",
    "list.sep": "、",
    # Message boxes
    "msg.info_title": "提示",
    "msg.no_files": "请先添加音频文件（选择文件/文件夹或拖拽）。",
    "msg.model_missing_title": "模型未下载",
    "msg.model_missing_body": "请先点击顶部「下载模型」按钮下载该模型的权重，再开始分离。",
    "msg.mix_no_pairs_title": "没有可配对的音轨",
    "msg.mix_no_pairs_body": (
        "列表中没有成对的人声＋伴奏。\n"
        "文件名以 -vocals 与 -instrumental（或 -inst）结尾时会自动配对。"
    ),
    "msg.mix_no_files_body": "请先添加人声与伴奏文件，或选择文件夹自动配对。",
    "msg.precheck_none_title": "没有可处理的文件",
    "msg.precheck_none_body": "所选文件都无法识别为音频格式，请检查文件是否损坏。",
    "msg.sep_done_title": "分离完成",
    "msg.mix_done_title": "合成完成",
    "msg.cancelled_title": "已取消",
    "msg.cancelled_prefix": "已取消。{msg}",
    "msg.btn_open_out": "打开输出文件夹",
    "msg.btn_ok": "确定",
    "msg.log_open_fail_title": "打不开日志文件夹",
    "msg.log_open_fail_body": (
        "暂时打不开日志所在的文件夹（可能是安装目录不能写入）。"
        "如果问题一直出现，把这段提示截图发给支持的人就行。"
    ),
    # Progress & ETA
    "progress.loading": "正在加载模型 · {model}\n已用 {elapsed} · 首次加载需数秒，请稍候…",
    "progress.sep": "[{idx}/{total}] {name} · {phase} {pct}%\n已用 {elapsed} · 预计剩余 {eta}",
    "progress.mix": "[{idx}/{total}] {name} · {phase} {pct}%\n已用 {elapsed} · 预计剩余 {eta}",
    "progress.eta_calc": "估算中…",
    "progress.eta_hour_min": "{h} 小时 {m} 分",
    "progress.eta_min_sec": "{m} 分 {s} 秒",
    "progress.eta_sec": "{s} 秒",
    "progress.phase.load": "加载模型",
    "progress.phase.decode": "解码音频",
    "progress.phase.infer": "分离推理",
    "progress.phase.chunk": "分离推理",
    "progress.phase.tta": "TTA 增强",
    "progress.phase.tta_chunk": "TTA 增强",
    "progress.phase.mix": "音轨合成",
    "progress.phase.write": "写出文件",
    # Item notes & failures
    "item.unsupported": "（格式不支持）",
    "status.precheck_skipped": "{count} 个文件无法识别为音频，已跳过：{names}",
    "status.sep_failed": "{name} 处理失败，已跳过（{err}）",
    "status.mix_failed": "{name} 合成失败，已跳过（{err}）",
    "item.unknown_file": "未知文件（队列索引 {idx}）",
    "item.unknown_stem": "未知音轨（队列索引 {idx}）",
    # Summary & errors
    "summary.all_ok": "全部成功：{ok} 个文件。",
    "summary.partial": "成功 {ok} 个，失败 {failed} 个：\n{names}",
    "err.unknown": "未知原因",
    "err.no_backend": "音频解码失败：文件可能损坏或格式不受支持",
    "err.torch_no_cuda": (
        "当前加载的是 CPU 版 PyTorch，无法使用 CUDA（请重启应用或确认已安装 CUDA 引擎）"
    ),
    "err.dl_cancelled": "已取消（断点续传，可随时重新下载）",
    "err.model_dl_cancelled": "已取消（支持断点续传，可随时重新下载）",
    "err.update_dl_cancelled": "更新下载已取消",
    # Tray
    "tray.tooltip": "uvr-lite 正在后台运行",
    "tray.show": "显示主窗口",
    "tray.quit": "退出",
    # Queue context menu
    "menu.reveal_output": "在资源管理器中定位输出",
    "menu.open_output": "播放输出文件",
    "menu.reveal_source": "定位源文件",
    # Crash dialog & About footer
    "crash.title": "程序遇到未预期错误",
    "crash.body": (
        "uvr-lite 发生未捕获异常，详细信息已写入日志。"
        "你可以打开日志目录或复制脱敏诊断信息用于反馈。"
    ),
    "crash.btn_open_log": "打开日志",
    "crash.btn_copy": "复制诊断信息",
    "about.btn_license": "开源许可",
    "about.license_title": "开源许可（MIT）",
    "about.license_missing": "未找到 LICENSE 文件。",
}

EN: dict[str, str] = {
    "window.title": "uvr-lite Vocal Separation & Mixing {version}",
    # Models
    "model.scnet_cpu": "1  Fast CPU  ·  SCNet",
    "model.mel_kim": "2  Balanced  ·  Mel-Kim",
    "model.bs_revive2": "3  Ultra Clean  ·  BS Revive 2",
    "model.bs_resurrection": "4  Flagship SOTA  ·  BS Resurrection",
    "model.mel_becruily_deux": "5  Fullness SOTA  ·  Becruily Deux",
    "mode.settings": "Settings",
    "settings.general": "General",
    "settings.language": "Language",
    "settings.advanced": "Separation and performance",
    "settings.note": "Low VRAM? Use batch size 1. Shifts take time. TTA adds two passes.",
    "hint.scnet_cpu": (
        "Lightweight 4-stem model (SDR 10.25 dB); finishes a full song in 1–2 min on CPU."
    ),
    "hint.mel_kim": (
        "Proven general vocal separator (SDR 11.01 dB), balancing clarity and natural tone."
    ),
    "hint.bs_revive2": (
        "Top-tier bleed suppression (SDR 11.03 dB), ideal for clean isolated vocals."
    ),
    "hint.bs_resurrection": (
        "Open flagship (SDR 11.34 dB) in just 205 MB — leading vocal detail and cleanliness."
    ),
    "hint.mel_becruily_deux": (
        "Fullness-focused flagship (SDR 11.35 dB), preserving air and harmonics for remixing."
    ),
    "hw.scnet_cpu": "Any CPU · 4 GB RAM · ~1–2 min on CPU · ~5 s on GPU",
    "hw.mel_kim": "Rec. NVIDIA 4 GB+ VRAM · ~15–25 s GPU · ~12 min CPU",
    "hw.bs_revive2": "Rec. NVIDIA 6 GB+ VRAM · ~25–40 s GPU · CPU not recommended",
    "hw.bs_resurrection": "Rec. NVIDIA 8 GB+ VRAM · ~20–35 s GPU · ~15 min CPU",
    "hw.mel_becruily_deux": "Rec. NVIDIA 8 GB+ VRAM · ~25–40 s GPU · ~17 min CPU",
    "table.scnet_cpu.role": "CPU pick · SDR 10.25 dB",
    "table.mel_kim.role": "Balanced · SDR 11.01 dB",
    "table.bs_revive2.role": "Low bleed · SDR 11.03 dB",
    "table.bs_resurrection.role": "Flagship · SDR 11.34 dB",
    "table.mel_becruily_deux.role": "Fullness · SDR 11.35 dB",
    "table.scnet_cpu.hw": "Any CPU · 4GB RAM · 1–2m",
    "table.mel_kim.hw": "NVIDIA 4GB+ · GPU 15–25s",
    "table.bs_revive2.hw": "NVIDIA 6GB+ · GPU 25–40s",
    "table.bs_resurrection.hw": "NVIDIA 8GB+ · GPU 20–35s",
    "table.mel_becruily_deux.hw": "NVIDIA 8GB+ · GPU 25–40s",
    "model.tag_installed": "Installed · {mb} MB",
    "model.tag_missing": "Not installed · {mb} MB",
    "model.btn_download_size": "Download (~{mb} MB)",
    "model.btn_uninstall_size": "Uninstall (~{mb} MB)",
    "model.btn_hw_guide": "Hardware Guide ↗",
    "model.hw_cpu_warn": "{hw} (No CUDA engine installed; CPU will be slow)",
    "model.uninstall_title": "Uninstall Model",
    "model.uninstall_confirm": (
        "Uninstall \"{label}\" and free ~{mb} MB of disk space?\n"
        "You can re-download it anytime."
    ),
    "model.uninstalled_status": "Uninstalled \"{label}\", freed {mb} MB.",
    "models.box": "Models & Hardware Performance Guide",
    "models.env_line_gpu": (
        "This machine: {cores} CPU threads · {gpu} ({vram:.1f} GB) · CUDA: {cuda_state}"
    ),
    "models.env_line_nogpu": (
        "This machine: {cores} CPU threads · No NVIDIA GPU detected · CUDA: {cuda_state}"
    ),
    "models.badge_recommended": "[Recommended]",
    "models.cuda_state_installed": "Installed (GPU ready for Tiers 3–5)",
    "models.cuda_state_pending": "Pending uninstall on restart",
    "models.cuda_state_missing": "Not installed (Tier 1 SCNet recommended on CPU)",
    "models.col_model": "Tier & Model",
    "models.col_role": "Quality / SDR",
    "models.col_size": "Size",
    "models.col_hw": "Hardware & Speed",
    "models.col_action": "Action",
    "models.btn_install": "Install",
    "models.btn_uninstall": "Uninstall",
    "models.btn_cancel_dl": "Cancel",
    "models.btn_cancel_pct": "Cancel ({pct}%)",
    "models.dl_progress_inline": (
        "Downloading \"{label}\"… {done:.0f}/{total:.0f} MB ({pct}%{speed})"
    ),
    "models.size_mb": "{mb} MB",
    # Custom models
    "custom.btn_import": "＋ Import Custom Model",
    "custom.dialog_title": "Import Custom Separation Model",
    "custom.label_name": "Display name",
    "custom.placeholder_name": "e.g. My BS-RoFormer Model",
    "custom.label_weight": "Weight file (.ckpt / .safetensors / .pth)",
    "custom.label_yaml": "Config YAML (.yaml / .yml)",
    "custom.label_arch": "Architecture",
    "custom.label_note": "Note (optional)",
    "custom.placeholder_note": "e.g. Clean vocals / 8 GB VRAM",
    "custom.btn_browse": "Browse…",
    "custom.btn_ok": "Validate & Import",
    "custom.btn_cancel": "Cancel",
    "custom.dialog_weight_title": "Select Model Weight File",
    "custom.dialog_weight_filter": (
        "Model Weights (*.ckpt *.safetensors *.pth *.pt);;All Files (*)"
    ),
    "custom.dialog_yaml_title": "Select Model Config YAML",
    "custom.dialog_yaml_filter": "YAML Config (*.yaml *.yml);;All Files (*)",
    "custom.arch_inferred": "Auto-detected architecture from YAML: {arch}",
    "custom.missing_banner": (
        "Files for custom model \"{label}\" are missing. Remove and re-import it."
    ),
    "custom.missing_msg_title": "Custom Model Missing",
    "custom.missing_msg_body": (
        "The weight or config file for this custom model is missing. "
        "Please remove and re-import it."
    ),
    "custom.imported_status": "Imported custom model \"{name}\" ({mb} MB).",
    "custom.prefix_label": "Custom · {name}",
    "custom.role": "Custom · {arch}",
    "custom.hint_default": "User-imported custom model (arch: {arch}).",
    "custom.hw_gpu": "Custom {arch} · {mb} MB · Rec. NVIDIA {vram} GB+ VRAM",
    "custom.hw_cpu": "Custom {arch} · {mb} MB · CPU or GPU ready",
    "custom.btn_remove_size": "Remove Custom (~{mb} MB)",
    "custom.btn_remove": "Remove",
    "custom.remove_title": "Remove Custom Model",
    "custom.remove_confirm": (
        "Remove custom model \"{name}\" and delete its app copy (~{mb} MB)?\n"
        "Your original source files will not be touched."
    ),
    "custom.removed_status": "Removed custom model \"{name}\", freed {mb} MB.",
    # Updates
    "update.policy_label": "Software updates",
    "update.mode_notify": "Notify on startup",
    "update.mode_auto": "Auto-download & prompt to install",
    "update.mode_off": "Manual check only",
    "update.btn_check": "Check for Updates",
    "update.btn_checking": "Checking…",
    "update.btn_install_now": "Install Update",
    "update.btn_restart_install": "Restart & Install Update",
    "update.btn_download": "Download Update",
    "update.btn_open_release": "Open Release Page",
    "update.btn_later": "Later",
    "update.btn_cancel": "Cancel",
    "update.status_idle": "Current v{version} (overlay updates preserve CUDA & models)",
    "update.status_checking": "Checking GitHub Releases…",
    "update.status_latest": "You are up to date (v{version}).",
    "update.status_available": "Update v{version} available (preserves CUDA & models)",
    "update.status_downloading": "Downloading update v{version}…",
    "update.status_downloading_pct": (
        "Downloading v{version}… {done:.1f}/{total:.1f} MB ({pct}%{speed})"
    ),
    "update.status_ready": "Update v{version} ready to install (preserves CUDA & models).",
    "update.status_failed": "Update check/download failed: {err}",
    "update.banner_available": "New version v{version} available (preserves CUDA & models)",
    "update.banner_ready": "Update v{version} ready — restart to install (preserves CUDA & models)",
    "update.banner_downloading": "Downloading update v{version}… {pct}%{speed}",
    "update.busy_title": "Task Running",
    "update.busy_body": (
        "Please wait for or cancel the active separation/mixing job before updating."
    ),
    "update.confirm_title": "Install Update",
    "update.confirm_body": (
        "Install update v{version} and restart uvr-lite?\n"
        "Your installed CUDA engine, models, and custom models will be preserved."
    ),
    "update.launch_fail": "Failed to launch installer: {err}",
    # Modes
    "mode.separate": "Separate",
    "mode.combine": "Mix",
    # Model banner
    "banner.missing": (
        "Model \"{label}\" is not downloaded yet. Download it to start separating."
    ),
    "banner.btn_download": "Download Model",
    "banner.btn_cancel": "Cancel Download",
    "banner.downloading": "Downloading model… (cancellable, resumable)",
    "banner.downloading_pct": (
        "Downloading model… {done:.0f}/{total:.0f} MB ({pct}%{speed}, cancellable)"
    ),
    "banner.cancelling": "Cancelling…",
    "banner.done_status": "Model download complete. Ready to separate.",
    "banner.failed": "Model download incomplete: {err} (see log for details; click to retry)",
    "banner.failed_tooltip": "Open Settings and click \"View Logs\" to see the full error.",
    # Separation page - files
    "sep.files_box": "Audio queue",
    "sep.drop_hint": (
        "Drop audio or click to browse\n"
        "WAV · FLAC · MP3 · OGG · OPUS · AIFF · M4A · AAC"
    ),
    "sep.btn_add_files": "＋ Files",
    "sep.btn_add_folder": "Add folder",
    "sep.btn_remove": "Remove",
    "sep.btn_clear": "Clear",
    # Separation page - parameters
    "sep.param_box": "Separation",
    "sep.label_model": "Model preset",
    "sep.label_device": "Device",
    "sep.label_format": "Format",
    "sep.label_pcm": "Bit depth",
    "sep.label_bigshifts": "Time shifts",
    "sep.label_batch": "Batch size",
    "sep.batch_default": "Auto",
    "sep.check_tta": "Test-time augmentation (TTA)",
    # Quality presets
    # Engine panel
    "engine.box": "Inference Engine",
    "engine.hint": (
        "With a 6–8 GB+ NVIDIA GPU, install CUDA for Tiers 3–5. "
        "Without a GPU, Tier 1 SCNet runs smoothly on CPU."
    ),
    "engine.installed": "CUDA engine installed ✓ (Device \"auto\" will prefer GPU acceleration)",
    "engine.btn_uninstall_size": "Uninstall CUDA (~{gb:.1f} GB)",
    "engine.btn_uninstall": "Uninstall CUDA",
    "engine.btn_pending_uninstall": "Pending Restart",
    "engine.pending_uninstall": (
        "CUDA engine is marked for uninstall. Restart uvr-lite to reclaim disk space."
    ),
    "engine.uninstall_title": "Uninstall CUDA Engine",
    "engine.uninstall_confirm": (
        "Uninstall the CUDA inference engine and free ~{gb:.1f} GB?\n"
        "CPU separation remains available, and you can re-download CUDA anytime."
    ),
    "engine.uninstall_removed": "CUDA inference engine uninstalled and disk space freed.",
    "engine.uninstall_pending_msg": (
        "CUDA is loaded in this session. Marked for uninstall and switched Device to auto — "
        "restart uvr-lite to free ~{gb:.1f} GB."
    ),
    "engine.unsupported": "Bundled CUDA download unavailable. Hover over the button for details.",
    "engine.btn_unavailable": "Unavailable",
    "engine.not_installed": (
        "CUDA engine not installed — download ~3.3 GB for NVIDIA GPU acceleration"
    ),
    "engine.btn_download": "Download CUDA Engine",
    "engine.downloading": "Downloading CUDA engine… (cancellable, resumable)",
    "engine.installing_pct": (
        "Installing CUDA engine… {pct}%{speed} (download + extract, cancellable)"
    ),
    "engine.installed_title": "CUDA Engine Installed",
    "engine.installed_msg": (
        "CUDA engine installed. This session already loaded the previous engine—"
        "restart uvr-lite to use GPU acceleration."
    ),
    "engine.installed_ready_msg": (
        "CUDA engine installed and enabled immediately. "
        "No restart needed to use GPU acceleration."
    ),
    "engine.failed": "CUDA engine download incomplete: {err} (see log for details; click to retry)",
    "engine.switched": "Inference engine switched. Restart uvr-lite for it to take effect.",
    "engine.switched_live": "Inference engine switched and active immediately.",
    "engine.cuda_missing_status": (
        "CUDA engine is not installed. Please download it first, "
        "or switch Device to \"auto\" / \"cpu\"."
    ),
    "engine.cuda_restart_required": (
        "This session already loaded the CPU engine. Please restart uvr-lite to enable CUDA, "
        "or switch Device to \"cpu\"."
    ),
    # Output directory
    "out.box": "Save to",
    "out.placeholder": "Default folder: ./output",
    "out.btn_choose": "Browse",
    # Mix page
    "mix.files_box": "Stem queue",
    "mix.drop_hint": "Drop stems to pair them\nMatch files ending in -vocals and -instrumental",
    "mix.btn_add_files": "＋ Stems",
    "mix.param_box": "Mixing",
    "mix.label_vocal_gain": "Vocal gain",
    "mix.label_inst_gain": "Backing gain",
    "mix.check_normalize": "Normalize peak to −1 dBFS",
    "mix.missing_inst": "instrumental",
    "mix.missing_vocals": "vocals",
    "mix.item_unmatched": "{name} (missing {missing})",
    "mix.item_ignored": "{name} (not a separated stem)",
    "mix.pair_label": "{base} (Vocals: {vocals} + Inst: {inst})",
    # Action row & status bar
    "action.btn_start_sep": "Start Separation",
    "action.btn_start_mix": "Start Mixing",
    "action.btn_cancel": "Cancel",
    "action.check_tray": "Minimize to Tray",
    "status.ready_sep": "Ready to add audio",
    "status.ready_mix": "Ready to pair stems",
    "status.ready": "Ready.",
    "status.preparing": "Preparing…",
    "status.cancelling": "Cancelling…",
    "status.stopping": "Stopping, please wait…",
    "status.btn_open_log": "View Logs",
    "status.log_tooltip": "Open the log folder and share uvr-lite.log when reporting an issue.",
    "status.log_file_line": "\nLog file: {path}",
    "status.lang_tooltip": "Switch UI language / 切换界面语言",
    # File dialogs
    "dialog.add_audio_title": "Select Audio Files",
    "dialog.audio_filter": (
        "Audio Files (*.wav *.flac *.mp3 *.m4a *.ogg *.opus *.aiff *.aif "
        "*.aac *.wma *.alac *.ape *.wv *.caf *.w64 *.rf64 *.webm *.mp4);;All Files (*)"
    ),
    "dialog.add_folder_title": "Select Input Folder (Auto-Scan Audio)",
    "dialog.out_dir_title": "Select Output Folder",
    "dialog.mix_files_title": "Select Stem Files (Vocals & Instrumental)",
    "dialog.mix_folder_title": "Select Folder (Auto-Pair *-vocals / *-instrumental)",
    # List / drag-and-drop feedback
    "status.added_files": "Added {added} file(s), {total} total.",
    "status.no_new_files": "{total} file(s) total (no new files added).",
    "status.folder_unreadable": "Cannot read folder: {name} (permission denied?).",
    "status.folder_no_audio": "No supported audio files found in this folder.",
    "status.mix_added": "Added {added} stem file(s); {pairs} pair(s) matched.",
    "status.mix_no_new": "No new stems added; {pairs} pair(s) matched.",
    "status.mix_folder_empty": (
        "No separated stems (*-vocals / *-instrumental) found in this folder."
    ),
    "status.drop_mix_added": "Added {added} stem file(s).",
    "status.drop_mix_no_new": "No new stems added.",
    "status.drop_mix_pairs": "{pairs} pair(s) matched.",
    "status.drop_empty_dirs": "No supported audio files found in folder(s): {names}{more}.",
    "status.drop_failed_dirs": "Cannot read folder(s): {names}{more} (permission denied?).",
    "status.drop_more": " and more ({count} total)",
    "status.drop_ignored": "Ignored {count} non-audio file(s).",
    "status.drop_ncm": (
        "Skipped {count} encrypted .ncm file(s) (convert to standard FLAC/MP3 first)."
    ),
    "status.drop_none": "No supported audio files to add.",
    "list.sep": ", ",
    # Message boxes
    "msg.info_title": "Notice",
    "msg.no_files": "Please add audio files first (select files/folder or drag & drop).",
    "msg.model_missing_title": "Model Not Downloaded",
    "msg.model_missing_body": (
        "Please click \"Download Model\" at the top to download the model weights first."
    ),
    "msg.mix_no_pairs_title": "No Paired Stems",
    "msg.mix_no_pairs_body": (
        "No matched vocal + instrumental pairs in the list.\n"
        "Files ending in -vocals and -instrumental (or -inst) are paired automatically."
    ),
    "msg.mix_no_files_body": (
        "Please add vocal and instrumental files, or select a folder to auto-pair."
    ),
    "msg.precheck_none_title": "No Processable Files",
    "msg.precheck_none_body": (
        "None of the selected files could be recognized as valid audio. "
        "Please check if they are corrupted."
    ),
    "msg.sep_done_title": "Separation Complete",
    "msg.mix_done_title": "Mixing Complete",
    "msg.cancelled_title": "Cancelled",
    "msg.cancelled_prefix": "Cancelled. {msg}",
    "msg.btn_open_out": "Open Output Folder",
    "msg.btn_ok": "OK",
    "msg.log_open_fail_title": "Cannot Open Log Folder",
    "msg.log_open_fail_body": (
        "Unable to open the log folder (the install directory may be read-only). "
        "If this keeps happening, please share a screenshot of this message."
    ),
    # Progress & ETA
    "progress.loading": "Loading model · {model}\nElapsed {elapsed} · Initializing weights…",
    "progress.sep": "[{idx}/{total}] {name} · {phase} {pct}%\nElapsed {elapsed} · ETA {eta}",
    "progress.mix": "[{idx}/{total}] {name} · {phase} {pct}%\nElapsed {elapsed} · ETA {eta}",
    "progress.eta_calc": "estimating…",
    "progress.eta_hour_min": "{h}h {m}m",
    "progress.eta_min_sec": "{m}m {s}s",
    "progress.eta_sec": "{s}s",
    "progress.phase.load": "Loading model",
    "progress.phase.decode": "Decoding",
    "progress.phase.infer": "Separating",
    "progress.phase.chunk": "Separating",
    "progress.phase.tta": "TTA pass",
    "progress.phase.tta_chunk": "TTA pass",
    "progress.phase.mix": "Mixing",
    "progress.phase.write": "Writing",
    # Item notes & failures
    "item.unsupported": " (unsupported format)",
    "status.precheck_skipped": "{count} file(s) not recognized as audio, skipped: {names}",
    "status.sep_failed": "{name} failed, skipped ({err})",
    "status.mix_failed": "{name} failed to mix, skipped ({err})",
    "item.unknown_file": "Unknown file (index {idx})",
    "item.unknown_stem": "Unknown stem (index {idx})",
    # Summary & errors
    "summary.all_ok": "All succeeded: {ok} file(s).",
    "summary.partial": "Succeeded: {ok}, Failed: {failed}:\n{names}",
    "err.unknown": "Unknown error",
    "err.no_backend": "Audio decode failed: file may be corrupted or format unsupported",
    "err.torch_no_cuda": (
        "The active PyTorch build does not support CUDA "
        "(restart the app or install the CUDA engine)"
    ),
    "err.dl_cancelled": "Cancelled (resumable; you can download again anytime)",
    "err.model_dl_cancelled": "Cancelled (resumable; you can download again anytime)",
    "err.update_dl_cancelled": "Update download cancelled",
    # Tray
    "tray.tooltip": "uvr-lite is running in the background",
    "tray.show": "Show Window",
    "tray.quit": "Quit",
    # Queue context menu
    "menu.reveal_output": "Reveal Output",
    "menu.open_output": "Open Output",
    "menu.reveal_source": "Reveal Source",
    # Crash dialog & About footer
    "crash.title": "Unexpected Error",
    "crash.body": (
        "uvr-lite encountered an unhandled exception. Details were written to the log. "
        "You can open the log folder or copy sanitized diagnostics for reporting."
    ),
    "crash.btn_open_log": "Open Logs",
    "crash.btn_copy": "Copy Diagnostics",
    "about.btn_license": "License",
    "about.license_title": "Open Source License (MIT)",
    "about.license_missing": "LICENSE file not found.",
}

CATALOGS: dict[str, dict[str, str]] = {
    LANG_ZH: ZH,
    LANG_EN: EN,
}


def tr(key: str, lang: str = LANG_ZH, **kwargs: object) -> str:
    """Look up a localized UI string and format placeholders if provided."""
    catalog = CATALOGS.get(lang, ZH)
    text = catalog[key]
    return text.format(**kwargs) if kwargs else text


def model_label(model_name: str, lang: str = LANG_ZH) -> str:
    """Display name for a registered model key."""
    key = f"model.{model_name}"
    catalog = CATALOGS.get(lang, ZH)
    return catalog.get(key, model_name)
