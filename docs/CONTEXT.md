# uvr-lite 领域术语表（CONTEXT）

轻量级人声/伴奏分离与合成工具：分离把整曲拆成人声/伴奏，合成（mix）再把两者合回整曲。

> 本项目术语表，随实现演进维护。UI 外包装演进决策见 [ADR-001](adr/ADR-001-ui-wrapper.md)。

## 核心术语

| 术语 | 定义 |
|---|---|
| **分离（separate）** | 将一段混合音频拆成两条音轨：人声（vocals）与伴奏（instrumental）。伴奏 = 原曲 − 人声（数学无损）。重复分离整对共用编号，如 `song-2-vocals` / `song-2-instrumental`；任一侧已有文件时该编号不再复用。 |
| **合成（mix）** | 分离的逆运算：把分离出的人声与伴奏重新合成为整曲。默认精确求和（同源产物可近似无损还原），可选按轨增益与峰值归一化（-1 dBFS）；纯 Rust/DSP 流式分块，不加载模型、不 import torch。进度 phase 为 `decode` / `mix` / `write`，取消抛 `CancelledError` 并清理半成品。 |
| **配对（stem pairing）** | 按文件名自动识别人声/伴奏并成对：`-vocals` / `_vocals` 对应人声，`-instrumental` / `_instrumental` / `-inst` / `_inst` 对应伴奏（大小写不敏感、扩展名可不同，另兼容空格分隔）。`pair_stems()` 结果分**已配对 / 未配对 / 忽略**三类；同基名多候选只配最早的一对，其余进未配对，不静默挑文件。 |
| **5 档梯度模型（models）** | 按硬件门槛与质量由低到高排列的五套预设（见 [uvr_lite/models.py](../uvr_lite/models.py)）：① `scnet_cpu`（SCNet Base，42 MB，CPU 友好，随包内置）→ ② `mel_kim`（913 MB，4 GB+ VRAM）→ ③ `bs_revive2`（639 MB，6 GB+ VRAM，随包内置）→ ④ `bs_resurrection`（205 MB，8 GB+ VRAM）→ ⑤ `mel_becruily_deux`（435 MB，8 GB+ VRAM）。支持逐个按需安装与卸载，逐文件校验 SHA-256。 |
| **自定义模型（custom_models）** | 用户在设置页导入本地权重（`.ckpt`/`.safetensors`/`.pth`/`.pt`）与配置（`.yaml`/`.yml`），支持 `bs_roformer` / `mel_band_roformer` / `bs_conformer` / `mel_band_conformer` / `scnet`。导入前通过安全 YAML 加载与模型实例化校验，复制到 `models/custom/<slug>/` 并记录到 `models/custom_models.json`（覆盖更新保留，卸载只删副本不碰原文件）。 |
| **引擎（engine）** | `uvr_lite/engine.py` 的分离执行层，提供 `Separator` 会话复用类与 `separate_file()` 薄封装。 |
| **audio_io / output_policy** | `uvr_lite/audio_io.py`：支持 18 种音频格式的解码 / 重采样 / 顶层扫描共享层（`libsndfile` 10 种 + `audioread` 8 种，不 import torch）；`uvr_lite/output_policy.py`：统一管理 7 种输出格式（`auto`/`flac`/`wav`/`mp3`/`ogg`/`opus`/`aiff`）、采样率约束与超峰浮点切换。 |
| **进度回调（progress_callback）** | 分离 / 合成向调用方上报进度的钩子：`callback(phase, done, total) -> bool`。返回 `False` 表示请求取消。普通推理子块为 `chunk`，TTA 增强子块为 `tta_chunk`，分别映射进度区间。 |
| **取消与半成品清理** | 回调返回 `False` 后抛 `CancelledError`（`uvr_lite/errors.py`）；写入阶段始终先落 `*.part` 再原子替换，取消后删除本次已写出的半成品，不留残缺文件。 |
| **任务队列（queue）** | UI 中待处理音频的列表，支持多选、拖拽或选择文件夹（非递归扫描 18 种音频格式，去重追加）。按添加顺序经 Rust `run_batch` 串行处理；开始前先做格式预检（不可解码项标 ✗ 跳过）；单文件失败跳过继续，结束汇总"成功 N / 失败 M"。 |
| **UI 外包装** | 面向非专业用户的中/英双语 PySide6 桌面界面，仅提供桌面入口（无 CLI）。顶部「人声分离 / 音轨合成 / 设置」三页，分离页与设置页均提供硬件性能推荐，切换页面保留任务队列，启动时恢复上次任务页。 |
| **全量离线安装包** | Inno Setup 7 制作的单包标准安装程序（`installer/install.iss`）：内置代码快照 + 绿色 Python 3.12 + CPU torch + 默认随包模型（`scnet_cpu` + `bs_revive2`），纯离线安装即用。CUDA 引擎不在安装向导中提供，可在应用内「设置 → 推理引擎」随时按需安装或卸载。默认安装位置 `{userpf}\uvr-lite`（`%LOCALAPPDATA%\Programs\uvr-lite`）。 |
| **GitHub 覆盖更新（updater）** | `uvr_lite/updater.py`：检测 GitHub Releases 新版本（策略：`notify` 启动提醒 / `auto` 自动下载 / `off` 手动检查），校验 SHA-256 后以 `/SP- /SILENT /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS /RESTART /DIR=...` 启动安装器。`install.iss` 的 `[InstallDelete]` 只刷新 `app/`、`python/`、`torch_cpu/`，保留 `torch_cuda/`、`models/`（含自定义模型）、`logs/` 与 `torch.ini`。 |
| **推理引擎切换与卸载** | `torch_cpu/` 与（按需安装的）`torch_cuda/` 独立存放；应用内切换写 `torch.ini`。若当前进程尚未 `import torch`，`refresh_torch_paths()` 即时热生效，否则提示重启生效。应用内卸载 `torch_cuda/` 时若当前未加载 CUDA 立即删除，否则写 `.pending_uninstall` 在下次启动时自动清理。 |
| **CUDA 引擎环境门槛** | 内置 CUDA wheel 仅提供 `cp312 / win_amd64`（`torch-2.7.1+cu128`），下载前由 `download.cuda_engine_requirements()` 校验（64 位 x64 Windows + Python 3.12 放行）；不匹配时禁用下载并给出完整说明与 PyPI 替代命令。 |
| **快捷方式与启动器** | 安装版生成桌面与开始菜单快捷方式（♪ 图标），指向 `{app}\python\pythonw.exe -m uvr_lite.ui --model-dir "{app}\models"`；源码版提供 `.venv/Scripts/uvr-lite.exe`（`.venv/bin/uvr-lite`）与自动切入 `.venv` 的 `uvr-lite.pyw`。 |
| **界面语言与参数记忆** | 轻量词典 `uvr_lite/ui/i18n.py` 驱动中/英实时热切换（无 Qt `.qm`）；`QSettings("uvr-lite", "uvr-lite")` 记住模型、参数、输出目录、更新策略与语言；首次安装由 Inno Setup 写入 `HKCU\Software\uvr-lite\uvr-lite\language` 联动初始化。 |
| **运行日志与卸载** | 单一共享 `RotatingFileHandler` 写 `{安装目录}/logs/uvr-lite.log`（2 MB × 3，UTF-8，仅 WARNING 及以上，带线程锁防 Windows 回滚锁冲突）。卸载清理快捷方式、注册表（`HKCU\Software\uvr-lite`）、`app/`、`python/`、`torch_cpu/`、`torch_cuda/`、`torch.ini` 与 `models/`，有意保留 `logs/` 供报障排错。 |

## 文件角色

| 路径 | 角色 |
|---|---|
| [native/lib.rs](../native/lib.rs) / [native/files.rs](../native/files.rs) | Rust 核心：分块、反射填充、时移与 TTA、滚动重叠相加、伴奏相减、流式混合与归一化、目录扫描、配对、命名及批处理循环 |
| [uvr_lite/native.py](../uvr_lite/native.py) | Rust `uvr_dsp` ctypes 同步绑定；构建用 `python scripts/build_native.py`，离线回归用 `python scripts/verify_native.py` |
| [uvr_lite/models.py](../uvr_lite/models.py) | 5 档内置模型注册表（URL / SHA-256 / 体积 / 硬件推荐 / 退役清单）与旧键兼容解析 |
| [uvr_lite/custom_models.py](../uvr_lite/custom_models.py) | 自定义模型校验、架构推断、安全 YAML 加载与 `models/custom/` 增删查 |
| [uvr_lite/download.py](../uvr_lite/download.py) | 模型与 CUDA 引擎多段断点续传下载、SHA-256 校验与按需卸载 |
| [uvr_lite/updater.py](../uvr_lite/updater.py) | GitHub Releases 更新检查、SHA-256 校验下载与静默覆盖更新启动 |
| [uvr_lite/engine.py](../uvr_lite/engine.py) | 分离引擎（`Separator` 会话复用 + `separate_file` 薄封装） |
| [uvr_lite/mix.py](../uvr_lite/mix.py) | 合成引擎 `combine()`：流式分块人声＋伴奏回混，纯 DSP（不 import torch） |
| [uvr_lite/stems.py](../uvr_lite/stems.py) | 音轨配对与共享输出命名（`pair_stems` / `find_stem_pairs` / `split_stem`） |
| [uvr_lite/audio_io.py](../uvr_lite/audio_io.py) / [uvr_lite/output_policy.py](../uvr_lite/output_policy.py) | 18 格式解码重采样扫描共享层 & 7 格式写出策略 |
| [uvr_lite/errors.py](../uvr_lite/errors.py) / [uvr_lite/log.py](../uvr_lite/log.py) | 共享 `CancelledError` & 线程安全本地文件日志 |
| [uvr_lite/__init__.py](../uvr_lite/__init__.py) | 版本号、torch_cpu/torch_cuda 路径热切换与启动期延迟卸载清理 |
| [uvr_lite/ui/](../uvr_lite/ui/) | PySide6 双语桌面 UI（分离 / 合成 / 设置三页、硬件推荐矩阵、自定义模型导入、更新横幅、后台 Worker） |
| [installer/install.iss](../installer/install.iss) / [installer/copy_app.py](../installer/copy_app.py) | Inno Setup 7 安装/覆盖更新/卸载脚本与代码快照复制器 |
| [scripts/build_installer.py](../scripts/build_installer.py) | 一键打包脚本（从 `pyproject.toml` 派生依赖 → 编译原生库 → 组装 bundle → 一致性校验 → ISCC 编译） |

## 历史决策索引

- **ADR-001**（2026-08 → 2026-12）：桌面 UI 外包装与分发演进——从最初 PyInstaller/NSIS 探索转为 **Inno Setup 7 单包半在线**（CPU torch 离线内置，CUDA 按需下载/卸载），v0.2.0 移除旧版 CLI（`cli.py`）与质量档（`quality.py`），引入 Rust DSP 核心、5 档梯度模型（SCNet → Becruily Deux）、自定义模型导入与 GitHub 覆盖更新。
