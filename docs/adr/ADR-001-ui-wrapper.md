# ADR-001：uvr-lite UI 外包装与桌面分发

- 状态：**已接受并演进至 v0.2.0**
  - 2026-08-03：初版决策（24 项），确立 PySide6 桌面外包装与 Inno Setup 分发（弃用 PyInstaller 向导与 2 GB 上限的 NSIS）。
  - 2026-09：改为**单包半在线**（CUDA torch 不再随包内置，降为可选联网下载），落地本地日志（`logs/uvr-lite.log`）。
  - 2026-12（v0.2.0）：彻底转为 **GUI-only**（移除 `uvr_lite/cli.py`、`uvr_lite/quality.py` 及独立 `num_overlap` 控件）；DSP 与批处理核心迁至 Rust（`native/`）；重做 5 档梯度模型（SCNet Base → BS-RoFormer Revive 2 / Resurrection / Mel-Band RoFormer Becruily Deux），支持模型与 CUDA 引擎按需安装/卸载、设置页自定义模型导入、中/英双语热切换及 GitHub Releases 静默覆盖更新；取消所有第三方镜像源，仅使用官方源（GitHub / HuggingFace / PyTorch / PyPI）。
- 背景：面向自用与亲友的非专业桌面用户，提供零前置一键安装、中英双语界面、清晰的硬件分级指引与平滑的覆盖升级体验。

## 现行决策（v0.2.0 实态）

| # | 决策 | 现行结论 |
|---|---|---|
| 1 | UI 形态 | PySide6-Essentials 桌面 GUI（核心必选依赖，不再设 `[ui]` extras）；顶部「人声分离 / 音轨合成 / 设置」三页 |
| 2 | 调用方式 | 进程内调用 `engine.Separator`（分离）与 `mix.combine`（流式合成），通过进度回调与取消契约交互 |
| 3 | 核心功能集 | 音频文件/文件夹拖拽与格式预检 + 5 档梯度模型（各档 overlap 来自模型 YAML，不再提供手动 `num_overlap` 控件）+ 参数表单（device / 7 种输出格式 / 位深 / bigshifts / batch-size / TTA）+ 音轨自动配对与增益合成 + 实时进度/ETA/取消 + 硬件性能推荐矩阵（分离页 + 设置页）+ 模型/CUDA 按需安装与卸载 + 设置页自定义模型导入 + GitHub 覆盖更新 |
| 4 | 启动入口 | 仅桌面入口：`pyproject.toml` `[project.gui-scripts]` 注册 `uvr-lite = "uvr_lite.ui.__main__:main"`；Windows 安装版快捷方式指向 `{app}\python\pythonw.exe -m uvr_lite.ui --model-dir "{app}\models"`；源码 checkout 提供自动切入 `.venv` 的 `uvr-lite.pyw`（旧 `uvr-lite ui` / `install-cuda` / `mix` CLI 子命令已移除） |
| 5 | 进度与取消 | `progress_callback(phase, done, total) -> bool`，返回 `False` 抛 `CancelledError` 并清理 `*.part` 与本次未完成产物 |
| 6 | 图标与配图 | `scripts/make_icon.py` 直接读取 `uvr_lite/ui/theme.py` 的 `TOKENS` 生成 `uvr-lite.ico` 与 Inno Setup 向导 BMP（不再保留未使用的 `uvr-lite.png`） |
| 7 | 安装器形态 | Inno Setup 7（Pascal Script）单包离线安装程序 `uvr-lite-setup_v{version}.exe`（`lzma2/max`），内置绿色 Python 3.12.13 + 全部依赖 + CPU torch + 默认随包模型（`scnet_cpu` 与 `bs_revive2`），安装过程纯本地复制、无联网下载步骤；CUDA 引擎（~3.3 GB）在应用内「设置 → 推理引擎」随时按需安装/卸载 |
| 8 | 安装目录结构 | 单安装目录，默认 `{userpf}\uvr-lite`（`%LOCALAPPDATA%\Programs\uvr-lite`，无 venv）：`app\`（代码快照含 `uvr_dsp.dll` 与 `LICENSE`）+ `python\`（绿色 Python + 依赖）+ `torch_cpu\`（按需追加 `torch_cuda\`）+ `models\`（含 `custom/` 与 `custom_models.json`）+ `logs\` |
| 9 | 覆盖更新 | 支持应用内检测 GitHub Releases（`notify` / `auto` / `off`）与 SHA-256 校验下载，以 `/SP- /SILENT /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS /RESTART /DIR=...` 静默覆盖；`install.iss` 的 `[InstallDelete]` 只清空并替换 `app\`、`python\`、`torch_cpu\`，保留 `torch_cuda\`、`models\`（内置模型用 `onlyifdoesntexist`）、`logs\` 与 `torch.ini`，并在静默更新结束后自动重启界面 |
| 10 | 卸载 | 标准 Inno Setup 卸载器（控制面板/开始菜单）：`[UninstallDelete]` 清理 `app\`、`python\`、`torch_cpu\`、`torch_cuda\`、`torch_cuda.partial\`、`torch.ini`、`models\`，删除快捷方式与 `HKCU\Software\uvr-lite` 注册表项；有意保留 `logs\` 便于报障 |
| 11 | 下载源策略 | 仅使用官方源（GitHub Releases、HuggingFace、PyTorch 官方源、PyPI），全量文件均做 SHA-256 校验并支持断点续传（已移除历史第三方镜像源） |
| 12 | 界面语言 | 轻量词典 `uvr_lite/ui/i18n.py` 驱动中/英双语，在「设置 → 通用」下拉框实时热切换（运行中锁定）；首次启动跟随系统语言，首次安装由 Inno Setup 写入 `HKCU\Software\uvr-lite\uvr-lite\language` 联动初始化（升级不覆盖已有选择） |
| 13 | 平台范围 | Windows 提供 Inno Setup 7 安装包与 `install.bat`；Linux / macOS 提供 `install.sh`（均在建 venv 前先校验 Python >= 3.10 与 Rust >= 1.73） |
| 14 | 失败与日志 | 格式预检拦截不可解码文件（标 ✗ 不入队列）；队列单文件失败跳过继续并汇总；错误通过单一线程安全 `RotatingFileHandler` 落盘 `logs/uvr-lite.log`（2 MB × 3，WARNING+），非遥测 |
| 15 | 回归验证 | 离线回归脚本 `scripts/verify_native.py` 覆盖 Rust DSP、流式合成、配对、取消、5 档模型、自定义模型、更新横幅与 Qt 控件状态机（旧 `tests/` 目录已于 `477261f` 移出仓库） |

## 精度口径注记

- 分发权重若经 `scripts/strip_model.py` 转 fp16（仅转换浮点张量 `is_floating_point()`），只声明权重级单位舍入上限（2⁻¹¹ ≈ 0.049% ≈ −66.2 dB），不声明未经同输入 fp32/fp16 A/B 复核的输出级 dB。

## 后续可选项（未实现）

- 音频内嵌试听、实时频谱预览、批量多任务并行、Windows 代码签名、Linux/macOS 图形安装包。
