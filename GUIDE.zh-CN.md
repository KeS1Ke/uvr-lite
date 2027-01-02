[项目主页](README.zh-CN.md)

# uvr-lite 完整指南

**简体中文** | [English](GUIDE.md)

本指南覆盖 uvr-lite v0.3.0 的安装、日常操作、模型与推理引擎管理、覆盖更新和排障。当前源码只提供中 / 英双语 PySide6 桌面应用；旧版命令行界面与质量档已在 v0.2.0 移除。

## Windows 安装

从 [GitHub Releases](https://github.com/KeS1Ke/uvr-lite/releases/latest) 下载最新安装包。发布资产名为 `uvr-lite-setup_v{版本}.exe`（本版本为 `uvr-lite-setup_v0.3.0.exe`），并附带 `SHA256SUMS.txt`；应用内覆盖更新使用同一批资产。

1. 运行安装程序并选择安装目录。默认位置为 `%LOCALAPPDATA%\Programs\uvr-lite`，不需要管理员权限，也不需要另装 Python。
2. 完成向导后，桌面与开始菜单会出现 ♪ 快捷方式。
3. 从快捷方式启动 uvr-lite，按[使用应用](#使用应用)操作。

安装过程完全离线：安装包内置代码快照、绿色 Python 3.12.13、PySide6 等运行依赖、CPU 版 PyTorch，以及两份随包模型权重（1 档 `scnet_cpu` 与 3 档 `bs_revive2`）。CUDA 引擎与其余模型档位在应用内按需安装。安装向导可选择界面语言；首次安装会把该语言写入应用初始设置，后续升级保留你的选择。之后随时可以在「设置 → 通用」中修改。

安装目录结构：

```text
%LOCALAPPDATA%\Programs\uvr-lite\
├── app\            # 代码快照（含 uvr_dsp.dll）
├── python\         # 绿色 Python 3.12 + 依赖
├── torch_cpu\      # CPU 版 PyTorch
├── torch_cuda\     # 仅在应用内安装 CUDA 引擎后存在
├── models\         # 模型权重；自定义模型位于 custom\ 与 custom_models.json
├── logs\           # uvr-lite.log（卸载时有意保留）
├── torch.ini       # 当前推理引擎（应用写入）
└── unins000.exe
```

卸载可在 Windows「设置 → 应用」中操作，或使用开始菜单里的卸载快捷方式。卸载器会删除快捷方式、`HKCU\Software\uvr-lite` 注册表项、`app\`、`python\`、`torch_cpu\`、`torch_cuda\`、`models\`、`torch.ini`；`logs\` 有意保留，便于你把日志附到问题反馈里。

## 源码运行

前置条件：

- Python 3.10 或更新版本
- Rust 1.73 或更新版本，以及对应平台可用的链接器（Rust 核心使用 `usize::div_ceil`）
- Windows、Linux 或 macOS

**Windows：** 在仓库根目录运行 `install.bat`。**Linux / macOS：** 运行 `bash install.sh`。两个脚本都会：

1. 在建任何环境之前校验 Python ≥ 3.10 与 Rust ≥ 1.73。
2. 若 `.venv` 不存在则创建虚拟环境。
3. 安装 PyTorch。Windows 与 Linux 通过 `nvidia-smi` 检测 NVIDIA 显卡：有则安装 CUDA 版（cu128），失败时回退 CPU 版；无则安装 CPU 版。macOS 安装默认版本（CPU/MPS）。
4. 用 `python scripts/build_native.py` 编译 Rust 动态库，再用 `pip install -e .` 从 PyPI 官方源安装应用与依赖。
5. 下载默认模型（`scnet_cpu`）。

启动方式：Windows 运行 `.venv\Scripts\uvr-lite.exe`，Linux / macOS 运行 `.venv/bin/uvr-lite`。Windows 下也可以直接双击 `uvr-lite.pyw`，存在 `.venv` 时会自动切换到 `.venv\Scripts\pythonw.exe`。

依赖已经装好时，也可以手动执行：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1                     # Linux / macOS：source .venv/bin/activate
pip install "torch>=2.1" --index-url https://download.pytorch.org/whl/cpu   # 有 NVIDIA 显卡时改用 /whl/cu128
python scripts/build_native.py
python -m pip install -e . --index-url https://pypi.org/simple
python -m uvr_lite.ui
```

修改 `native/` 下的代码后，必须重新运行 `python scripts/build_native.py` 编译 `uvr_dsp`。离线回归检查用 `python scripts/verify_native.py`。源码运行直接使用当前检出目录，不会由应用内覆盖更新器更新——该更新器只针对 Inno 安装的 Windows 版本。

## 使用应用

窗口分三页：**人声分离**、**音轨合成**、**设置**。任何时候都可以切换页面，两边队列都会保留；下次启动会回到上次使用的页面。「设置」里的「最小化到系统托盘」（默认关闭）勾选后，最小化会隐藏到通知区域；关闭窗口仍会退出，托盘菜单可以重新显示窗口或退出。

### 分离

1. 把人声分离页的音频文件或文件夹拖进窗口（也可以使用文件 / 文件夹按钮）。
2. 选择模型档位与输出目录。
3. 点击**开始分离**。进度条会显示当前阶段与预计剩余时间；点击取消可中止。

文件夹按非递归方式扫描 18 种受支持的音频格式，重复项会被忽略。开始处理前会逐项预检：无法解码的文件标 ✗ 并跳过。文件按队列顺序逐个处理，单个失败会跳过并继续，结束时汇总「成功 N / 失败 M」。取消会中止当前文件并删除其尚未写完的 `.part` 文件，已完成的作品保留。

重复分离同一首歌会生成带编号的一对输出，如 `歌曲-2-vocals.flac` 与 `歌曲-2-instrumental.flac`；只要该编号任一侧已有文件，编号就不会被复用。伴奏由同一次推理结果按「原曲 − 人声」得到。

输入格式（18 种）：

| 解码方式 | 格式 |
|---|---|
| libsndfile | WAV、FLAC、MP3、OGG、OPUS、AIFF、AIF、CAF、W64、RF64 |
| audioread（需系统解码器，如 FFmpeg） | M4A、AAC、WMA、ALAC、APE、WV、WEBM、MP4 |

输出格式（7 种）：`auto`（默认）、`flac`、`wav`、`mp3`、`ogg`、`opus`、`aiff`。

- `auto` 写出 FLAC；峰值超过 0 dBFS 时自动改写 32-bit float WAV。
- `flac`、`wav`、`aiff` 可选 16-bit 或 24-bit PCM。无损格式在可能削波（峰值高于 0 dBFS）时会自动改写成 32-bit float WAV（选 `aiff` 时为 32-bit float AIFF），并给出提示，而不是静默削波。
- `mp3` 由 libsndfile 以 320 kbps CBR 写出，最多支持两个声道；不在 MPEG Layer III 支持范围内的采样率会回退到 44.1 或 48 kHz。
- `ogg` 为高音质设置的 Ogg Vorbis；`opus` 为 Ogg Opus（不在 Opus 支持范围内的采样率回退到 48 kHz）。

性能相关选项位于分离页与「设置 → 分离与性能」：

- **批大小**（Batch size）：显存紧张时设为 `1`。
- **时移次数**（BigShifts）：额外的循环时移次数；增加可提升质量，但耗时线性增长。
- **TTA**：测试时增强（极性 / 声道反转取平均），推理耗时约为三倍，默认关闭。
- 重叠次数由各模型 YAML 配置决定，不提供手动调节。

### 模型

| 档位 | 模型 | 键名 | 架构 | 体积 | 人声 SDR | 推荐硬件 | Windows 随包内置 |
|---|---|---|---|---|---|---|---|
| 1 | SCNet Base | `scnet_cpu` | `scnet` | 42 MB | 10.25 dB | 任意 CPU · 4 GB+ 内存 | 是（无 CUDA 默认） |
| 2 | Mel-Band RoFormer Kim | `mel_kim` | `mel_band_roformer` | 913 MB | 11.01 dB | NVIDIA 4 GB+ 显存 | 按需下载 |
| 3 | BS-RoFormer Revive 2 | `bs_revive2` | `bs_roformer` | 639 MB | 11.03 dB | NVIDIA 6 GB+ 显存 | 是（有 CUDA 默认） |
| 4 | BS-RoFormer Resurrection | `bs_resurrection` | `bs_roformer` | 205 MB | 11.34 dB | NVIDIA 8 GB+ 显存 | 按需下载 |
| 5 | Mel-Band RoFormer Becruily Deux | `mel_becruily_deux` | `mel_band_roformer` | 435 MB | 11.35 dB | NVIDIA 8 GB+ 显存 | 按需下载 |

表中的 SDR 是模型注册表记录的参考值，不构成对你手头素材的效果保证。

- 分离页与「设置 → 模型管理与硬件性能推荐」都可以按需安装 / 卸载模型。卸载会删除本地权重并释放磁盘空间，之后随时可以重新下载。硬件面板会显示本机 CPU 线程数、检测到的显卡与显存、CUDA 引擎状态，并标出本机推荐的档位。
- 所有下载都来自官方源（GitHub Releases、HuggingFace、PyTorch、PyPI），采用多段断点续传，并逐文件做 SHA-256 校验。`*.verified` 标记会在文件大小、哈希与修改时间不变时缓存校验结果。
- 旧设置里的模型键会自动映射：`bs_roformer_ep317`、`mel_bleedless` → `bs_revive2`，`mel_beta5e` → `mel_becruily_deux`，`mel_preview` → `scnet_cpu`。
- 完整下载地址、校验值与退役清单见 [uvr_lite/models.py](uvr_lite/models.py)。

#### 自定义模型

「设置 → 模型管理与硬件性能推荐」→「＋ 导入自定义模型」：填写显示名称，选择权重文件（`.ckpt`、`.safetensors`、`.pth`、`.pt`）与 YAML 配置（`.yaml`、`.yml`），可选填备注。架构会从 YAML 自动识别，支持 `bs_roformer`、`mel_band_roformer`、`bs_conformer`、`mel_band_conformer` 与 `scnet`。

导入前会安全加载 YAML 并实际实例化模型做校验，通过后才复制文件到 `models/custom/<slug>/` 并记录到 `models/custom_models.json`。覆盖更新会完整保留这些文件。移除自定义模型只删除应用内的副本，不会碰你硬盘上的原始权重与配置。

### 推理引擎

CPU 引擎（`torch_cpu\`）与可选的 CUDA 引擎（`torch_cuda\`）分开存放。在「设置 → 推理引擎」中选择**自动**、**CPU** 或 **CUDA**：自动模式在存在完整 CUDA 安装时优先使用，否则回退 CPU；CPU 模式始终使用 CPU 引擎。

- 切换推理引擎会写入 `torch.ini`。如果当前进程还没有导入 PyTorch，新引擎立即生效；否则应用会提示重启后生效。若已加载的是 CPU 版却请求了 CUDA，也会明确提示需要重启。
- 在「设置 → 推理引擎」中安装 CUDA 引擎：下载约 3.3 GB，支持断点续传，来自 PyTorch 官方 cu128 源。内置 wheel 为 `torch-2.7.1+cu128-cp312-win_amd64`，因此应用内安装要求 64 位 Windows（x64）+ 64 位 Python 3.12——这正是 Windows 安装包内置的环境。其他解释器环境下下载按钮会被禁用并给出说明；其他环境请自行安装 CUDA 版 PyTorch：`pip install torch --index-url https://download.pytorch.org/whl/cu128`。
- 卸载 CUDA 引擎：当前进程未加载 CUDA 时立即删除释放空间；否则标记为待卸载，下次启动时清理 `torch_cuda\`，期间自动回退 CPU。之后可随时重新安装。
- 源码安装（`.venv`）使用你在该环境中安装的 PyTorch；上面的 CPU/CUDA 目录切换只管理安装版的引擎目录。

### 合成

切到**音轨合成**页，拖入人声 / 伴奏文件或整个文件夹。配对按文件名进行，不区分大小写，扩展名可以不同：

- 人声以 `-vocals` 或 `_vocals` 结尾；
- 伴奏以 `-instrumental`、`_instrumental`、`-inst` 或 `_inst` 结尾；
- 空格分隔的写法同样识别。

列表用 ✓ 标出已配对，用 ✗ 标出缺少另一轨的文件。若同一基名有多个候选，只配最早的一对，其余显示为未配对——应用不会静默替你选文件。

人声与伴奏的增益倍数默认各为 1.0（例如想保留较轻的领唱，可降低人声增益），可选开启峰值归一化（目标约 −1 dBFS）。增益为 1.0 且关闭归一化时两轨精确求和，同源音轨可还原到原混音（仅受编解码量化误差影响）。合成会把两轨对齐到较高的采样率（使用高质量 soxr 重采样）、较高的声道数（单声道复制到立体声）与较长的长度（较短轨补零）。输出格式、位深与超峰浮点回退与分离相同。合成按块流式经过 Rust 核心，不加载模型，也不导入 PyTorch。

### 设置项说明

- **通用**：界面语言（中文 / English，实时生效）、最小化到系统托盘、日志文件夹入口、软件更新策略与手动「检查更新」。
- **分离与性能**：推理设备、CUDA 引擎安装 / 卸载，以及性能参数（时移次数、批大小、TTA）。这里同样提示：显存不足时批大小设为 1；时移越多越慢，TTA 额外推理两次。
- **模型管理与硬件性能推荐**：本机 CPU 线程 / 显卡 / 显存 / CUDA 状态，五档模型的安装、卸载与下载进度，以及自定义模型的导入与移除。
- 所选模型、参数、输出目录、更新策略、语言与上次页面会通过 `QSettings("uvr-lite", "uvr-lite")` 在多次运行间记住。

### 覆盖更新（Windows 安装版）

应用内覆盖更新只在 Inno 安装的 Windows 版本中运行。在「设置 → 通用 → 软件更新」中选择：

- **启动提醒更新**（默认）——启动时检查，有新版本时显示横幅；
- **自动后台下载，就绪后提示安装**——后台检查并下载，完成后提示安装；
- **关闭自动检查（仅手动）**——不自动检查，使用「检查更新」。

发现新版本后，应用读取 GitHub 最新 Release，选择安装包资产（`uvr-lite-setup_v{版本}.exe`），校验其 SHA-256（来源为 Release 资产摘要或 `SHA256SUMS.txt`）；下载完成后可点击「立即重启覆盖安装」。安装器以 `/SP- /SILENT /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS /RESTART /DIR=<安装目录>` 静默运行，只刷新 `app\`、`python\` 与 `torch_cpu\`，完整保留 `torch_cuda\`、`models\`（含自定义模型）、`logs\` 与 `torch.ini`，结束后自动重启应用。分离或合成任务进行中不能更新——请先等待完成或取消。下载的更新安装包缓存在 `%TEMP%\uvr-lite\updates`（卸载器不会清理这个缓存）。检查 / 下载失败时状态栏会显示错误，可稍后重试或手动打开 Release 页面。

## 日志与排障

安装版日志写入安装目录下的 `logs\uvr-lite.log`，源码运行写入仓库的 `logs/uvr-lite.log`。日志轮转保留 3 个文件、每个最大 2 MB，UTF-8 编码，级别为 WARNING 及以上。日志只保存在本地，不做遥测。设置页提供打开日志文件夹的入口，错误对话框也会提示日志路径。

**MP3 或 M4A 文件被拒。** MP3 解码需要 libsndfile ≥ 1.1，随包的 `soundfile` ≥ 0.13 已满足；Linux 上请安装 `libsndfile1` 或升级 `soundfile`。M4A、AAC、WMA、ALAC、APE、WV、WEBM、MP4 走 `audioread`，需要 FFmpeg 之类的系统解码器。

**CUDA 安装按钮不可用。** 内置 wheel 只有 `cp312` / `win_amd64`：应用内安装需要 64 位 Windows（x64）与 64 位 Python 3.12，Windows 安装包内置的正是这一环境。其他环境请用 pip 安装 CUDA 版 PyTorch（`pip install torch --index-url https://download.pytorch.org/whl/cu128`）并使用该环境。

**切到 CUDA 后仍显示在 CPU 上运行。** 如果当前进程已经加载了 CPU 版 PyTorch（例如刚跑过一次分离），切换要重启 uvr-lite 后生效；出现这种情况时应用会提示你。

**显存不足或速度太慢。** 把批大小设为 1、关闭 TTA、减少时移次数，或改选更低档位。1 档 SCNet 在没有任何 CUDA 引擎的纯 CPU 环境也能运行（建议 4 GB+ 内存）；2–5 档面向 NVIDIA 显卡。

**合成页没有识别出配对。** 保持相同基名并带有受支持的后缀，例如 `歌曲-vocals.flac` 与 `歌曲-instrumental.flac`（不区分大小写，扩展名可不同）。同基名有多个候选时只配最早的一对，请删除或重命名多余文件。

**输出削波或出现浮点 WAV 提示。** 整数 PCM 无法表示高于 0 dBFS 的峰值。无损格式遇到这种情况会自动改写 32-bit float WAV（或 float AIFF）并给出提示；需要整数输出时请降低增益或开启归一化。

**模型下载中断。** 下载支持多段断点续传，残留的 `.part` / `.part.sN` 文件会保留以便续传，在模型列表中重试即可。只使用官方源，每个文件在使用前都会做 SHA-256 校验。

**自定义模型导入被拒。** 确认 YAML 描述的是受支持的架构且与权重文件匹配。导入会先实例化模型校验，因此不兼容或写错的配置不会被复制进模型目录。

**更新或卸载后我的设置和模型去哪了？** 覆盖更新保留 `models\` 与 `torch.ini`；卸载会移除设置与模型，但有意保留 `logs\`。

## 工作原理

```text
输入音频 → libsndfile 解码（audioread 兜底）→ 重采样到模型采样率
        → Rust uvr_dsp：反射填充、分块推理、滚动重叠相加，
          可选循环时移与 TTA
        → PyTorch 模型前向 → 人声估计
        → 伴奏 = 原曲 − 人声
        → 输出策略（格式 / 位深 / 超峰浮点）→ *.part → 原子改名
```

- **Rust 核心**（`native/lib.rs`、`native/files.rs`，经 `uvr_lite/native.py` 绑定）：分块、反射填充、时移与 TTA、滚动重叠相加、人声相减、流式音轨混合与归一化、目录扫描、音轨配对、输出命名与批处理循环。
- **PyTorch** 只负责模型推理。分离通过 `Separator` 在队列中复用同一个已加载模型，多文件批处理不会逐个文件重新加载权重。
- **解码 / 编码**使用 `soundfile` + `soxr`，libsndfile 读不了的格式回退 `audioread`。合成全程不导入 PyTorch。
- **推理子集**：`msst/` 是 [ZFTurbo Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) 的只推理裁剪版，支持 BS-RoFormer、Mel-Band RoFormer 与 SCNet。界面使用 PySide6-Essentials，配合轻量词典式中英翻译层（`uvr_lite/ui/i18n.py`）。
- **模型权重**只来自官方源并做 SHA-256 校验。随包权重在适用处使用 fp16 瘦身的 safetensors（`scripts/strip_model.py`），体积减半，推理时自动转回 fp32。

仓库结构：

```text
uvr-lite/
├── uvr_lite/            # Python 包
│   ├── ui/              # PySide6 桌面界面（分离 / 合成 / 设置、i18n、主题、后台 Worker）
│   ├── configs/         # 模型 YAML 配置
│   ├── engine.py        # 分离执行层（会话复用）
│   ├── mix.py           # 流式音轨合成（纯 DSP，不导入 torch）
│   ├── stems.py         # 配对与输出命名
│   ├── audio_io.py      # 解码 / 重采样 / 扫描（不导入 torch）
│   ├── output_policy.py # 输出格式决策与超峰浮点回退
│   ├── models.py        # 5 档模型注册表（URL、SHA-256、体积、硬件提示）
│   ├── custom_models.py # 自定义模型校验与存储
│   ├── download.py      # 断点续传下载、SHA-256 校验、引擎安装 / 卸载
│   ├── updater.py       # GitHub Releases 覆盖更新
│   ├── native.py        # uvr_dsp 的 ctypes 绑定
│   ├── log.py           # 共享的轮转文件日志
│   └── __init__.py      # 版本号、torch_cpu/torch_cuda 路径切换、待卸载清理
├── native/              # Rust DSP 核心（lib.rs、files.rs）
├── msst/                # vendored 推理子集（ZFTurbo MSST，MIT）
├── installer/           # Inno Setup 脚本、代码复制器、向导弹图
├── scripts/             # build_native、verify_native、build_installer、make_icon、strip_model
├── docs/                # CONTEXT 术语表、ADR、截图
├── install.bat|sh       # 源码一键安装脚本
└── uvr-lite.pyw         # Windows 源码启动器
```

## 打包安装器

`python scripts/build_installer.py [--out dist] [--iscc <ISCC.exe>]` 构建离线 Windows 安装包。需要 Inno Setup 7 并能访问官方源：脚本会下载绿色 Python 运行时、CPU 版 PyTorch 与随包模型权重，组装 bundle，执行一致性校验，再编译出 `dist/uvr-lite-setup_v{版本}.exe`。依赖清单从 `pyproject.toml` 派生，版本号取自 `uvr_lite.__version__`。若要让应用内更新可用，请把安装包连同 `SHA256SUMS.txt` 一起上传到 GitHub Releases。

`python scripts/make_icon.py` 依据界面主题色重新生成应用图标与安装向导配图。`python scripts/verify_native.py` 是离线回归脚本，覆盖原生 DSP、配对、流式合成、取消、模型注册表、自定义模型与 Qt 控件。

## 致谢

本项目是独立仓库（非 fork），代码主体为自研 Rust 音频核心与 PySide6 界面 + 裁剪版 ZFTurbo MSST 推理子集，模型与 **Ultimate Vocal Remover** 生态同源。感谢：

- **[Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui)**（Anjok07/aufr33，MIT）—— 人声分离领域标杆项目，本项目的模型生态与设计理念均受其启发
- **[ZFTurbo / Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)**（MIT）—— `msst/` 推理子集（BS-RoFormer / Mel-Band RoFormer / SCNet）与 SCNet 权重来源
- **viperx / aufr33 / KimberleyJSN / unwa / Becruily / nomadkaraoke** —— 各 RoFormer 社区模型训练与维护者

按照 MIT 许可要求：使用上述模型的第三方项目须保留对 UVR 及其开发者的署名。

## 许可

自研代码采用 [MITNC-1.0](LICENSE)（MIT + NO CLAUDE License，除 Anthropic, PBC 外按 MIT 宽松条款授权）。`msst/` 来自 ZFTurbo Music-Source-Separation-Training（MIT），署名细节见 [msst/NOTICE.md](msst/NOTICE.md)。
