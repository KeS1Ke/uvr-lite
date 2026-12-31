[返回首页](README.zh-CN.md)

# uvr-lite

[英文版](GUIDE.md) | **简体中文**

![版本](https://img.shields.io/badge/%E7%89%88%E6%9C%AC-0.1.9-8A2BE2)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
[![许可协议 MITNC-1.0](https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF-MITNC--1.0-red)](LICENSE)
![平台](https://img.shields.io/badge/%E5%B9%B3%E5%8F%B0-Windows%20%7C%20Linux%20%7C%20macOS-0078D6)
![推理引擎](https://img.shields.io/badge/%E6%8E%A8%E7%90%86%E5%BC%95%E6%93%8E-PyTorch%20CPU%20%2F%20CUDA-orange)
![下载量](https://img.shields.io/github/downloads/KeS1Ke/uvr-lite/total?label=%E4%B8%8B%E8%BD%BD%E9%87%8F)

**轻量级人声 / 伴奏分离与合成工具** —— 一个模型文件（约 320 MB），一键安装，输出两个无损音轨，也能把两轨一键合回整曲。同时提供 **中文桌面界面（Windows）** 与 **命令行**。

```bash
uvr-lite separate 歌曲.flac -o output
# → output/歌曲-vocals.flac        （人声轨）
# → output/歌曲-instrumental.flac  （伴奏轨，= 原曲 − 人声，数学无损）

uvr-lite mix output/歌曲-vocals.flac output/歌曲-instrumental.flac -o mixed
# → mixed/歌曲-mix.flac            （合回整曲，分离的逆运算）
```

## 演示

下图为一段 **MiMo TTS 合成人声 + 合成器伴奏** 混合音频的分离效果（对数频谱，冷色低能量 → 暖色高能量）：

![原始混音、人声与伴奏的频谱对比](docs/images/demo-spectrograms.png)

- **中间（人声轨）**：平滑的谐波横纹随旋律起伏 —— 歌声被完整提取
- **右侧（伴奏轨）**：低频能量带 + 打击乐瞬态 —— 节奏部分被完整保留

## 特性

- **一键部署**：`install.bat`（Windows）/ `install.sh`（Linux/macOS）自动完成 venv + 依赖 + torch（CPU/CUDA 自动分流）+ 模型下载（SHA256 校验）+ 冒烟测试
- **主力模型**：BS-RoFormer ep317（viperx 训练，SDR ≈ 10.9–12.9 dB），RTX 4060 上整曲（约 3 分钟）约 **51 秒**
- **双格式输出**：FLAC（16/24 bit）或 WAV。输入会被重采样到模型采样率（这两套配置都是 44100 Hz）再写出
- **音轨合成**：分离后的人声＋伴奏一键合回整曲（分离的逆运算）；默认精确求和（同源分离结果可还原原曲），人声/伴奏增益可调，可峰值归一化；CLI 与桌面界面均支持
- **无训练代码**：仅推理，仓库源码约 1 MB
- 可选多模型：`mel_band_karaoke`（Mel-Band RoFormer Karaoke，aufr33 & viperx 训练）

## 桌面界面（Windows，推荐非专业用户）

**下载**（只需一个安装包，人人适用）：
- [uvr-lite-setup.exe](https://github.com/KeS1Ke/uvr-lite/releases/latest/download/uvr-lite-setup.exe) —— **约 283 MB**，内置 CPU 版 torch（64 位 Windows 10 及以上）

基础包**离线自包含**——Python、CPU 版 PyTorch、fp16 瘦身模型（320 MB，比原版 639 MB 小一半；639 MB 取自上游说明，本仓库未独立核实）全部内置，安装过程无需联网。**CUDA 引擎**（NVIDIA 显卡 GPU 加速）为可选组件，按需联网下载（半在线模式，与 UVR 官方同策略）：

1. **双击安装**，选择安装位置（默认：你的用户目录）——所有文件装进一个文件夹，不会散落
2. **可选**：有 NVIDIA 显卡的话勾选「**下载 CUDA 推理引擎**」（下载约 3.3 GB，磁盘占用约 4.7 GB）——安装中联网下载，带进度页 + SHA256 校验；不勾选也完全不影响使用，以后随时可补装
3. **完成**——桌面与开始菜单出现 **♪ 快捷方式**，双击即可打开界面
4. 把歌曲拖进窗口（或选择文件夹），选好模型，点「**开始分离**」——实时进度 + 预计剩余时间；处理完的文件打 **✓**，无法识别的格式在开始前就被标 **✗** 并跳过

小贴士：

- **音轨合成**：底部「**功能**」下拉框可在「人声/伴奏分离」与「音轨合成（人声＋伴奏）」之间切换。合成页把音轨拖进窗口（或选择文件夹）即自动配对，列表显示 **✓** 已配对 / **✗** 缺少另一半；可调人声/伴奏音量、输出格式/位深与峰值归一化，点「**开始合成**」即可。合成不加载模型（纯 DSP，秒级完成）
- **推理引擎**：界面里可选 **自动 / CPU / CUDA**（自动模式：有独立显卡用 CUDA 引擎，否则 CPU 版）；切换后重启 uvr-lite 生效
- **最小化到系统托盘**（可选，默认关闭）：勾选后，最小化会收到通知区域，而不是留在任务栏。点窗口关闭仍然退出。托盘菜单可以重新显示主窗口，或退出程序。
- **暂时没有独立显卡？** 界面「**推理引擎**」区有「**下载 CUDA 引擎**」按钮（断点续传 + 多镜像回退），或在命令行运行 `uvr-lite install-cuda`——想什么时候装都行，无需重装
- **升级**：重新运行安装程序即可——原地覆盖更新，保留你的设置
- **卸载**：控制面板 → 程序和功能 → uvr-lite，或开始菜单「卸载 uvr-lite」，或安装目录里的 `unins000.exe`。会删除快捷方式、注册表与安装目录；安装目录中的 logs 卸载时保留
- 界面为中文（面向亲友设计的）；命令行用法见下文，供高级用户使用

## 快速开始

### 一键安装

**Windows**

```bat
install.bat
```

**Linux / macOS**

```bash
bash install.sh
```

脚本自动完成：创建虚拟环境 `.venv` → 检测 NVIDIA 显卡（有卡装 CUDA 版 torch / 无卡装 CPU 版）→ 安装依赖 → 下载模型权重（约 320 MB，fp16 瘦身版，SHA256 校验）→ （GPU 环境）冒烟测试。

### 手动安装

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate.bat（PowerShell: .venv\Scripts\Activate.ps1）
pip install -e ".[ui]"                               # [ui] = 图形界面依赖（PySide6）；只要命令行可去掉
uvr-lite download                                    # 下载模型（约 320 MB）
uvr-lite ui                                          # 启动桌面界面
```

## 用法

> **每次使用前**先激活虚拟环境（安装脚本里的激活不跨终端生效）。请按你的 shell 选择命令：
>
> **pwsh（PowerShell 7+）**（Windows）— 打开：Win+R 输入 `pwsh` 或开始菜单「PowerShell 7」；未安装先 `winget install Microsoft.PowerShell`
> ```powershell
> .venv\Scripts\Activate.ps1
> # 若被执行策略拦截，在该终端里运行一次：Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```
>
> **powershell（Windows PowerShell 5.1，系统自带）**（Windows）— 打开：Win+R 输入 `powershell` 或开始菜单「Windows PowerShell」
> ```powershell
> .venv\Scripts\Activate.ps1
> # 若被执行策略拦截，在该终端里运行一次：Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```
>
> 两种终端**共用同一个 `Activate.ps1` 与同一个 `.venv`**，仅入口命令不同（`pwsh` / `powershell`），可随意混用；执行策略按终端**分开记忆**，被哪个拦截就在哪个里设置一次。激活后先验证：`uvr-lite --version`。
>
> **cmd**（Windows）
> ```bat
> .venv\Scripts\activate.bat
> ```
>
> **bash**（Linux / macOS）
> ```bash
> source .venv/bin/activate
> ```
>
> 或直接调用完整路径：`.venv/bin/uvr-lite`（Windows: `.venv\Scripts\uvr-lite.exe`）。

```bash
# 单文件
uvr-lite separate song.mp3 -o output

# 多文件 / 指定格式与位深
uvr-lite separate a.flac b.wav -o out --format flac --pcm 24

# 其他模型（备选）
uvr-lite separate song.flac -m mel_band_karaoke

# 低显存 GPU：调小批大小防 OOM
uvr-lite separate song.flac --batch-size 1

# 质量档：fast / standard / high = 重叠 1 / 2 / 4。
# CPU 建议 fast，要更干净用 high。不要和 --num-overlap 一起用。
uvr-lite separate song.flac --quality fast

# 音轨合成：人声＋伴奏合回整曲（默认精确求和）
uvr-lite mix output/song-vocals.flac output/song-instrumental.flac -o mixed

# 批量合成：扫描文件夹自动配对（*-vocals + *-instrumental）
uvr-lite mix --batch output -o mixed

# 查看模型状态 / 强制重下
uvr-lite models
uvr-lite download --force

# 安装 CUDA 引擎（GPU 加速，约 3.3 GB，断点续传）
uvr-lite install-cuda
```

| 参数 | 说明 |
|---|---|
| `-m, --model` | `bs_roformer_ep317`（默认）/ `mel_band_karaoke` |
| `--format` | `auto`（按峰值自动选 flac/wav，默认）/ `flac` / `wav` |
| `--pcm` | FLAC 位深 `16` / `24`（默认） |
| `--device` | `auto`（默认）/ `cpu` / `cuda` / `mps` |
| `--bigshifts N` | 圆形时移平均次数，>1 提升质量、线性增耗时（默认 1） |
| `--batch-size N` | 推理批大小（默认取模型配置）；低显存 GPU 可设 `1` 防 OOM |
| `--quality` | `fast` / `standard` / `high`（重叠 1 / 2 / 4）。CPU 建议 fast，要更干净用 high。默认档是 standard（重叠 2）。与 `--num-overlap` 不能同时使用 |
| `--num-overlap N` | 显式重叠数。与 `--quality` 都不传时用模型配置（ep317 为 2；karaoke 配置自身的 overlap 是 4）。传入 `--quality`，或界面上的质量档，会显式覆盖该配置 |
| `--tta` | 测试时增强（极性/声道反转平均，3 倍耗时，默认关） |

`bs_roformer_ep317` 已是本应用的人声模型。`mel_band_karaoke` 分离的是主唱与和声，不是更纯的人声/伴奏分离。重叠越大接缝越干净：fast（重叠 1）适合 CPU，standard（重叠 2）是默认档，high（重叠 4）更干净、耗时约为标准的两倍。karaoke 模型配置自身的 overlap 是 4，但界面质量档（或 `--quality`）会显式覆盖它。

`mix` 子命令参数：

| 参数 | 说明 |
|---|---|
| `--out, -o` | 输出目录（默认 `./output`） |
| `--batch DIR` | 扫描文件夹，按命名自动配对批量合成 |
| `--format` | `auto`（按峰值自动选 flac/wav，默认）/ `flac` / `wav` |
| `--pcm` | 输出位深 `16` / `24`（默认） |
| `--vocal-gain` | 人声音量倍率（默认 `1.0`） |
| `--inst-gain` | 伴奏音量倍率（默认 `1.0`） |
| `--normalize` | 峰值归一到 -1 dBFS（防止叠加爆音；默认保持精确求和） |

配对按文件名后缀识别（大小写不敏感）：人声 `-vocals` / `_vocals`，伴奏 `-instrumental` / `_instrumental` / `-inst` / `_inst`；扩展名可不同。

重复分离时，两条音轨共用编号，如 `歌曲-2-vocals.flac` 与 `歌曲-2-instrumental.flac`；
旧版 `歌曲-vocals-2.flac` 也可自动配对。分离与合成的输出峰值超过 0 dBFS 时，
统一改为 32 位浮点 WAV（即使指定 FLAC），保留整数 PCM 无法表示的采样值。

**注意事项**

- **mp3 输入**需 libsndfile ≥ 1.1（Windows 自带；Linux 装 `libsndfile1` 或升级 `soundfile` 包）
- **CPU 推理**约 6 倍实时（3 分钟歌曲 ≈ 17 分钟）——建议使用 GPU
- **磁盘占用**：CPU 包安装后约 1.2 GB；追加 CUDA 引擎后约 +4.7 GB
- **模型校验缓存**：SHA256 校验后写入 `*.verified` 标记；预期哈希、文件大小和修改时间均未变化时跳过整文件哈希，文件变化后重新校验
- **CUDA 引擎的 Python 版本**：内置 wheel 只有 `cp312/win_amd64` 一款，因此 `install-cuda`（及界面里的下载按钮）要求 **64 位 Windows + Python 3.12**——官方安装包内置的正是这个版本。其他 Python 版本会在下载前就被拦下并给出说明，不会白下 3.3 GB 装不上；CPU 引擎不受影响。想在别的环境用显卡加速，从 PyPI 装 CUDA 版 torch 即可：`pip install torch --index-url https://download.pytorch.org/whl/cu128`

## 工作原理

```
输入音频 → soundfile+soxr 解码（m4a 兜底 audioread）→ 重采样到模型采样率（这两套配置都是 44100 Hz）→ （可选归一化）
       → BigShifts 圆形时移平均 → BS-RoFormer 前向（vocals 掩码）
       → instrumental = 原混合 − vocals（数学无损）
       → soundfile 写 FLAC/WAV
```

**音轨合成**（`mix`，分离的逆运算）：

```
人声 + 伴奏 → soundfile+soxr 解码 → 按较高采样率重采样 → 补声道 / 补长度
           → 增益求和 → （可选峰值归一化）→ soundfile 写出 {stem}-mix.flac|wav
```

- **精确求和**：同源分离结果默认精确相加（instrumental = 原混合 − vocals），不归一化即可还原原曲；采样率取两者较高值，单声道自动复制，长度按最长补零/截断
- **引擎**：`msst/` 为 [ZFTurbo Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) 的**推理最小子集**（裁剪训练/验证/集成/GUI，仅保留 RoFormer 家族推理路径）
- **模型**：默认模型托管于本仓库 [GitHub 发布页](https://github.com/KeS1Ke/uvr-lite/releases/tag/models)，为 **fp16 瘦身 safetensors** 文件（320 MB；`scripts/strip_model.py` 由原版转换——体积减半、无 pickle 载入面，加载时透明转回 fp32 推理）。SHA256 完整性校验，不入 git；下载器内建多段并发与重试
- **批量处理复用会话**：多文件队列共用一个已加载模型（`Separator` 会话），不再逐文件重载 320MB（fp16 瘦身版）权重
- **代码结构**

```
uvr-lite/
├── uvr_lite/          # CLI 包：separate / mix / download / models 命令
│   ├── engine.py      #   分离引擎（bigshifts 平均、instrumental 数学无损）
│   ├── mix.py         #   合成引擎（人声＋伴奏求和，分离的逆运算）
│   ├── stems.py       #   音轨配对（*-vocals / *-instrumental 自动成对）
│   ├── audio_io.py    #   解码/重采样/扫描（合成与 CLI 共用，不依赖 torch）
│   ├── errors.py      #   共享取消异常
│   ├── models.py      #   模型注册表（URL + SHA256）
│   ├── download.py    #   流式下载 + 完整性校验 + CUDA 引擎安装
│   ├── configs/       #   模型配置 yaml
│   └── ui/            #   桌面界面（PySide6）
├── msst/              # vendored 推理引擎（ZFTurbo MSST 裁剪子集，MIT）
├── install.bat|sh     # 一键安装脚本
└── scripts/           # 可选配套：analyze（DSP 分析）/ compose（算法作曲）/ render_spectro（频谱图）
```

### 可选配套脚本

`scripts/` 下提供三个纯 numpy 工具（独立于分离核心，仅 numpy/Pillow 依赖）：

- `scripts/analyze.py`：DSP 原曲分析（BPM/调性/和弦/结构/音色统计），输出 Markdown 报告
- `scripts/compose.py`：算法作曲引擎（可复现的旋律 + 编曲合成）
- `scripts/render_spectro.py`：对数频谱图渲染（PNG，本仓库演示图即由此生成）

## 致谢

本项目是独立仓库，代码主体为自研 CLI 封装 + ZFTurbo MSST 推理子集，模型与 **Ultimate Vocal Remover** 生态同源。感谢：

- **[Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui)**（Anjok07/aufr33，MIT）—— 人声分离领域标杆项目，本项目的模型生态与设计理念均受其启发
- **[ZFTurbo / Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)**（MIT）—— 推理引擎与模型训练框架来源，`msst/` 目录为其裁剪子集
- **viperx / aufr33** —— BS-RoFormer 与 Mel-Band RoFormer 模型训练者
- **[TRvlvr/model_repo](https://github.com/TRvlvr/model_repo)** —— 模型权重托管仓库

按照 MIT 许可要求：使用上述模型的第三方项目须保留对 UVR 及其开发者的署名。

## 许可

自研代码采用 [MITNC-1.0](LICENSE)（MIT + NO CLAUDE 许可，除 Anthropic, PBC 外按 MIT 宽松条款授权）。`msst/` 来自 ZFTurbo Music-Source-Separation-Training（MIT），部分文件未保留上游版权头，署名见 [msst/NOTICE.md](msst/NOTICE.md)。
