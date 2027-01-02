<div align="center">
  <h1>uvr-lite</h1>
  <p><strong>基于 Rust DSP 核心与 5 档梯度模型的中英双语人声分离与音轨合成桌面工具。</strong></p>
  <p>
    <a href="https://github.com/KeS1Ke/uvr-lite/releases/latest"><strong>下载 Windows 安装包</strong></a> ·
    <a href="GUIDE.zh-CN.md">完整指南</a> ·
    <a href="README.md">英文版</a> ·
    <strong>简体中文</strong>
  </p>
  <p><sub>v0.3.0 · Python 3.10+ &amp; Rust DSP · Windows / Linux / macOS · 仅图形界面 · <a href="LICENSE">MITNC-1.0</a></sub></p>
</div>

![人声分离界面](docs/images/desktop-separate.png)

| 音轨合成 | 设置与模型管理 |
| :---: | :---: |
| ![音轨合成界面](docs/images/desktop-mix.png) | ![设置与模型管理界面](docs/images/desktop-settings.png) |

在**分离**与**合成**页面间切换时会自动保留两边队列。顶部**设置**集中管理界面语言、托盘行为、日志入口、GitHub 覆盖更新策略（启动提醒 / 自动下载 / 关闭）、推理设备、CUDA 引擎按需安装与卸载、模型与硬件性能推荐矩阵、自定义模型导入，以及时移次数、批大小与 TTA。

## 5 档梯度模型

| 档位 | 模型 | 架构 | 体积 | 人声 SDR | 推荐硬件 | Windows 随包内置 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | SCNet Base | `scnet` | 42 MB | 10.25 dB | 任意 CPU · 4 GB+ 内存（CPU 友好） | 是（CPU 默认） |
| 2 | Mel-Band RoFormer Kim | `mel_band_roformer` | 913 MB | 11.01 dB | NVIDIA 4 GB+ 显存 | 按需下载 |
| 3 | BS-RoFormer Revive 2 | `bs_roformer` | 639 MB | 11.03 dB | NVIDIA 6 GB+ 显存 | 是（CUDA 默认） |
| 4 | BS-RoFormer Resurrection | `bs_roformer` | 205 MB | 11.34 dB | NVIDIA 8 GB+ 显存 | 按需下载 |
| 5 | Mel-Band RoFormer Becruily Deux | `mel_band_roformer` | 435 MB | 11.35 dB | NVIDIA 8 GB+ 显存 | 按需下载 |

Windows 安装包内置 1 档（`scnet_cpu`）、3 档（`bs_revive2`）及 CPU 版 PyTorch；其余档位和 CUDA 推理引擎（约 3.3 GB，来自 PyTorch 官方源）均可在应用内按需安装或卸载。完整下载地址与 SHA-256 见 [uvr_lite/models.py](uvr_lite/models.py)。

- **导入自定义模型**：在设置页导入本地权重（`.ckpt` / `.safetensors` / `.pth` / `.pt`）与配置（`.yaml` / `.yml`），支持 `bs_roformer`、`mel_band_roformer`、`bs_conformer`、`mel_band_conformer`、`scnet`。导入前自动校验并复制到 `models/custom/`，覆盖更新时自动保留，支持一键卸载。
- **GitHub 覆盖更新**：Windows 安装版支持检测 GitHub Releases 新版本、校验 SHA-256 并静默覆盖更新，仅替换 `app/`、`python/` 与 `torch_cpu/`，保留 `torch_cuda/`、`models/`（含自定义模型）、`logs/` 与 `torch.ini`。

## 分离与合成

- **分离**：拖入音频文件或文件夹，选择模型档位和输出目录即可开始。支持 **18 种输入格式**（WAV、FLAC、MP3、OGG、OPUS、AIFF、AIF、CAF、W64、RF64 由 `libsndfile` 原生解码；M4A、AAC、WMA、ALAC、APE、WV、WEBM、MP4 经 `audioread` + 系统解码器如 FFmpeg 兜底）与 **7 种输出格式**（`auto`、`flac`、`wav`、`mp3`、`ogg`、`opus`、`aiff`）。显存有限时将批大小设为 `1`；增加时移次数或开启 TTA 会成倍拉长耗时。
- **合成**：拖入同目录下配对的 `歌曲-vocals` 与 `歌曲-instrumental`（或 `歌曲-inst`），支持跨扩展名配对。1.0 增益且关闭归一化时精确求和；开启归一化目标峰值约 −1 dBFS，无损格式超峰 > 0 dBFS 时自动切 32-bit float WAV（`aiff` 切 32-bit float AIFF）。伴奏由原曲减去人声得到，整数编码会引入量化误差。
- **底层分工**：Rust（`native/lib.rs`、`native/files.rs`）负责分块、重叠相加、时移、TTA、流式音轨混合、目录扫描、配对与批处理；PyTorch 负责前向推理，PySide6 负责桌面界面；常用格式合成全程无需加载 PyTorch。

## 频谱效果演示

以下为 **MiMo TTS 合成人声 + 合成器伴奏** 混合音频的分离频谱对比（对数频谱，冷色低能量 → 暖色高能量）：

![混合原曲、提取人声与伴奏频谱对比](docs/images/demo-spectrograms.png)

- **中间（人声轨）**：平滑的谐波横纹随旋律起伏，歌声被完整提取。
- **右侧（伴奏轨）**：低频能量带与打击乐瞬态清晰保留。

## 源码运行

安装 **Python 3.10+**、**Rust 1.73+** 与对应平台链接器后，Windows 运行 `install.bat`，Linux / macOS 运行 `bash install.sh`（自动校验环境、建 `.venv`、编译 `uvr_dsp`、装依赖并拉取默认模型），随后启动 `.venv/Scripts/uvr-lite.exe` 或 `.venv/bin/uvr-lite`（Windows 下也可直接双击 `uvr-lite.pyw`）。

依赖就绪后可通过 `python scripts/build_native.py` 编译原生库、`python -m uvr_lite.ui` 启动、`python scripts/verify_native.py` 跑离线回归检查，详见[完整指南](GUIDE.zh-CN.md#源码运行)。

## 致谢与许可

本项目为独立仓库（非 fork），主体为自研 Rust 音频核心与 PySide6 界面，配合裁剪版 ZFTurbo MSST 推理子集与 **Ultimate Vocal Remover** 社区模型生态：

- **[Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui)**（Anjok07/aufr33，MIT）—— 人声分离标杆项目与生态灵感来源
- **[ZFTurbo / Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)**（MIT）—— `msst/` 推理子集与 SCNet 权重来源
- **viperx / aufr33 / KimberleyJSN / unwa / Becruily / nomadkaraoke** —— RoFormer 社区模型训练与维护者

自研代码采用 [MITNC-1.0](LICENSE)（除 Anthropic, PBC 外按 MIT 宽松条款授权）；`msst/` 遵循 MIT，署名细节见 [msst/NOTICE.md](msst/NOTICE.md)。
