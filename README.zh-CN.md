<h1 align="center">uvr-lite</h1>

<p align="center">
  <strong>批量分离人声与伴奏、配对音轨合成与独立增益调节的中英双语桌面工具。</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.3.0-8A2BE2" alt="版本 0.3.0" />
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-0078D6" alt="Windows、Linux、macOS" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-red" alt="MITNC-1.0" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#分离">分离</a> · <a href="#模型">模型</a> · <a href="#合成">合成</a> · <a href="#运行">运行</a> · <a href="#演示">演示</a> · <a href="GUIDE.zh-CN.md">完整指南</a>
</p>

<p align="center"><a href="https://github.com/KeS1Ke/uvr-lite/releases/latest"><strong>下载 Windows 安装包</strong></a> · <a href="GUIDE.zh-CN.md">阅读完整指南</a></p>

![人声分离](docs/images/desktop-separate.png)

[音轨合成预览](docs/images/desktop-mix.png) · [设置页预览](docs/images/desktop-settings.png)

中英双语桌面工具，支持批量分离人声与伴奏、音轨配对合成和独立增益调节；内置从 CPU 可用到专业旗舰的 5 档梯度模型，支持模型与 CUDA 推理引擎按需安装/卸载、设置页导入自定义模型以及 GitHub 覆盖更新。当前源码仅提供图形界面。

顶部「设置」集中管理界面语言、托盘行为、日志入口、GitHub 覆盖更新策略（启动提醒 / 自动下载 / 手动检查）、推理设备、CUDA 引擎安装与卸载、模型与硬件性能推荐矩阵、自定义模型导入，以及时移次数、批大小与 TTA。切换页面保留两边队列。分步操作与排障见[完整指南](GUIDE.zh-CN.md)。

## 分离

拖入音频文件或文件夹到分离页，选择模型档位和输出目录即可开始。

- **输入格式（18 种）**：WAV、FLAC、MP3、OGG、OPUS、AIFF、AIF、CAF、W64、RF64 由 `libsndfile` 原生解码；M4A、AAC、WMA、ALAC、APE、WV、WEBM、MP4 经 `audioread` 兜底（需系统解码器如 FFmpeg）。
- **输出格式（7 种）**：`auto`（默认 FLAC，超峰 > 0 dBFS 时自动切 32-bit float WAV）、`flac`、`wav`、`mp3`、`ogg`、`opus`、`aiff`（超峰时切 32-bit float AIFF）。
- 显存不足时将批大小设为 `1`。增加时移次数和开启 TTA 会成倍增加推理时间。

## 模型

| 档位 | 模型 | 架构 | 体积 | 人声 SDR | 推荐硬件 | Windows 随包内置 |
|---|---|---|---|---|---|---|
| 1 | SCNet Base | `scnet` | 42 MB | 10.25 dB | 任意 CPU · 4 GB+ 内存（CPU 友好） | 是（无 CUDA 默认） |
| 2 | Mel-Band RoFormer Kim | `mel_band_roformer` | 913 MB | 11.01 dB | NVIDIA 4 GB+ 显存 | 按需下载 |
| 3 | BS-RoFormer Revive 2 | `bs_roformer` | 639 MB | 11.03 dB | NVIDIA 6 GB+ 显存 | 是（有 CUDA 默认） |
| 4 | BS-RoFormer Resurrection | `bs_roformer` | 205 MB | 11.34 dB | NVIDIA 8 GB+ 显存 | 按需下载 |
| 5 | Mel-Band RoFormer Becruily Deux | `mel_band_roformer` | 435 MB | 11.35 dB | NVIDIA 8 GB+ 显存 | 按需下载 |

Windows 安装包默认内置 1 档（`scnet_cpu`）、3 档（`bs_revive2`）及 CPU 版 PyTorch；其余档位与 CUDA 推理引擎（约 3.3 GB，来自 PyTorch 官方源）均可在应用内（分离页和「设置 → 模型与硬件性能推荐 / 推理引擎」）按需安装或卸载释放空间。完整下载地址与 SHA-256 见 [uvr_lite/models.py](uvr_lite/models.py)。

### 自定义模型与覆盖更新

- **导入自定义模型**：在设置页导入本地权重（`.ckpt` / `.safetensors` / `.pth` / `.pt`）与配置（`.yaml` / `.yml`），支持 `bs_roformer`、`mel_band_roformer`、`bs_conformer`、`mel_band_conformer`、`scnet`。导入前自动校验配置与架构兼容性并复制到 `models/custom/`，覆盖更新时自动保留，也可一键卸载。
- **GitHub 覆盖更新**：Windows 安装版支持检测 GitHub Releases 新版本（启动提醒 / 自动下载 / 关闭自动检查）、校验 SHA-256 并静默覆盖更新；覆盖过程仅替换 `app/`、`python/` 与 `torch_cpu/`，完整保留已安装的 `torch_cuda/`、`models/`（含自定义模型）、`logs/` 与 `torch.ini`。

## 合成

切到合成页，拖入同目录下的 `歌曲-vocals` 与 `歌曲-instrumental`（或 `歌曲-inst`）音轨，支持跨扩展名配对。默认 1.0 增益且关闭归一化时直接精确求和。伴奏由原曲减去人声得到，整数编码会产生量化误差。开启归一化后目标峰值约为 −1 dBFS；无损格式超峰时自动切 32-bit float WAV（`aiff` 切 32-bit float AIFF）防止削波。

Rust（`native/lib.rs`、`native/files.rs`）负责分块、重叠相加、时移与 TTA、流式音轨混合、目录扫描、配对和批处理；PyTorch 负责模型前向；PySide6 负责桌面界面。常用格式按块流式混合，合成全程无需加载 PyTorch。

## 运行

源码开发需要 Python 3.10+、Rust 1.73+ 及对应平台的链接器。Windows 运行 `install.bat`，Linux / macOS 运行 `bash install.sh`。安装脚本会在建环境前先校验 Python 与 Rust 版本，再创建 `.venv`、编译 Rust 动态库（`uvr_dsp`）、安装桌面依赖并下载默认模型。之后启动 `.venv/Scripts/uvr-lite.exe` 或 `.venv/bin/uvr-lite`。

在 Windows 下完成依赖配置并编译 Rust 库后，可直接双击 `uvr-lite.pyw`（存在 `.venv` 时自动切入 `.venv\Scripts\pythonw.exe`）。已有依赖时，先运行 `python scripts/build_native.py` 编译，再用 `python -m uvr_lite.ui` 启动。修改 Rust 代码后需重新编译。离线回归检查运行 `python scripts/verify_native.py`。详细步骤与排障见[完整指南](GUIDE.zh-CN.md#源码运行)。

## 演示

下图为一段 **MiMo TTS 合成人声 + 合成器伴奏** 混合音频的分离效果（对数频谱，冷色低能量 → 暖色高能量）：

![demo](docs/images/demo-spectrograms.png)

- **中间（人声轨）**：平滑的谐波横纹随旋律起伏 —— 歌声被完整提取
- **右侧（伴奏轨）**：低频能量带 + 打击乐瞬态 —— 节奏部分被完整保留

![分离与合成流程示意](docs/separation-zh.svg)

## 致谢（Reference）

本项目是独立仓库（非 fork），代码主体为自研 Rust 音频核心与 PySide6 界面 + 裁剪版 ZFTurbo MSST 推理子集，模型与 **Ultimate Vocal Remover** 生态同源。感谢：

- **[Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui)**（Anjok07/aufr33，MIT）—— 人声分离领域标杆项目，本项目的模型生态与设计理念均受其启发
- **[ZFTurbo / Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)**（MIT）—— `msst/` 推理子集（BS-RoFormer / Mel-Band RoFormer / SCNet）与 SCNet 权重来源
- **viperx / aufr33 / KimberleyJSN / unwa / Becruily / nomadkaraoke** —— 各 RoFormer 社区模型训练与维护者

按照 MIT 许可要求：使用上述模型的第三方项目须保留对 UVR 及其开发者的署名。

## 许可

自研代码采用 [MITNC-1.0](LICENSE)（MIT + NO CLAUDE License，除 Anthropic, PBC 外按 MIT 宽松条款授权）。`msst/` 来自 ZFTurbo Music-Source-Separation-Training（MIT），署名细节见 [msst/NOTICE.md](msst/NOTICE.md)。
