<h1 align="center">uvr-lite</h1>

<p align="center">
  <strong>在本机拆分人声和伴奏，调整两轨音量，再合成自己的版本。</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-0974cc" alt="Windows" />
  <img src="https://img.shields.io/badge/CPU%20%C2%B7%20CUDA-268467" alt="CPU · CUDA" />
  <img src="https://img.shields.io/badge/FLAC%20%C2%B7%20WAV-664ab2" alt="FLAC · WAV" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/MITNC--1.0-555" alt="MITNC-1.0" /></a>
</p>

<p align="center">
  <a href="README.md">英文版</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#分离与合成">分离与合成</a> · <a href="#桌面版">桌面版</a> · <a href="#命令行">命令行</a> · <a href="#常见问题">常见问题</a> · <a href="GUIDE.zh-CN.md">完整指南</a>
</p>

<p align="center"><a href="https://github.com/KeS1Ke/uvr-lite/releases/latest/download/uvr-lite-setup.exe"><strong>下载 Windows 安装包</strong></a></p>

![分离与合成流程示意](docs/separation-zh.svg)

## 分离与合成

想跟着伴奏练歌，可以先把人声分出来，单独播放伴奏。还需要原唱带着唱时，把人声音量调低后再合成。第二步只对两条音轨做增益调整和相加，无需重新运行分离模型。

[查看原始混音、人声与伴奏的频谱对比](docs/images/demo-spectrograms.png)。示例使用合成人声和合成器伴奏。中间一幅能看到随旋律起伏的谐波，右侧保留了低频和鼓点。

### 选哪个模型

- **`bs_roformer_ep317`** 适合把歌曲拆成人声和伴奏。模型先估计人声，程序再从混音中减去人声得到伴奏。
- **`mel_band_karaoke`** 用于区分主唱和和声。需要保留和声时可试用这个模型。

## 桌面版

Windows 安装包内置模型和 CPU 引擎，安装后可离线分离。使用 NVIDIA 显卡时，可以在推理引擎面板下载 CUDA 引擎，切换后重启应用。

1. 拖入一首歌或选择整个文件夹，选好模型后点击 **开始分离**。
2. 打开输出目录，先试听人声和伴奏。只需要伴奏时可以在这里结束。
3. 切换到 **音轨合成**，拖入输出文件夹。程序按文件名配对，请检查是否有缺少另一轨的条目。
4. 分别调整增益，选择 FLAC 或 WAV、位深和是否进行峰值归一化，点击 **开始合成**。

## 命令行

从源码目录运行 Windows 的 `install.bat` 或 Linux、macOS 的 `bash install.sh`，然后激活虚拟环境。完整步骤见[安装指南](GUIDE.zh-CN.md)。

先分离一首歌，再把人声增益降至原来的一半，伴奏保持不变。

```bash
uvr-lite separate song.flac -o output
uvr-lite mix output/song-vocals.flac output/song-instrumental.flac --vocal-gain 0.5 -o mixed
```

批量合成时，指向包含两类音轨的文件夹。

```bash
uvr-lite mix --batch output -o mixed
```

## 常见问题

<details>
<summary><strong>怎样先快速试听，再提高质量？</strong></summary>

在 CPU 上试听时加 `--quality fast`。需要平滑片段衔接时可改用 `--quality high`，它会增加片段重叠，也会延长处理时间。显存不足时先试 `--batch-size 1`。

</details>

<details>
<summary><strong>为什么两条音轨没有自动配对？</strong></summary>

保留相同的文件名前缀，例如 `song-vocals.flac` 和 `song-instrumental.flac`。合成时会对齐采样率、声道和长度。

</details>

---

基于 [UVR](https://github.com/Anjok07/ultimatevocalremovergui) 生态和 [ZFTurbo 的分离模型代码](https://github.com/ZFTurbo/Music-Source-Separation-Training)。[第三方声明](https://github.com/KeS1Ke/uvr-lite/blob/main/msst/NOTICE.md) · [许可协议](https://github.com/KeS1Ke/uvr-lite/blob/main/LICENSE)
