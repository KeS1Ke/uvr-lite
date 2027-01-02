# uvr-lite

[英文版](https://github.com/KeS1Ke/uvr-lite/blob/main/README.md) · **简体中文**

从歌曲中分离人声和伴奏，或调整两条音轨的音量后重新混音。支持批量处理和可选的 NVIDIA 显卡加速。

**[下载 Windows 安装包](https://github.com/KeS1Ke/uvr-lite/releases/latest/download/uvr-lite-setup.exe)** · [安装与使用指南](https://github.com/KeS1Ke/uvr-lite/blob/main/GUIDE.zh-CN.md)

## 分离效果

[查看三轨频谱对比图](https://raw.githubusercontent.com/KeS1Ke/uvr-lite/main/docs/images/demo-spectrograms.png)

示例把合成人声和合成器伴奏混成一首歌，再分离为两条音轨。图中颜色越暖，表示该频段的能量越高。

| 位置 | 音轨 | 观察重点 |
| --- | --- | --- |
| 左侧 | 原始混音 | 人声与伴奏的频率分布叠在一起。 |
| 中间 | 人声 | 横向谐波随演唱旋律起伏。 |
| 右侧 | 伴奏 | 低频和打击乐的瞬态更清晰。 |

## Windows 桌面版

安装包内置模型和 CPU 推理引擎，安装后可离线分离。

1. 拖入歌曲或选择整个文件夹，选择模型并点击 **开始分离**。
2. 想调整人声和伴奏比例时，切换到 **音轨合成**，拖入输出文件夹，程序会按文件名配对。
3. 分别调整两条音轨的增益，选择输出格式和位深，再点击 **开始合成**。

使用 NVIDIA 显卡时，可在推理引擎面板下载 CUDA 引擎。切换引擎后需要重启应用。

## 命令行示例

在源码目录中，Windows 运行 `install.bat`，Linux 和 macOS 运行 `bash install.sh`。激活虚拟环境后，先分离一首歌，再把两条音轨合成。

```bash
uvr-lite separate song.flac -o output
uvr-lite mix output/song-vocals.flac output/song-instrumental.flac -o mixed
```

| 使用场景 | 参数或命令 |
| --- | --- |
| 在 CPU 上快速试听 | 分离时加 `--quality fast` |
| 显存不足 | 分离时加 `--batch-size 1` |
| 批量配对并合成 | `uvr-lite mix --batch output -o mixed` |

基于 [UVR](https://github.com/Anjok07/ultimatevocalremovergui) 生态和 [ZFTurbo 的分离模型代码](https://github.com/ZFTurbo/Music-Source-Separation-Training)。[第三方声明](https://github.com/KeS1Ke/uvr-lite/blob/main/msst/NOTICE.md) · [许可协议](https://github.com/KeS1Ke/uvr-lite/blob/main/LICENSE)
