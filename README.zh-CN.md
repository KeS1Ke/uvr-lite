# uvr-lite

[英文版](https://github.com/KeS1Ke/uvr-lite/blob/main/README.md) · **简体中文**

从歌曲中分离人声和伴奏，或调整两条音轨的音量后重新混音。支持批量处理和可选的 NVIDIA 显卡加速。

**[下载 Windows 安装包](https://github.com/KeS1Ke/uvr-lite/releases/latest/download/uvr-lite-setup.exe)** · [安装与使用指南](https://github.com/KeS1Ke/uvr-lite/blob/main/GUIDE.zh-CN.md)

## 分离一首歌

Windows 安装包包含模型和 CPU 推理引擎。打开应用，拖入歌曲，选择模型后点击 **开始分离**。

也可在 Windows 运行 `install.bat`，或在 Linux 和 macOS 运行 `bash install.sh`。激活虚拟环境后执行以下命令。

```bash
uvr-lite separate song.flac -o output
```

人声和伴奏会分别保存到 `output` 目录。

基于 [UVR](https://github.com/Anjok07/ultimatevocalremovergui) 生态和 [ZFTurbo 的分离模型代码](https://github.com/ZFTurbo/Music-Source-Separation-Training)。[第三方声明](https://github.com/KeS1Ke/uvr-lite/blob/main/msst/NOTICE.md) · [许可协议](https://github.com/KeS1Ke/uvr-lite/blob/main/LICENSE)
