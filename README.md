# uvr-lite

**English** · [Simplified Chinese](https://github.com/KeS1Ke/uvr-lite/blob/main/README.zh-CN.md)

Split songs into vocals and instrumentals, then adjust the levels and mix the tracks back together. Process one file or a batch on CPU or an NVIDIA GPU.

**[Download for Windows](https://github.com/KeS1Ke/uvr-lite/releases/latest/download/uvr-lite-setup.exe)** · [Installation and usage](https://github.com/KeS1Ke/uvr-lite/blob/main/GUIDE.md)

## Separate a song

The Windows installer includes the model and CPU engine. In the Chinese desktop app, drop in a song, choose a model, and start separation.

For the CLI, run `install.bat` on Windows or `bash install.sh` on Linux or macOS. Activate the virtual environment and run the following command.

```bash
uvr-lite separate song.flac -o output
```

Find both tracks in `output`.

Built on the [UVR](https://github.com/Anjok07/ultimatevocalremovergui) ecosystem and [ZFTurbo’s separation code](https://github.com/ZFTurbo/Music-Source-Separation-Training). [Third-party notices](https://github.com/KeS1Ke/uvr-lite/blob/main/msst/NOTICE.md) · [License](https://github.com/KeS1Ke/uvr-lite/blob/main/LICENSE)
