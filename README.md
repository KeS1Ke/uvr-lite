# uvr-lite

**English** · [Simplified Chinese](https://github.com/KeS1Ke/uvr-lite/blob/main/README.zh-CN.md)

Split songs into vocals and instrumentals, then adjust the levels and mix the tracks back together. Process one file or a batch on CPU or an NVIDIA GPU.

**[Download for Windows](https://github.com/KeS1Ke/uvr-lite/releases/latest/download/uvr-lite-setup.exe)** · [Installation and usage](https://github.com/KeS1Ke/uvr-lite/blob/main/GUIDE.md)

## Separation preview

![Spectrograms of the mix, vocals, and backing track](https://raw.githubusercontent.com/KeS1Ke/uvr-lite/main/docs/images/demo-spectrograms.png)

From left to right, the original mix, isolated vocals, and backing track. The middle panel shows harmonics following the melody. The right panel retains the bass and drum hits. This example uses a synthetic voice and synth accompaniment.

## Windows desktop app

The installer includes the model and CPU engine for offline use. The interface is in Chinese.

1. Drop in songs or choose a folder, select a model, and start separation.
2. To rebalance a song, switch to mixing mode and drop in the output folder. The app pairs tracks by filename.
3. Adjust the vocal and backing levels independently, choose a format and bit depth, and start mixing.

For NVIDIA acceleration, download the optional CUDA engine from the inference panel. Restart the app after switching engines.

## Command line

From a source checkout, run `install.bat` on Windows or `bash install.sh` on Linux or macOS. Activate the virtual environment, then separate and recombine a track.

```bash
uvr-lite separate song.flac -o output
uvr-lite mix output/song-vocals.flac output/song-instrumental.flac -o mixed
```

| Goal | Option or command |
| --- | --- |
| Preview quickly on CPU | Add `--quality fast` when separating |
| Reduce GPU memory use | Add `--batch-size 1` when separating |
| Pair and mix a folder of stems | `uvr-lite mix --batch output -o mixed` |

Built on the [UVR](https://github.com/Anjok07/ultimatevocalremovergui) ecosystem and [ZFTurbo’s separation code](https://github.com/ZFTurbo/Music-Source-Separation-Training). [Third-party notices](https://github.com/KeS1Ke/uvr-lite/blob/main/msst/NOTICE.md) · [License](https://github.com/KeS1Ke/uvr-lite/blob/main/LICENSE)
