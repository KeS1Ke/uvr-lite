<h1 align="center">uvr-lite</h1>

<p align="center">
  <strong>Separate vocals and backing tracks locally, then remix them at the levels you want.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-0974cc" alt="Windows" />
  <img src="https://img.shields.io/badge/CPU%20%C2%B7%20CUDA-268467" alt="CPU · CUDA" />
  <img src="https://img.shields.io/badge/FLAC%20%C2%B7%20WAV-664ab2" alt="FLAC · WAV" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/MITNC--1.0-555" alt="MITNC-1.0" /></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">Simplified Chinese</a>
</p>

<p align="center">
  <a href="#separate-and-remix">Separate and remix</a> · <a href="#desktop-app">Desktop app</a> · <a href="#command-line">Command line</a> · <a href="#faq">FAQ</a> · <a href="GUIDE.md">Guide</a>
</p>

<p align="center"><a href="https://github.com/KeS1Ke/uvr-lite/releases/latest/download/uvr-lite-setup.exe"><strong>Download for Windows</strong></a></p>

![Spectrograms of the source mix, isolated voice and backing track](docs/images/demo-spectrograms.png)

## Separate and remix

The panels show a synthetic mix, the isolated voice and the backing track. Follow the vocal harmonics in the middle panel and the bass and drum hits on the right.

For karaoke practice, play the backing track on its own. To keep a quiet guide vocal, lower the vocal gain and mix the pair again. Mixing scales and sums the tracks without rerunning the separation model.

### Pick a model

- **`bs_roformer_ep317`** estimates vocals. The app subtracts them from the mix to produce the instrumental.
- **`mel_band_karaoke`** targets lead vocals separately from backing vocals. Try it when you want to keep harmonies in the backing track.

## Desktop app

The Windows installer includes a model and CPU engine for offline separation. The interface is in Chinese. For NVIDIA acceleration, download the optional CUDA engine in the inference panel and restart after switching engines.

1. Drop in one song or select a folder, choose a model and start separation.
2. Listen to the two files in the output directory. Stop here if you only need the backing track.
3. Switch to mixing and drop in the output folder. The app pairs tracks by name and flags missing counterparts.
4. Adjust the two gains independently, select FLAC or WAV, choose a bit depth and optionally normalize peaks before mixing.

## Command line

From a source checkout, run `install.bat` on Windows or `bash install.sh` on Linux or macOS and activate the virtual environment. See the [installation guide](GUIDE.md).

Separate a song, then halve the vocal gain while leaving the instrumental unchanged.

```bash
uvr-lite separate song.flac -o output
uvr-lite mix output/song-vocals.flac output/song-instrumental.flac --vocal-gain 0.5 -o mixed
```

To mix several pairs, point the batch command at the folder containing both sets of stems.

```bash
uvr-lite mix --batch output -o mixed
```

## FAQ

<details>
<summary><strong>How can I preview a track before a longer run?</strong></summary>

Try `--quality fast` on CPU. For smoother transitions between chunks, `--quality high` increases overlap and takes longer. Use `--batch-size 1` if GPU memory is tight.

</details>

<details>
<summary><strong>Why did the app miss a pair?</strong></summary>

Keep a common base name, such as `song-vocals.flac` and `song-instrumental.flac`. The mixer aligns sample rates, channels and lengths.

</details>

---

Built on the [UVR](https://github.com/Anjok07/ultimatevocalremovergui) ecosystem and [ZFTurbo’s separation code](https://github.com/ZFTurbo/Music-Source-Separation-Training). [Third-party notices](https://github.com/KeS1Ke/uvr-lite/blob/main/msst/NOTICE.md) · [License](https://github.com/KeS1Ke/uvr-lite/blob/main/LICENSE)
