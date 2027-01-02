<h1 align="center">uvr-lite</h1>

<p align="center">
  <strong>Bilingual desktop app for batch vocal separation and stem mixing.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.3.0-8A2BE2" alt="version 0.3.0" />
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-0078D6" alt="Windows, Linux, macOS" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-red" alt="MITNC-1.0" /></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#separate">Separate</a> · <a href="#models">Models</a> · <a href="#mix">Mix</a> · <a href="#run-from-source">Run from source</a> · <a href="#demo">Demo</a> · <a href="GUIDE.md">Full guide</a>
</p>

<p align="center"><a href="https://github.com/KeS1Ke/uvr-lite/releases/latest"><strong>Download for Windows</strong></a> · <a href="GUIDE.md">Read the full guide</a></p>

![Separate](docs/images/desktop-separate.png)

[Mix view](docs/images/desktop-mix.png) · [Settings view](docs/images/desktop-settings.png)

Bilingual desktop app for batch vocal separation and stem mixing, with a 5-tier model ladder (from CPU-viable fast separation to flagship RoFormer vocal models), optional install/uninstall for both models and the CUDA engine, custom model import, and built-in GitHub overlay updates. The current source provides a GUI only.

The Settings tab groups language, tray behavior, logs, GitHub overlay update policy (`notify` / `auto` / `off`), device selection, CUDA engine install/uninstall, hardware performance guide, built-in & custom model management, time shifts, batch size, and TTA. Switching tabs preserves both queues. For step-by-step instructions see the [full guide](GUIDE.md).

## Separate

Drop audio files or folders onto the Separate page, pick a model tier, and select an output folder.

- **Input formats (18)**: WAV, FLAC, MP3, OGG, OPUS, AIFF, AIF, CAF, W64, RF64 via `libsndfile`; M4A, AAC, WMA, ALAC, APE, WV, WEBM, MP4 via `audioread` (requires a system decoder such as FFmpeg).
- **Output formats (7)**: `auto` (FLAC, or 32-bit float WAV on peaks > 0 dBFS), `flac`, `wav`, `mp3`, `ogg`, `opus`, and `aiff` (32-bit float AIFF on peaks > 0 dBFS).
- Set batch size to `1` for limited VRAM. Extra time shifts and TTA increase inference time.

## Models

| Tier | Model | Arch | Size | Vocal SDR | Recommended Hardware | Bundled (Win) |
|---|---|---|---|---|---|---|
| 1 | SCNet Base | `scnet` | 42 MB | 10.25 dB | Any CPU · 4 GB+ RAM (CPU-viable) | Yes (default on CPU) |
| 2 | Mel-Band RoFormer Kim | `mel_band_roformer` | 913 MB | 11.01 dB | NVIDIA 4 GB+ VRAM | On demand |
| 3 | BS-RoFormer Revive 2 | `bs_roformer` | 639 MB | 11.03 dB | NVIDIA 6 GB+ VRAM | Yes (default on CUDA) |
| 4 | BS-RoFormer Resurrection | `bs_roformer` | 205 MB | 11.34 dB | NVIDIA 8 GB+ VRAM | On demand |
| 5 | Mel-Band RoFormer Becruily Deux | `mel_band_roformer` | 435 MB | 11.35 dB | NVIDIA 8 GB+ VRAM | On demand |

Windows installers bundle Tier 1 (`scnet_cpu`) and Tier 3 (`bs_revive2`) with CPU PyTorch. Other tiers and the CUDA inference engine (~3.3 GB from official PyTorch wheels) can be installed or uninstalled on demand inside the app (both on the Separate page and in Settings → Models & Hardware Guide). See [uvr_lite/models.py](uvr_lite/models.py) for exact URLs and SHA-256 checksums.

### Custom models & overlay updates

- **Custom models**: Import your own `.ckpt` / `.safetensors` / `.pth` / `.pt` checkpoint + `.yaml` / `.yml` config in Settings (`bs_roformer`, `mel_band_roformer`, `bs_conformer`, `mel_band_conformer`, `scnet`). Files are validated upfront and copied into `models/custom/`, surviving app updates and supporting clean removal.
- **GitHub overlay updates**: Inno-installed Windows builds can check GitHub Releases automatically (`notify` / `auto` / `off`), verify SHA-256, and apply silent overlay updates that refresh only `app/`, `python/`, and `torch_cpu/` while preserving `torch_cuda/`, `models/` (including custom models), `logs/`, and `torch.ini`.

## Mix

Drop matching `song-vocals` and `song-instrumental` (or `song-inst`) files from the same folder onto the Mix page. Extensions may differ. Unity gain with normalization disabled sums the stems directly. Subtracting vocals from the input gives the backing track; integer encoding adds quantization error. Normalization targets approximately −1 dBFS; lossless peaks over 0 dBFS automatically switch to 32-bit float WAV (or float AIFF for `aiff`).

Rust (`native/lib.rs`, `native/files.rs`) handles windowing, overlap-add, shifts, TTA, streaming stem mixing, scanning, pairing, and batch execution. PyTorch runs model inference and PySide6 drives the desktop interface. Mixing streams common formats without importing PyTorch.

## Run from source

Install Python 3.10+, Rust 1.73+, and a compatible linker. Run `install.bat` on Windows or `bash install.sh` on Linux/macOS. The installer checks Python and Rust upfront, creates `.venv`, compiles the Rust DSP library (`uvr_dsp`), installs desktop dependencies, and fetches the default CPU-ready model. Launch `.venv/Scripts/uvr-lite.exe` or `.venv/bin/uvr-lite`.

On Windows with `.venv` (or global dependencies) and `uvr_dsp.dll` built, you can also double-click `uvr-lite.pyw`. When dependencies are already installed, run `python scripts/build_native.py` and then `python -m uvr_lite.ui`. Rebuild after changing Rust. Run offline regression checks with `python scripts/verify_native.py`. Detailed steps and troubleshooting are in the [full guide](GUIDE.md#run-from-source).

## Demo

Separation of a **MiMo TTS singing voice + synth backing** mixture (log-frequency spectrograms, cold → warm colormap):

![demo](docs/images/demo-spectrograms.png)

- **Middle (vocals)**: smooth harmonic ridges following the melody — the singing voice is fully extracted
- **Right (instrumental)**: low-frequency energy band + percussive transients — the rhythm section is preserved

## Credits

This is an independent repository (not a fork): the code is our Rust audio core and PySide6 GUI plus a trimmed ZFTurbo MSST inference subset; the models share the **Ultimate Vocal Remover** ecosystem. Thanks to:

- **[Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui)** (Anjok07/aufr33, MIT) — the reference project in vocal separation; our model ecosystem and design are inspired by it
- **[ZFTurbo / Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)** (MIT) — source of the vendored `msst/` inference subset (BS-RoFormer, Mel-Band RoFormer, SCNet) and SCNet weights
- **viperx / aufr33 / KimberleyJSN / unwa / Becruily / nomadkaraoke** — trainers and maintainers of the RoFormer model weights

Per the MIT license: third-party projects using these models must credit UVR and its developers.

## License

Original code uses [MITNC-1.0](LICENSE) (MIT + NO CLAUDE License — MIT-style permissive terms for everyone except Anthropic, PBC). `msst/` comes from ZFTurbo Music-Source-Separation-Training (MIT). Attribution details are recorded in [msst/NOTICE.md](msst/NOTICE.md).
