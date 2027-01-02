<div align="center">
  <h1>uvr-lite</h1>
  <p><strong>Bilingual desktop app for batch vocal separation and stem mixing—built on a Rust DSP core and a 5-tier model ladder.</strong></p>
  <p>
    <a href="https://github.com/KeS1Ke/uvr-lite/releases/latest"><strong>Download for Windows</strong></a> ·
    <a href="GUIDE.md">Full guide</a> ·
    <strong>English</strong> ·
    <a href="README.zh-CN.md">Simplified Chinese</a>
  </p>
  <p><sub>v0.3.0 · Python 3.10+ &amp; Rust DSP · Windows / Linux / macOS · GUI only · <a href="LICENSE">MITNC-1.0</a></sub></p>
</div>

![Separate view](docs/images/desktop-separate.png)

| Stem Mixing | Settings & Model Manager |
| :---: | :---: |
| ![Mix view](docs/images/desktop-mix.png) | ![Settings view](docs/images/desktop-settings.png) |

Switching between **Separate** and **Mix** preserves both queues. **Settings** centralizes language, tray behavior, logs, GitHub overlay update policy (`notify` / `auto` / `off`), device selection, on-demand CUDA engine install/uninstall, hardware performance guide, built-in and custom model management, time shifts, batch size, and TTA.

## 5-tier model ladder

| Tier | Model | Arch | Size | Vocal SDR | Recommended Hardware | Bundled (Win) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | SCNet Base | `scnet` | 42 MB | 10.25 dB | Any CPU · 4 GB+ RAM (CPU-viable) | Yes (CPU default) |
| 2 | Mel-Band RoFormer Kim | `mel_band_roformer` | 913 MB | 11.01 dB | NVIDIA 4 GB+ VRAM | On demand |
| 3 | BS-RoFormer Revive 2 | `bs_roformer` | 639 MB | 11.03 dB | NVIDIA 6 GB+ VRAM | Yes (CUDA default) |
| 4 | BS-RoFormer Resurrection | `bs_roformer` | 205 MB | 11.34 dB | NVIDIA 8 GB+ VRAM | On demand |
| 5 | Mel-Band RoFormer Becruily Deux | `mel_band_roformer` | 435 MB | 11.35 dB | NVIDIA 8 GB+ VRAM | On demand |

Windows installers bundle Tier 1 (`scnet_cpu`) and Tier 3 (`bs_revive2`) with CPU PyTorch. Other tiers and the CUDA inference engine (~3.3 GB from official PyTorch wheels) can be installed or removed on demand inside the app. Exact URLs and SHA-256 checksums live in [uvr_lite/models.py](uvr_lite/models.py).

- **Custom models**: Import local `.ckpt` / `.safetensors` / `.pth` / `.pt` checkpoints with `.yaml` / `.yml` configs in Settings (`bs_roformer`, `mel_band_roformer`, `bs_conformer`, `mel_band_conformer`, `scnet`). Files are validated upfront, copied into `models/custom/`, preserved across updates, and removable in one click.
- **GitHub overlay updates**: Inno-installed Windows builds can verify SHA-256 and apply silent overlay updates that refresh only `app/`, `python/`, and `torch_cpu/` while keeping `torch_cuda/`, `models/` (including custom models), `logs/`, and `torch.ini`.

## Separate & mix

- **Separate**: Drop audio files or folders, choose a model tier, and pick an output directory. Supports **18 input formats** (`WAV`, `FLAC`, `MP3`, `OGG`, `OPUS`, `AIFF`, `AIF`, `CAF`, `W64`, `RF64` via `libsndfile`; `M4A`, `AAC`, `WMA`, `ALAC`, `APE`, `WV`, `WEBM`, `MP4` via `audioread` + system decoder such as FFmpeg) and **7 output formats** (`auto`, `flac`, `wav`, `mp3`, `ogg`, `opus`, `aiff`). Set batch size to `1` on limited VRAM; extra time shifts and TTA multiply inference time.
- **Mix**: Drop matching `song-vocals` and `song-instrumental` (or `song-inst`) stems from the same folder (extensions may differ). Unity gain without normalization sums stems directly; normalization targets approximately −1 dBFS, and lossless peaks above 0 dBFS automatically switch to 32-bit float WAV (or 32-bit float AIFF for `aiff`). Subtracting vocals from the input yields the backing track (integer encoding introduces quantization error).
- **Under the hood**: Rust (`native/lib.rs`, `native/files.rs`) handles windowing, overlap-add, shifts, TTA, streaming stem mixing, scanning, pairing, and batch execution; PyTorch runs inference and PySide6 drives the GUI. Common-format mixing streams directly without importing PyTorch.

## Spectrogram demo

Separation of a **MiMo TTS singing voice + synth backing** mixture (log-frequency spectrograms, cold → warm colormap):

![Spectrogram comparison of mixture, extracted vocals, and instrumental](docs/images/demo-spectrograms.png)

- **Middle (vocals)**: smooth harmonic ridges tracking the melody with the singing voice isolated.
- **Right (instrumental)**: low-frequency bass energy and percussive transients preserved cleanly.

## Run from source

Install **Python 3.10+**, **Rust 1.73+**, and a compatible linker, then run `install.bat` (Windows) or `bash install.sh` (Linux/macOS). The script verifies toolchains, creates `.venv`, compiles `uvr_dsp`, installs GUI dependencies, and fetches the default CPU model. Launch `.venv/Scripts/uvr-lite.exe` or `.venv/bin/uvr-lite` (on Windows, you can also double-click `uvr-lite.pyw`).

With dependencies already installed, build native code with `python scripts/build_native.py`, start with `python -m uvr_lite.ui`, and run offline checks with `python scripts/verify_native.py`. Full details are in [GUIDE.md](GUIDE.md#run-from-source).

## Credits & license

Independent repository (not a fork) combining our Rust DSP core and PySide6 UI with a trimmed ZFTurbo MSST inference subset and models from the **Ultimate Vocal Remover** ecosystem:

- **[Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui)** (Anjok07/aufr33, MIT) — reference project and ecosystem inspiration
- **[ZFTurbo / Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)** (MIT) — source of the vendored `msst/` inference subset and SCNet weights
- **viperx / aufr33 / KimberleyJSN / unwa / Becruily / nomadkaraoke** — RoFormer model weight trainers and maintainers

Original code is licensed under [MITNC-1.0](LICENSE) (MIT-style terms excluding Anthropic, PBC). `msst/` remains under MIT; see [msst/NOTICE.md](msst/NOTICE.md).
