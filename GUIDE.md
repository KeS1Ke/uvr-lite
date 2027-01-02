[Project home](README.md)

# uvr-lite guide

**English** | [简体中文](GUIDE.zh-CN.md)

This guide covers installation, everyday workflows, model and engine management, updates, and troubleshooting for uvr-lite v0.3.0. The current source provides a bilingual (Chinese / English) PySide6 desktop app only; the old command-line interface and quality tiers were removed in v0.2.0.

## Install on Windows

Download the latest installer from [GitHub Releases](https://github.com/KeS1Ke/uvr-lite/releases/latest). Release assets are named `uvr-lite-setup_v{version}.exe` (this version: `uvr-lite-setup_v0.3.0.exe`) and come with `SHA256SUMS.txt`; the in-app updater uses the same assets.

1. Run the installer and pick a folder. The default is `%LOCALAPPDATA%\Programs\uvr-lite`; no administrator rights or Python installation are needed.
2. Finish the wizard. A ♪ shortcut is added to the desktop and Start menu.
3. Launch uvr-lite from the shortcut and follow [Using the app](#using-the-app).

Installation is fully offline: the package contains the application code snapshot, a standalone Python 3.12.13, PySide6 and the other runtime dependencies, CPU PyTorch, and the two bundled model weights (Tier 1 `scnet_cpu` and Tier 3 `bs_revive2`). The CUDA engine and the other model tiers are installed from inside the app when needed. The wizard lets you choose the interface language; the first installation stores it as the app's initial language, and later upgrades keep your choice. You can change it at any time in Settings → General.

What the install folder contains:

```text
%LOCALAPPDATA%\Programs\uvr-lite\
├── app\            # application code snapshot (includes uvr_dsp.dll)
├── python\         # standalone Python 3.12 + dependencies
├── torch_cpu\      # CPU PyTorch
├── torch_cuda\     # only after the CUDA engine is installed in the app
├── models\         # model weights; custom\ and custom_models.json for custom models
├── logs\           # uvr-lite.log (intentionally kept on uninstall)
├── torch.ini       # selected inference engine (written by the app)
└── unins000.exe
```

To uninstall, use Settings → Apps (or the uninstall shortcut in the Start menu). The uninstaller removes the shortcuts, the `HKCU\Software\uvr-lite` registry settings, `app\`, `python\`, `torch_cpu\`, `torch_cuda\`, `models\` and `torch.ini`. `logs\` is kept on purpose so you can still attach the log to a bug report.

## Run from source

Requirements:

- Python 3.10 or newer
- Rust 1.73 or newer with a working linker for your platform (the Rust core uses `usize::div_ceil`)
- Windows, Linux or macOS

**Windows:** run `install.bat` from the repository root. **Linux / macOS:** run `bash install.sh`. Both scripts:

1. Verify Python ≥ 3.10 and Rust ≥ 1.73 before creating anything.
2. Create the virtual environment `.venv` if it does not exist.
3. Install PyTorch. On Windows and Linux an NVIDIA GPU is detected with `nvidia-smi`: if present, the CUDA build (cu128) is installed with the CPU build as fallback; otherwise the CPU build is used. macOS installs the default build (CPU/MPS).
4. Compile the Rust DSP library with `python scripts/build_native.py`, then install the app and its dependencies with `pip install -e .` from the official PyPI index.
5. Download the default model (`scnet_cpu`).

Start the app with `.venv\Scripts\uvr-lite.exe` on Windows or `.venv/bin/uvr-lite` on Linux/macOS. On Windows you can also double-click `uvr-lite.pyw`, which switches to `.venv\Scripts\pythonw.exe` when a `.venv` exists.

When you already have the dependencies installed, a manual setup looks like this:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1                     # Linux / macOS: source .venv/bin/activate
pip install "torch>=2.1" --index-url https://download.pytorch.org/whl/cpu   # or /whl/cu128 for NVIDIA
python scripts/build_native.py
python -m pip install -e . --index-url https://pypi.org/simple
python -m uvr_lite.ui
```

Rebuild `uvr_dsp` with `python scripts/build_native.py` after changing anything under `native/`. Run the offline regression checks with `python scripts/verify_native.py`. Source installs run from the checkout and are not updated by the in-app overlay updater, which targets Inno-installed Windows builds.

## Using the app

The window has three pages: **Separate**, **Mix** and **Settings**. You can switch pages at any time; both queues are preserved and the app reopens on the page you used last. The Settings option *Minimize to Tray* (off by default) hides the window to the notification area when minimized; closing the window still exits, and the tray menu can bring the window back or quit.

### Separate

1. Drop audio files or folders onto the Separate page (or use the file/folder buttons).
2. Pick a model tier and an output folder.
3. Click **Start Separation**. A progress bar shows the current phase and ETA; Cancel stops the run.

Folders are scanned non-recursively for the 18 supported audio formats, and duplicates are ignored. Before processing starts, every queued file is probed: files that cannot be decoded are marked ✗ and skipped. Files are processed one after another in queue order; a failed file is skipped and the run ends with a "succeeded N / failed M" summary. Cancelling stops the current file and removes its `.part` half-written output; completed files are kept.

Repeated separation of the same song creates a numbered pair such as `song-2-vocals.flac` and `song-2-instrumental.flac`. A number is never reused if either side of that pair already exists. The instrumental is computed as mix − vocals from the same inference result.

Input formats (18):

| Decoder | Formats |
|---|---|
| libsndfile | WAV, FLAC, MP3, OGG, OPUS, AIFF, AIF, CAF, W64, RF64 |
| audioread (needs a system decoder such as FFmpeg) | M4A, AAC, WMA, ALAC, APE, WV, WEBM, MP4 |

Output formats (7): `auto` (default), `flac`, `wav`, `mp3`, `ogg`, `opus`, `aiff`.

- `auto` writes FLAC, or 32-bit float WAV when the peak exceeds 0 dBFS.
- `flac`, `wav` and `aiff` let you pick 16-bit or 24-bit PCM. When a lossless output would clip (peak above 0 dBFS) the app switches that file to 32-bit float WAV — or 32-bit float AIFF when `aiff` was selected — and reports a warning instead of silently clipping.
- `mp3` is written by libsndfile as 320 kbps CBR and supports up to two channels; sample rates outside the MPEG Layer III set fall back to 44.1 or 48 kHz.
- `ogg` is Ogg Vorbis at a high quality setting; `opus` is Ogg Opus (sample rates outside the Opus set fall back to 48 kHz).

Performance controls live on the Separate page and in Settings → Separation and performance:

- **Batch size** — lower it to `1` when VRAM is tight.
- **Shifts** (BigShifts) — additional circular time-shift passes; more shifts can improve quality but cost time linearly.
- **TTA** — test-time augmentation (polarity/channel inversion averaging), about three times the inference work, off by default.
- Overlap comes from each model's YAML configuration and is not adjusted by hand.

### Models

| Tier | Model | Key | Arch | Size | Vocal SDR | Recommended hardware | Bundled (Windows) |
|---|---|---|---|---|---|---|---|
| 1 | SCNet Base | `scnet_cpu` | `scnet` | 42 MB | 10.25 dB | Any CPU · 4 GB+ RAM | Yes (CPU default) |
| 2 | Mel-Band RoFormer Kim | `mel_kim` | `mel_band_roformer` | 913 MB | 11.01 dB | NVIDIA 4 GB+ VRAM | On demand |
| 3 | BS-RoFormer Revive 2 | `bs_revive2` | `bs_roformer` | 639 MB | 11.03 dB | NVIDIA 6 GB+ VRAM | Yes (CUDA default) |
| 4 | BS-RoFormer Resurrection | `bs_resurrection` | `bs_roformer` | 205 MB | 11.34 dB | NVIDIA 8 GB+ VRAM | On demand |
| 5 | Mel-Band RoFormer Becruily Deux | `mel_becruily_deux` | `mel_band_roformer` | 435 MB | 11.35 dB | NVIDIA 8 GB+ VRAM | On demand |

The SDR figures are the reference values recorded in the model registry, not a guarantee for your material.

- Models can be installed and uninstalled on demand from both the Separate page and Settings → Models & Hardware Performance Guide. Uninstalling deletes the local weight file and frees disk space; you can reinstall it at any time. The hardware panel shows your CPU threads, detected GPU/VRAM, whether the CUDA engine is installed, and marks the tier recommended for this machine.
- Every download comes from official sources (GitHub Releases, HuggingFace, PyTorch, PyPI). Transfers are multi-segment and resumable, and every file is checked against its SHA-256. A `*.verified` marker caches a successful check while the file's size, hash and modification time stay the same.
- Old saved model keys are mapped automatically: `bs_roformer_ep317` and `mel_bleedless` → `bs_revive2`, `mel_beta5e` → `mel_becruily_deux`, `mel_preview` → `scnet_cpu`.
- The exact URLs, checksums and retirement lists live in [uvr_lite/models.py](uvr_lite/models.py).

#### Custom models

Settings → Models & Hardware Performance Guide → **＋ Import Custom Model**. Give the model a display name, pick a weight file (`.ckpt`, `.safetensors`, `.pth`, `.pt`) and a YAML config (`.yaml`, `.yml`) and optionally add a note. The architecture is detected from the YAML config; supported architectures are `bs_roformer`, `mel_band_roformer`, `bs_conformer`, `mel_band_conformer` and `scnet`.

The import validates the YAML safely and instantiates the model before copying anything. The files are copied into `models/custom/<slug>/` and recorded in `models/custom_models.json`. Overlay updates keep them. Removing a custom model only deletes this app-internal copy — your original weight and config files are never touched.

### Inference engine

The CPU engine (`torch_cpu\`) and the optional CUDA engine (`torch_cuda\`) live in separate folders. Choose **Auto**, **CPU** or **CUDA** under Settings → Inference Engine. Auto uses a complete CUDA installation when one is present and otherwise falls back to CPU; CPU always uses the CPU engine.

- Switching writes `torch.ini`. If PyTorch has not been imported yet in the running process the new engine takes effect immediately; otherwise the app asks you to restart so the change can apply. Cases where CUDA was requested but the CPU build is already loaded are called out explicitly.
- Install the CUDA engine in Settings → Inference Engine. The download is about 3.3 GB, resumable, from official PyTorch wheels (cu128). The bundled wheel is `torch-2.7.1+cu128-cp312-win_amd64`, so the in-app installer requires 64-bit Windows on x64 with 64-bit Python 3.12 — exactly what the Windows installer ships. On any other interpreter the download is disabled with an explanation; on another environment install the CUDA build of PyTorch yourself: `pip install torch --index-url https://download.pytorch.org/whl/cu128`.
- Uninstalling the CUDA engine frees the space immediately when CUDA torch has not been loaded in the running process; otherwise the app marks it for uninstall and removes `torch_cuda\` on the next start, falling back to CPU in the meantime. You can reinstall it whenever you want.
- Source installs (`.venv`) use the PyTorch build you installed there; the CPU/CUDA directory switch only manages the engine folders of an installed build.

### Mix

Switch to the **Mix** page and drop vocal/instrumental files or a folder. Pairs are matched by filename, case-insensitively and regardless of extension:

- vocals end with `-vocals` or `_vocals`;
- instrumental ends with `-instrumental`, `_instrumental`, `-inst` or `_inst`;
- space-separated endings are also recognised.

The list marks matched pairs with ✓ and files without a counterpart with ✗. If several candidates share a base name, only the earliest pair is matched and the rest are shown as unpaired — the app never guesses silently.

Adjust the vocal and instrumental gain multipliers (default 1.0 each; for example, lower the vocal gain to keep a quieter guide vocal) and optionally enable peak normalization (target about −1 dBFS). With gains at 1.0 and normalization off, the stems are summed exactly, so same-source stems reconstruct the original mix up to the codec's quantization error. Mixing aligns the two files to the higher sample rate (high-quality soxr resampling), the higher channel count (mono is duplicated) and the longer length (the shorter file is zero-padded). Output formats, bit depth and the over-peak float fallback are the same as for separation. Mixing streams blocks through the Rust core, loads no model and does not import PyTorch.

### Settings reference

- **General** — interface language (Chinese / English, applied immediately), minimize to tray, log folder access, software update policy and the manual Check for Updates button.
- **Separation and performance** — inference device, CUDA engine install/uninstall, and the performance parameters (time shifts, batch size, TTA). The same performance tip is shown here: use batch size 1 when VRAM is tight; shifts cost time and TTA adds two extra passes.
- **Models & Hardware Performance Guide** — your machine's CPU threads / GPU / VRAM / CUDA state, the five tiers with install/uninstall and download progress, and custom model import/removal.
- Values such as the selected model, parameters, output folder, update policy, language and last page are remembered between runs in `QSettings("uvr-lite", "uvr-lite")`.

### Updates (installed Windows builds)

The overlay updater only runs in an Inno-installed Windows build. In Settings → General → Software updates choose one of:

- **Notify on startup** (default) — check on launch and show a banner when a newer version exists;
- **Auto-download & prompt to install** — check and download in the background, then offer to install;
- **Manual check only** — no automatic checks; use **Check for Updates**.

When a new version is found the app reads the latest GitHub Release, picks the installer asset (`uvr-lite-setup_v{version}.exe`), verifies its SHA-256 (release asset digest or `SHA256SUMS.txt`) and, once downloaded, offers **Restart & Install Update**. The installer runs silently with `/SP- /SILENT /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS /RESTART /DIR=<install dir>`, refreshes only `app\`, `python\` and `torch_cpu\`, and preserves `torch_cuda\`, `models\` (including custom models), `logs\` and `torch.ini`; the app restarts afterwards. Updating is blocked while a separation or mixing job is running — finish or cancel it first. Downloaded update installers are cached under `%TEMP%\uvr-lite\updates` (the uninstaller does not remove this cache). If checking or downloading fails, the status line shows the error; try again later or open the release page manually.

## Logs and troubleshooting

Logs are written to `logs\uvr-lite.log` inside the install folder for installed builds, or `logs/uvr-lite.log` in the repository for source runs. Rotation keeps three files of at most 2 MB each, UTF-8, level WARNING and above. Logs are stored locally only; there is no telemetry. Settings has a shortcut to open the log folder, and error dialogs mention the log path.

**MP3 or M4A files are rejected.** MP3 decoding needs libsndfile ≥ 1.1; the bundled `soundfile` ≥ 0.13 satisfies this. On Linux, install `libsndfile1` or upgrade the `soundfile` package. M4A, AAC, WMA, ALAC, APE, WV, WEBM and MP4 go through `audioread` and need a system decoder such as FFmpeg.

**The CUDA install button is disabled.** The bundled wheel is `cp312` / `win_amd64` only: the in-app installer needs 64-bit Windows on x64 with 64-bit Python 3.12. The Windows installer bundles exactly that. Elsewhere, install the CUDA build of PyTorch with pip (`pip install torch --index-url https://download.pytorch.org/whl/cu128`) and use that environment.

**I switched to CUDA but inference still runs on CPU.** If the process already loaded the CPU build of PyTorch (for example after a separation run), the switch only takes effect after restarting uvr-lite; the app tells you when this happens.

**GPU memory errors or slow runs.** Set batch size to 1, turn TTA off, reduce the number of shifts, or pick a lower tier. Tier 1 SCNet runs on CPU without any CUDA engine at all (4 GB+ RAM recommended); Tiers 2–5 are meant for NVIDIA GPUs.

**A pair is not recognised on the Mix page.** Keep the same base name and one of the supported suffixes, e.g. `song-vocals.flac` and `song-instrumental.flac` (case-insensitive, extensions may differ). If two files share a base name, only the earliest candidate is paired; remove or rename the extra file.

**Output has clipping or a float-WAV warning.** Integer PCM cannot represent peaks above 0 dBFS. For lossless formats the app automatically writes 32-bit float WAV (or float AIFF) instead and reports it; lower the gains or enable normalization if you need integer output.

**A model download was interrupted.** Downloads are multi-segment and resumable, and leftover `.part` / `.part.sN` files are kept for resuming. Retry from the model list. Only official sources are used, and every file is verified by SHA-256 before use.

**A custom model import is rejected.** Check that the YAML describes one of the supported architectures and matches the weight file. Import instantiates the model first, so an incompatible or malformed config never reaches the models folder.

**Where are my settings and models after an update or uninstall?** Overlay updates keep `models\` and `torch.ini`; uninstalling removes settings and models but intentionally keeps `logs\`.

## How it works

```text
input audio → libsndfile decode (audioread fallback) → resample to the model sample rate
            → Rust uvr_dsp: reflect padding, chunked inference, rolling overlap-add,
              optional circular time shifts and TTA
            → PyTorch model forward → vocal estimate
            → instrumental = mix − vocals
            → output policy (format / bit depth / over-peak float) → *.part → atomic rename
```

- **Rust core** (`native/lib.rs`, `native/files.rs`, bound through `uvr_lite/native.py`) handles chunking, reflection padding, time shifts and TTA, rolling overlap-add, vocal subtraction, streaming stem mixing and normalization, directory scanning, stem pairing, output naming and the batch loop.
- **PyTorch** is used only for model inference. Separation reuses one loaded model across a queue (`Separator`), so a multi-file batch does not reload weights per file.
- **Decoding / encoding** uses `soundfile` + `soxr`, with `audioread` as the fallback for formats libsndfile cannot read. Mixing never imports PyTorch.
- **Engine subset**: `msst/` is an inference-only trim of [ZFTurbo Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) supporting BS-RoFormer, Mel-Band RoFormer and SCNet. The interface is PySide6-Essentials with a dictionary-based Chinese/English translation layer (`uvr_lite/ui/i18n.py`).
- **Model weights** come from official sources only and are checked against SHA-256. Bundled weights use fp16-slimmed safetensors where applicable (`scripts/strip_model.py`), which halves the file size and casts back to fp32 for inference.

Repository layout:

```text
uvr-lite/
├── uvr_lite/            # Python package
│   ├── ui/              # PySide6 desktop UI (separate / mix / settings, i18n, theme, worker)
│   ├── configs/         # model YAML configs
│   ├── engine.py        # separation session (model reuse)
│   ├── mix.py           # streaming stem mixing (DSP only, no torch)
│   ├── stems.py         # pairing and output naming
│   ├── audio_io.py      # decoding / resampling / scanning (no torch)
│   ├── output_policy.py # output format resolution and over-peak float fallback
│   ├── models.py        # 5-tier model registry (URL, SHA-256, size, hardware hints)
│   ├── custom_models.py # custom model validation and storage
│   ├── download.py      # resumable downloads, SHA-256 verification, engine install/uninstall
│   ├── updater.py       # GitHub Releases overlay updater
│   ├── native.py        # ctypes bindings for uvr_dsp
│   ├── log.py           # shared rotating file logger
│   └── __init__.py      # version, torch_cpu/torch_cuda path switch, pending uninstall cleanup
├── native/              # Rust DSP core (lib.rs, files.rs)
├── msst/                # vendored inference subset (ZFTurbo MSST, MIT)
├── installer/           # Inno Setup script, app copier, wizard assets
├── scripts/             # build_native, verify_native, build_installer, make_icon, strip_model
├── docs/                # CONTEXT glossary, ADR, screenshots
├── install.bat|sh       # one-click source installers
└── uvr-lite.pyw         # Windows source launcher
```

## Build the installer

`python scripts/build_installer.py [--out dist] [--iscc <ISCC.exe>]` builds the offline Windows installer. It needs Inno Setup 7 and network access to official sources: it downloads the standalone Python runtime, CPU PyTorch and the bundled model weights, assembles the bundle, runs consistency checks, and compiles `dist/uvr-lite-setup_v{version}.exe`. Derived dependencies come from `pyproject.toml`; the version comes from `uvr_lite.__version__`. For in-app updates, upload the installer together with `SHA256SUMS.txt` to GitHub Releases.

`python scripts/make_icon.py` regenerates the application icon and the installer wizard bitmaps from the UI theme colors. `python scripts/verify_native.py` is the offline regression script for the native DSP, pairing, streaming mix, cancellation, model registry, custom models and Qt controls.

## Credits

This is an independent repository (not a fork): the code is our Rust audio core and PySide6 GUI plus a trimmed ZFTurbo MSST inference subset; the models share the **Ultimate Vocal Remover** ecosystem. Thanks to:

- **[Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui)** (Anjok07/aufr33, MIT) — the reference project in vocal separation; our model ecosystem and design are inspired by it
- **[ZFTurbo / Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)** (MIT) — source of the vendored `msst/` inference subset (BS-RoFormer, Mel-Band RoFormer, SCNet) and SCNet weights
- **viperx / aufr33 / KimberleyJSN / unwa / Becruily / nomadkaraoke** — trainers and maintainers of the RoFormer model weights

Per the MIT license: third-party projects using these models must credit UVR and its developers.

## License

Original code uses [MITNC-1.0](LICENSE) (MIT + NO CLAUDE License — MIT-style permissive terms for everyone except Anthropic, PBC). `msst/` comes from ZFTurbo Music-Source-Separation-Training (MIT). Attribution details are recorded in [msst/NOTICE.md](msst/NOTICE.md).
