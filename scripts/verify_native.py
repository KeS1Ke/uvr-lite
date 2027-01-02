"""Offline regression checks for the native DSP, file queue and Qt controls."""
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QHeaderView, QMessageBox

from uvr_lite import __version__, native
from uvr_lite.audio_io import scan_audio_files
from uvr_lite.custom_models import import_custom_model
from uvr_lite.errors import CancelledError
from uvr_lite.mix import combine
from uvr_lite.models import DEFAULT_MODEL, MODEL_ORDER, MODELS, resolve_model_name
from uvr_lite.stems import pair_stems, separation_output_paths, split_stem
from uvr_lite.ui.desktop import GpuInfo
from uvr_lite.ui.dropzone import DropZone
from uvr_lite.ui.i18n import EN, ZH, tr
from uvr_lite.ui.main import _ROLE_OUTPUT, MainWindow, apply_theme, extract_cli_paths
from uvr_lite.updater import UpdateInfo


def check_gui(folder):
    app = QApplication([])
    models_tmp = folder / "models"
    models_tmp.mkdir()
    # Pre-populate scnet_cpu so we can exercise installed -> uninstall -> missing flow safely
    scnet_ckpt = models_tmp / MODELS["scnet_cpu"]["checkpoint"]
    scnet_ckpt.write_bytes(b"x" * 1024)
    assert resolve_model_name("bs_roformer_ep317") == "bs_revive2"
    assert resolve_model_name("mel_band_karaoke") == DEFAULT_MODEL
    settings = QSettings(str(folder / "test.ini"), QSettings.IniFormat)
    settings.setValue("model", "mel_band_karaoke")
    with (
        patch.dict(os.environ, {"UVR_MODEL_DIR": str(models_tmp)}),
        patch("uvr_lite.ui.main.QSettings", return_value=settings),
        patch("uvr_lite.ui.main.cuda_torch_installed", return_value=False),
        patch("uvr_lite.ui.main.cuda_uninstall_pending", return_value=False),
    ):
        window = MainWindow()
        apply_theme(app, window, window._lang)
        window.show()
        assert window.mode_tabs.count() == 3
        for t in range(3):
            assert window.mode_tabs.tabText(t) == ""
            assert not window.mode_tabs.tabIcon(t).isNull()
            assert window.mode_tabs.tabToolTip(t)
        assert window.combo_model.count() == len(MODEL_ORDER) == 5
        assert window.table_models.rowCount() == len(MODEL_ORDER) == 5
        assert window.combo_model.currentData() == DEFAULT_MODEL
        assert window.preset_hw_note.property("warn") == "false"
        tips_by_lang = []
        for i in range(2):
            window.combo_lang.setCurrentIndex(i)
            tips_by_lang.append(tuple(window.mode_tabs.tabToolTip(t) for t in range(3)))
            for j, key in enumerate(MODEL_ORDER):
                window.combo_model.setCurrentIndex(j)
                assert window.combo_model.currentData() == key
                assert window.combo_model.currentText().startswith(str(j + 1))
                expected_warn = "false" if MODELS[key]["cpu_viable"] else "true"
                assert window.preset_hw_note.property("warn") == expected_warn
            window.mode_tabs.setCurrentIndex(i)
            assert window.stack.currentIndex() == i
            window._set_busy(True)
            assert window.mode_tabs.isEnabled() and window.btn_cancel.isVisible()
            assert not window.btn_start.isVisible()
            assert not window.btn_model_action.isEnabled()
            assert all(not b.isEnabled() for b in window._table_action_btns.values())
            # Switching tabs while busy must keep footer/cancel visible and block drops
            window.mode_tabs.setCurrentIndex(2)
            app.processEvents()
            assert window.stack.currentIndex() == 2
            assert window.footer.isVisible() and window.btn_cancel.isVisible()
            assert not window.acceptDrops()
            window.mode_tabs.setCurrentIndex(1 - i)
            app.processEvents()
            assert window.stack.currentIndex() == 1 - i
            assert window.footer.isVisible() and not window.btn_start.isVisible()
            window.mode_tabs.setCurrentIndex(i)
            window._set_busy(False)
            window.mode_tabs.setCurrentIndex(2)
            app.processEvents()
            assert not window.footer.isVisible() and not window.acceptDrops()
            assert window.combo_lang.isVisible() and window.combo_device.isVisible()
            assert window.models_box.isVisible() and window.table_models.isVisible()
            window._save_settings()
            assert int(settings.value("mode")) == i
        assert len(tips_by_lang) == 2 and tips_by_lang[0] != tips_by_lang[1]
        assert all(window.mode_tabs.tabText(t) == "" for t in range(3))
        # Hardware guide shortcut jumps to Settings
        window.mode_tabs.setCurrentIndex(0)
        window._open_hw_guide()
        assert window.mode_tabs.currentIndex() == 2
        # Model uninstall flow removes checkpoint and refreshes banner/table/combo
        window.mode_tabs.setCurrentIndex(0)
        window.combo_model.setCurrentIndex(0)  # scnet_cpu (installed)
        assert not window.banner.isVisible()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            window._uninstall_model_clicked("scnet_cpu")
        assert not scnet_ckpt.exists()
        assert window.banner.isVisible()
        # CUDA uninstall flow resets device cuda -> auto and updates engine panel
        cuda_state = {"installed": True}
        with (
            patch(
                "uvr_lite.ui.main.cuda_torch_installed",
                side_effect=lambda: cuda_state["installed"],
            ),
            patch("uvr_lite.ui.main.cuda_torch_disk_size", return_value=4_700_000_000),
            patch(
                "uvr_lite.ui.main.uninstall_cuda_torch",
                side_effect=lambda: (cuda_state.__setitem__("installed", False) or "removed"),
            ),
            patch.object(QMessageBox, "question", return_value=QMessageBox.Yes),
            patch.object(QMessageBox, "information"),
        ):
            window._refresh_engine_status()
            window._sync_action_state()
            assert window.btn_cuda.isEnabled()
            window.combo_device.setCurrentText("cuda")
            window._uninstall_cuda_clicked()
            assert window.combo_device.currentText() == "auto"
            assert not cuda_state["installed"]
        # First-launch smart default selects bs_revive2 when CUDA is installed
        fresh_settings = QSettings(str(folder / "fresh.ini"), QSettings.IniFormat)
        with (
            patch("uvr_lite.ui.main.QSettings", return_value=fresh_settings),
            patch("uvr_lite.ui.main.cuda_torch_installed", return_value=True),
        ):
            w_cuda = MainWindow()
            assert w_cuda.combo_model.currentData() == "bs_revive2"
            assert w_cuda.preset_hw_note.property("warn") == "false"
            w_cuda.deleteLater()
        # Update policy persistence + reminder banner (dev vs installed mode) + dismiss
        window.combo_update_mode.setCurrentIndex(window.combo_update_mode.findData("auto"))
        assert window._update_mode() == "auto"
        assert settings.value("update_mode") == "auto"
        window.combo_update_mode.setCurrentIndex(window.combo_update_mode.findData("notify"))
        fake_upd = UpdateInfo(
            version="9.9.9",
            tag="v9.9.9",
            release_url="https://github.com/KeS1Ke/uvr-lite/releases/tag/v9.9.9",
            notes="test",
            asset_name="uvr-lite-setup_v9.9.9.exe",
            asset_url="https://example.invalid/uvr-lite-setup_v9.9.9.exe",
            asset_size=1234,
            asset_sha256="a" * 64,
            published_at="2026-01-01T00:00:00Z",
        )
        with patch("uvr_lite.ui.main.is_installed_app", return_value=False):
            window._on_update_checked(fake_upd, "")
            assert window.update_banner.isVisible()
            assert not window._can_overlay_update()
            act_text = window.btn_update_banner_action.text()
            assert "GitHub" in act_text or "Release" in act_text
        with patch("uvr_lite.ui.main.is_installed_app", return_value=True):
            window._refresh_update_ui()
            assert window._can_overlay_update()
            # Missing SHA-256 must disable silent overlay update and fall back to release page
            window._upd_info = UpdateInfo(**{**fake_upd.__dict__, "asset_sha256": None})
            assert not window._can_overlay_update()
            window._upd_info = fake_upd
            # Update failure text must survive language hot-switching
            window._on_update_dl_finished(False, "network timeout")
            assert "network timeout" in window.label_update_status.text()
            window.combo_lang.setCurrentIndex(1 - window.combo_lang.currentIndex())
            assert "network timeout" in window.label_update_status.text()
            window.combo_lang.setCurrentIndex(1 - window.combo_lang.currentIndex())
        window.btn_update_banner_dismiss.click()
        assert not window.update_banner.isVisible()
        # Custom model import -> combo/table -> missing-weight guard -> removal fallback
        src_dir = folder / "custom_src"
        src_dir.mkdir()
        wt_src = src_dir / "my_scnet.ckpt"
        wt_src.write_bytes(b"weights" * 256)
        cfg_src = src_dir / "scnet.yaml"
        cfg_src.write_text(
            (Path(__file__).resolve().parents[1] / "uvr_lite/configs/scnet_cpu.yaml").read_text(
                encoding="utf-8"
            ),
            encoding="utf-8",
        )
        with patch(
            "uvr_lite.custom_models.validate_custom_model",
            return_value={
                "sample_rate": 44100,
                "chunk_size": 485100,
                "size_mb": 42,
                "size_bytes": 1792,
            },
        ):
            custom_entry = import_custom_model("My Custom SCNet", "scnet", wt_src, cfg_src)
        window._refresh_models_ui()
        assert window.combo_model.count() == len(MODEL_ORDER) + 1
        assert window.table_models.rowCount() == len(MODEL_ORDER) + 1
        window._select_data(window.combo_model, custom_entry["key"])
        assert window.combo_model.currentData() == custom_entry["key"]
        assert window.preset_hw_note.property("warn") == "false"
        assert not window.banner.isVisible()
        # Deleting copied weight hides Download button and blocks Start cleanly (no KeyError)
        Path(custom_entry["weight_path"]).unlink()
        window._refresh_model_banner()
        assert window.banner.isVisible() and not window.btn_download.isVisible()
        window._paths = [folder / "dummy.wav"]
        window.mode_tabs.setCurrentIndex(0)
        with patch.object(QMessageBox, "warning") as warn_mock:
            window._start_clicked()
            assert warn_mock.called
        window._paths.clear()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            window._uninstall_model_clicked(custom_entry["key"])
        assert window.combo_model.count() == len(MODEL_ORDER)
        assert window.table_models.rowCount() == len(MODEL_ORDER)
        assert window.combo_model.currentData() == DEFAULT_MODEL
        assert wt_src.is_file() and cfg_src.is_file()
        # Standalone DropZone safety (parent=None must never raise AttributeError on paint)
        dz = DropZone("Drop\nHint")
        dz.set_dragging(True)
        dz.grab()
        dz.deleteLater()
        # Close-without-modal: _closing suppresses completion QMessageBox and stops timers
        window._set_busy(True)
        assert window._tick_timer.isActive() and window._anim_timer.isActive()
        window.close()
        assert window._closing
        assert not window._tick_timer.isActive() and not window._anim_timer.isActive()
        with patch.object(QMessageBox, "exec") as modal_mock:
            window._on_all_finished(0, 0, True)
            assert not modal_mock.called
        window._closing = False
        window._set_busy(False)
        window.show()
        # Hourglass animation: active item flips while queued item stays static, cleared on finish
        p1, p2 = folder / "a.wav", folder / "b.wav"
        window._paths = [p1, p2]
        window._sep_paths = [p1, p2]
        window._rebuild_list()
        window._job_mode = "sep"
        window._set_busy(True)
        window._on_precheck_ready([0, 1])
        item0, item1 = window.list_files.item(0), window.list_files.item(1)
        assert not item0.icon().isNull() and not item1.icon().isNull()
        assert window._active_item is item0 and window._anim_timer.isActive()
        frame0 = window._anim_frame
        window._tick_hourglass()
        assert window._anim_frame == frame0 + 1
        # Cancel dispatches by _job_mode even when user switched to Mix tab
        cancelled_jobs = []
        window._worker = SimpleNamespace(cancel=lambda: cancelled_jobs.append("sep"))
        window._mix_worker = SimpleNamespace(cancel=lambda: cancelled_jobs.append("mix"))
        window.mode_tabs.setCurrentIndex(1)
        window._cancel_clicked()
        assert cancelled_jobs == ["sep"] and not window.btn_cancel.isEnabled()
        window._clear_pending_icons("sep")
        window._set_busy(False)
        assert item0.icon().isNull() and item1.icon().isNull()
        assert not window._anim_timer.isActive()
        window._worker = window._mix_worker = None
        window.mode_tabs.setCurrentIndex(1)
        window.gain_sliders[0].setValue(125)
        assert window.spin_vocal_gain.value() == 1.25
        window.spin_inst_gain.setValue(0.75)
        assert window.gain_sliders[1].value() == 75
        # Desktop polish: GPU env header, recommended badge, compact table_models & tooltips
        window._gpu = None
        window._refresh_models_table()
        badge = tr("models.badge_recommended", window._lang)
        assert badge in window.table_models.item(0, 0).text()
        assert badge not in window.table_models.item(3, 0).text()
        window._gpu = GpuInfo("NVIDIA GeForce RTX 4060", 8192)
        with patch("uvr_lite.ui.main.cuda_torch_installed", return_value=True):
            window._refresh_models_table()
        assert "RTX 4060" in window.label_hw_env.text()
        assert "8.0 GB" in window.label_hw_env.text()
        assert badge in window.table_models.item(3, 0).text()
        assert badge not in window.table_models.item(0, 0).text()
        hdr = window.table_models.horizontalHeader()
        assert hdr.sectionResizeMode(3) == QHeaderView.Stretch
        assert window.table_models.columnWidth(4) == 96
        for idx_lang in (0, 1):
            window.combo_lang.setCurrentIndex(idx_lang)
            with patch("uvr_lite.ui.main.cuda_torch_installed", return_value=True):
                window._refresh_models_table()
            for row_i, key in enumerate(MODEL_ORDER):
                cell = window.table_models.item(row_i, 3)
                assert cell.text() == tr(f"table.{key}.hw", window._lang)
                assert len(cell.text()) <= 28
                assert cell.toolTip() == tr(f"hw.{key}", window._lang)
        # CLI path parsing + single-instance activation signal + queue intake
        assert extract_cli_paths(["--model-dir", "C:/m", "a.wav", "--flag", "b.flac"]) == [
            "a.wav",
            "b.flac",
        ]
        cli_dir = folder / "cli_test"
        cli_dir.mkdir()
        cli_wav = cli_dir / "cli_drop.wav"
        sf.write(cli_wav, np.zeros((1000, 1), dtype="f"), 16000)
        window._paths.clear()
        window._rebuild_list()
        window.mode_tabs.setCurrentIndex(2)
        window.activate_requested.emit([str(cli_wav)])
        app.processEvents()
        assert window.mode_tabs.currentIndex() == 0
        assert cli_wav in window._paths
        # Output path tracking, double-click reveal & keyboard shortcuts
        out_wav = cli_dir / "cli_drop-vocals.wav"
        out_wav.write_bytes(b"")
        window._ok_paths = [cli_wav]
        window._file_times = []
        window._t_file = 0.0
        window._on_file_done(0, [out_wav])
        item_done = window.list_files.item(0)
        assert item_done.data(_ROLE_OUTPUT) == str(out_wav)
        with patch("uvr_lite.ui.main.reveal_in_explorer") as rev_mock:
            window._on_queue_item_double_clicked(item_done)
            rev_mock.assert_called_once_with(out_wav)
        assert len(window._shortcuts) == 3
        # About footer & bilingual retranslation
        assert __version__ in window.label_about.text()
        assert window.btn_about_github.text() == "GitHub"
        lic_texts = set()
        for idx_lang in (0, 1):
            window.combo_lang.setCurrentIndex(idx_lang)
            lic_texts.add(window.btn_about_license.text())
        assert len(lic_texts) == 2
        # i18n ZH/EN key and placeholder parity
        assert set(ZH) == set(EN)
        ph_re = re.compile(r"\{[^{}]+\}")
        for k in ZH:
            assert sorted(ph_re.findall(ZH[k])) == sorted(ph_re.findall(EN[k])), k
        settings.sync()
        window.deleteLater()


def check_mix(folder):
    a = folder / "测试-Vocals.wav"
    b = folder / "测试_inst.wav"
    rng = np.random.default_rng(3)
    x = rng.uniform(-0.2, 0.2, (150001, 1)).astype("f")
    y = rng.uniform(-0.2, 0.2, (175000, 2)).astype("f")
    sf.write(a, x, 32000, subtype="FLOAT")
    sf.write(b, y, 44100, subtype="FLOAT")
    files = scan_audio_files(folder)
    assert len(files) == 2
    pairs = pair_stems([*files, folder / "测试-vocals.flac", folder / "other.wav"])
    assert len(pairs.pairs) == len(pairs.ignored) == len(pairs.unmatched) == 1
    assert split_stem(Path("歌-Vocals-12.flac")) == ("歌-12", "vocals")
    assert separation_output_paths(folder, "测试", [("vocals", "wav")])[0].stem == "测试-2-vocals"
    ref = soxr.resample(x, 32000, 44100) * 1.25
    expected = np.repeat(ref, 2, axis=1)
    expected[:len(y)] -= y * 0.75
    for normalize in (False, True):
        path = combine(a, b, folder, 1.25, -0.75, "FLOAT", "wav", normalize, verbose=False)
        actual, rate = sf.read(path)
        assert rate == 44100
        if normalize:
            expected *= 0.891 / np.max(np.abs(expected))
        np.testing.assert_allclose(actual, expected, atol=2e-6)
    before = set(folder.iterdir())
    try:
        combine(a, b, folder, verbose=False, progress_callback=lambda phase, *_: phase != "write")
    except CancelledError:
        assert set(folder.iterdir()) == before
    else:
        raise AssertionError("mix was not cancelled")
    assert native.run_batch(5, lambda i: [0, 1, 2][i]) == (1, 1)
    assert "torch" not in sys.modules


def check_seams():
    # The fake predictor marks the first and last sample of every input
    # window as unreliable. Those edges must not leak into the reconstruction.
    config = SimpleNamespace(
        audio=SimpleNamespace(chunk_size=64),
        model=SimpleNamespace(stft_hop_length=8),
        inference=SimpleNamespace(batch_size=2, num_overlap=2),
        training=SimpleNamespace(),
    )
    starts = []
    events = []

    def predictor(x):
        starts.extend(x[:, 0, 0].int().tolist())
        y = x.clone()
        y[:, :, [0, -1]] = -100
        return y

    audio = np.arange(256, dtype="f")[None, :]
    y = native.vocals(audio, predictor, config, "cpu", 1, False,
                      lambda *event: events.append(event))
    np.testing.assert_allclose(y[:, 0], audio[0], atol=1e-5)
    assert set(np.diff(starts[2:])) == {28}, starts
    assert starts[:3] == [36, 8, 20], starts
    assert starts[-1] == 244, starts
    assert events[-2:] == [("chunk", 292, 292), ("infer", 1, 1)]
    # A one-window clip must retain its first and last samples too.
    for length in (1, 2, 19, 65):
        short = audio[:, :length] + 1
        actual = native.vocals(short, lambda x: x.clone(), config, "cpu", 1, False,
                               lambda *_: None)
        np.testing.assert_allclose(actual, np.repeat(short.T, 2, axis=1), atol=1e-5)


def check_windows():
    for frames in (1, 33, 63, 128, 527):
        for overlap in (1, 2, 3, 4, 5):
            source = np.random.default_rng(frames).standard_normal((2, frames)).astype("f")
            config = SimpleNamespace(
                audio=SimpleNamespace(chunk_size=64),
                model=SimpleNamespace(stft_hop_length=8),
                inference=SimpleNamespace(batch_size=3, num_overlap=overlap),
                training=SimpleNamespace(),
            )
            actual = native.vocals(source, lambda x: x.clone(), config, "cpu", 3, True,
                                   lambda *_: None)
            np.testing.assert_allclose(actual, source.T, atol=1e-6)
            backing, _, _ = native.residual(source.copy(), actual)
            np.testing.assert_allclose(backing, 0, atol=1e-6)


if __name__ == "__main__":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    work = Path(__file__).resolve().parents[1] / ".artifacts"
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        check_gui(Path(tmp))
        check_mix(Path(tmp))
        check_windows()
        check_seams()
    print("Qt, pairing, streaming mix, cancellation, overlap, shifts and TTA passed")
