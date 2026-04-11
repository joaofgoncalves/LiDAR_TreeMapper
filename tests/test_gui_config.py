from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch
import uuid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel

from treemapper.gui.main_window import MainWindow, RUN_CONFIG_SCHEMA, RUN_CONFIG_VERSION
from treemapper.gui.workers import COMBINE_PROGRESS_LABEL
from treemapper.models import ProcessingSettings


def _make_test_dir(name: str) -> Path:
    root = Path(__file__).resolve().parents[1] / ".test-runs" / f"{name}_{uuid.uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_run_config_roundtrip_restores_full_gui_state() -> None:
    _app()
    temp_dir = _make_test_dir("gui_config")
    config_path = temp_dir / "run_config.json"

    window = MainWindow()
    assert window._collect_settings().enabled_algorithms() == []
    window.mode_combo.setCurrentIndex(1)
    window.input_edit.setText(str(temp_dir / "input_folder"))
    window.output_edit.setText(str(temp_dir / "output_folder"))
    window.output_format_combo.setCurrentText("Shapefile")
    window.export_tree_points_only_check.setChecked(True)
    window.fast_point_only_height_stats_check.setChecked(True)
    window.min_tree_height_spin.setValue(7.5)
    window.chm_resolution_spin.setValue(0.75)
    window.ground_resolution_spin.setValue(1.5)
    window.gaussian_sigma_spin.setValue(1.15)
    window.classification_filter_combo.setCurrentText("Vegetation Priority")
    window.use_pdal_refinement_check.setChecked(True)
    window.pdal_executable_edit.setText(r"C:\Program Files\QGIS 3.40.15\bin\pdal.exe")
    window.save_dem_check.setChecked(True)
    window.save_dsm_check.setChecked(True)
    window.save_chm_check.setChecked(True)
    window.single_file_parallel_check.setChecked(True)
    window.verbose_processing_log_check.setChecked(True)
    window.combine_batch_outputs_check.setChecked(True)
    window.use_ground_classes_check.setChecked(False)
    window.recursive_check.setChecked(True)
    window.parallel_check.setChecked(False)
    window.continue_folder_on_error_check.setChecked(True)
    window.skip_completed_check.setChecked(True)
    window.parallel_workers_spin.setValue(3)

    variable = window.algorithm_controls["variable_window"]
    variable["enabled"].setChecked(False)
    variable["window_slope"].setValue(0.11)
    variable["window_intercept"].setValue(4.2)
    variable["max_window_size"].setValue(14.0)
    variable["min_separation"].setValue(2.5)
    variable["radial_step"].setValue(1.1)
    variable["radial_drop_fraction"].setValue(0.35)
    variable["max_crown_factor"].setValue(0.9)

    enhanced = window.algorithm_controls["enhanced_watershed"]
    enhanced["enabled"].setChecked(True)
    enhanced["sigma"].setValue(1.3)
    enhanced["compactness"].setValue(0.002)
    enhanced["window_slope"].setValue(0.1)
    enhanced["window_intercept"].setValue(1.8)
    enhanced["th_circ"].setValue(0.22)
    enhanced["th_solid"].setValue(0.4)
    enhanced["th_ecc"].setValue(0.92)
    enhanced["th_allom_lo"].setValue(0.08)
    enhanced["th_allom_hi"].setValue(2.4)
    enhanced["th_rough"].setValue(0.07)
    enhanced["th_apex_mean"].setValue(1.12)
    enhanced["th_vspread"].setValue(0.09)
    enhanced["th_single_ret"].setValue(0.82)
    enhanced["max_tree_height"].setValue(65.0)
    enhanced["max_crown_radius"].setValue(11.5)

    wavelet = window.algorithm_controls["wavelet"]
    wavelet["enabled"].setChecked(True)
    wavelet["min_scale"].setValue(3.0)
    wavelet["max_scale"].setValue(10.0)
    wavelet["scale_step"].setValue(0.4)
    wavelet["response_threshold"].setValue(0.14)
    wavelet["min_separation"].setValue(3.5)
    wavelet["crown_method"].setCurrentText("radial")
    wavelet["max_crown_factor"].setValue(0.95)

    hdbscan = window.algorithm_controls["hdbscan_3d"]
    hdbscan["enabled"].setChecked(True)
    hdbscan["min_cluster_size"].setValue(25)
    hdbscan["min_samples"].setValue(5)
    hdbscan["z_scale"].setValue(0.45)
    hdbscan["voxel_z"].setValue(0.7)
    hdbscan["tile_size"].setValue(150.0)
    hdbscan["overlap"].setValue(30.0)
    hdbscan["reach_distance"].setValue(7.5)

    expected = window._build_run_config_payload()
    saved_path = window._write_run_config(config_path)
    payload = json.loads(saved_path.read_text(encoding="utf-8"))

    assert payload["schema"] == RUN_CONFIG_SCHEMA
    assert payload["version"] == RUN_CONFIG_VERSION
    assert payload == expected

    restored = MainWindow()
    restored._read_run_config(saved_path)

    assert restored._build_run_config_payload() == expected
    window.close()
    restored.close()


def test_single_file_parallel_toggle_controls_worker_count() -> None:
    _app()
    window = MainWindow()

    window.mode_combo.setCurrentIndex(0)
    window.parallel_check.setChecked(False)
    window.single_file_parallel_check.setChecked(False)
    window._update_parallel_ui()
    assert not window.parallel_workers_spin.isEnabled()

    window.single_file_parallel_check.setChecked(True)
    assert window.parallel_workers_spin.isEnabled()

    window.mode_combo.setCurrentIndex(1)
    assert not window.parallel_workers_spin.isEnabled()
    window.close()


def test_fast_point_only_toggle_is_gated_by_tree_points_only() -> None:
    _app()
    window = MainWindow()

    assert not window.fast_point_only_attributes_check.isEnabled()
    assert not window.fast_point_only_height_stats_check.isEnabled()
    assert not window._collect_settings().fast_point_only_attributes
    assert not window._collect_settings().fast_point_only_height_stats

    window.export_tree_points_only_check.setChecked(True)
    assert window.fast_point_only_attributes_check.isEnabled()
    assert window.fast_point_only_height_stats_check.isEnabled()
    window.fast_point_only_attributes_check.setChecked(True)

    settings = window._collect_settings()
    assert settings.export_tree_points_only is True
    assert settings.fast_point_only_attributes is True
    assert settings.fast_point_only_height_stats is False

    window.fast_point_only_height_stats_check.setChecked(True)
    settings = window._collect_settings()
    assert settings.export_tree_points_only is True
    assert settings.fast_point_only_attributes is False
    assert settings.fast_point_only_height_stats is True

    window.export_tree_points_only_check.setChecked(False)
    assert not window.fast_point_only_attributes_check.isEnabled()
    assert not window.fast_point_only_height_stats_check.isEnabled()
    assert not window.fast_point_only_attributes_check.isChecked()
    assert not window.fast_point_only_height_stats_check.isChecked()
    assert window._collect_settings().fast_point_only_attributes is False
    assert window._collect_settings().fast_point_only_height_stats is False
    window.close()


def test_interrupt_button_follows_running_state() -> None:
    _app()
    window = MainWindow()

    assert not window.stop_button.isEnabled()
    window._set_running_state(True)
    assert window.stop_button.isEnabled()
    assert not window.run_button.isEnabled()
    window._set_running_state(False)
    assert not window.stop_button.isEnabled()
    assert window.run_button.isEnabled()
    window.close()


def test_handle_progress_shows_batch_combination_stage() -> None:
    _app()
    window = MainWindow()

    with patch("treemapper.gui.main_window.time.perf_counter", return_value=100.0):
        window._initialize_timing_state("folder")
    with patch("treemapper.gui.main_window.time.perf_counter", return_value=180.0):
        window._handle_progress(3, 3, COMBINE_PROGRESS_LABEL)

    assert window.progress_bar.value() == 3
    assert window.status_label.text() == "Combining batch outputs..."
    assert window.timing_label.text() == "Elapsed: 1 min 20 sec\nRemaining: finalizing"
    window._timing_timer.stop()
    window.close()


def test_batch_timing_label_estimates_remaining_time() -> None:
    _app()
    window = MainWindow()

    with patch("treemapper.gui.main_window.time.perf_counter", return_value=100.0):
        window._initialize_timing_state("folder")
    with patch("treemapper.gui.main_window.time.perf_counter", return_value=160.0):
        window._handle_progress(2, 10, "tile_002.laz")

    assert window.status_label.text() == "Processed 2/10: tile_002.laz"
    assert window.timing_label.text() == "Elapsed: 1 min\nRemaining: 4 min\nProjected total: 5 min"
    window._timing_timer.stop()
    window.close()


def test_sidebar_hero_removes_logo_and_chips() -> None:
    _app()
    window = MainWindow()

    assert window.findChild(QLabel, "HeroLogo") is None
    assert window.findChildren(QLabel, "HeroChip") == []
    window.close()


def test_reset_defaults_restores_startup_gui_state() -> None:
    _app()
    temp_dir = _make_test_dir("gui_reset")
    window = MainWindow()

    window.mode_combo.setCurrentIndex(1)
    window.input_edit.setText(str(temp_dir / "input_folder"))
    window.output_edit.setText(str(temp_dir / "output_folder"))
    window.output_format_combo.setCurrentText("Shapefile")
    window.min_tree_height_spin.setValue(8.0)
    window.classification_filter_combo.setCurrentText("Vegetation Only")
    window.use_pdal_refinement_check.setChecked(True)
    window.pdal_executable_edit.setText(r"C:\Program Files\QGIS 3.40.15\bin\pdal.exe")
    window.save_dem_check.setChecked(True)
    window.single_file_parallel_check.setChecked(True)
    window.verbose_processing_log_check.setChecked(True)
    window.continue_folder_on_error_check.setChecked(True)
    window.parallel_check.setChecked(False)
    window.skip_completed_check.setChecked(True)
    window.parallel_workers_spin.setValue(2)
    window.algorithm_controls["wavelet"]["enabled"].setChecked(False)
    window.algorithm_controls["wavelet"]["min_scale"].setValue(4.0)
    window.algorithm_sections["wavelet"].set_expanded(True)
    window.progress_bar.setRange(0, 10)
    window.progress_bar.setValue(6)
    window.timing_label.setText("Elapsed: 2 min\nRemaining: 6 min")
    window.status_label.setText("Running")
    window.summary_label.setText("Custom summary")
    window.log_box.setPlainText("custom log")

    window._reset_to_defaults()

    assert window.mode_combo.currentIndex() == 0
    assert window.input_edit.text() == ""
    assert window.output_edit.text() == ""
    assert window._collect_settings().to_dict() == MainWindow._default_gui_settings().to_dict()
    assert window._collect_settings().enabled_algorithms() == []
    assert not window.algorithm_sections["wavelet"].is_expanded()
    assert window.progress_bar.value() == 0
    assert window.timing_label.text() == "Elapsed: --\nRemaining: --"
    assert window.status_label.text() == "Idle"
    assert window.summary_label.text() == "No run started yet."
    assert window.log_box.toPlainText() == ""
    assert not window._timing_timer.isActive()
    window.close()


def test_test_pdal_backend_updates_status_and_log() -> None:
    _app()
    window = MainWindow()
    window.pdal_executable_edit.setText(r"C:\Program Files\QGIS 3.40.15\bin\pdal.exe")

    with patch(
        "treemapper.gui.main_window.validate_pdal_backend",
        return_value={
            "available": True,
            "backend": "cli",
            "source": "explicit_path",
            "version": "pdal 2.9.0",
            "executable_path": r"C:\Program Files\QGIS 3.40.15\bin\pdal.exe",
        },
    ), patch("treemapper.gui.main_window.QMessageBox.information") as info_box:
        window._test_pdal_backend()

    assert "PDAL ready" in window.pdal_status_label.text()
    assert "pdal 2.9.0" in window.log_box.toPlainText()
    assert info_box.called
    window.close()


def test_verbose_processing_log_checkbox_defaults_on() -> None:
    _app()
    window = MainWindow()

    assert window.verbose_processing_log_check.isChecked()
    assert window._collect_settings().verbose_processing_log is True
    window.close()
