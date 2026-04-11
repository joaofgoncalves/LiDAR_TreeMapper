from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import time

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..models import (
    DalponteConfig,
    EnhancedWatershedConfig,
    HDBSCANConfig,
    ProcessingSettings,
    SilvaConfig,
    VariableWindowConfig,
    WatershedConfig,
    WaveletConfig,
)
from ..pipeline import ALGORITHM_LABELS
from ..preprocessing import validate_pdal_backend
from .styles import app_stylesheet
from .widgets import CardFrame, CollapsibleSection
from .workers import COMBINE_PROGRESS_LABEL, ProcessingWorker


ALGORITHM_SUBTITLES = {
    "variable_window": "Height-dependent treetop detection with radial crown outlining.",
    "watershed": "Marker-controlled CHM segmentation seeded from local maxima.",
    "enhanced_watershed": "Adaptive-LMF watershed with 2D crown-shape and 3D point-structure filters.",
    "dalponte": "Region growing constrained by seed and crown height thresholds.",
    "silva": "Voronoi-style crown assignment with biological exclusion rules.",
    "wavelet": "Multi-scale blob detection using a wavelet-inspired CHM response.",
    "hdbscan_3d": "Point-cloud-native clustering with voxel thinning, anisotropic Z scaling, and tile overlap handling.",
}

RUN_CONFIG_SCHEMA = "treemapper-run-config"
RUN_CONFIG_VERSION = 1


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.worker_thread: QThread | None = None
        self.worker: ProcessingWorker | None = None
        self._interrupt_requested = False
        self._current_run_mode: str | None = None
        self._run_started_at: float | None = None
        self._batch_total = 0
        self._batch_completed = 0
        self._combine_in_progress = False
        self._progress_history: deque[tuple[float, int]] = deque(maxlen=12)
        self._timing_timer = QTimer(self)
        self._timing_timer.setInterval(1000)
        self._timing_timer.timeout.connect(self._refresh_timing_display)
        self.setWindowTitle("LiDAR Tree Mapper")
        self.resize(1420, 860)
        self.setStyleSheet(app_stylesheet())
        self._build_ui()
        self._apply_settings(self._default_gui_settings())
        self._connect_signals()
        self._update_mode_ui()
        self._update_parallel_ui()
        self._update_point_export_ui()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("RootWidget")
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(20, 20, 20, 20)
        root_layout.setSpacing(20)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(380)
        sidebar.setMaximumWidth(420)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(22, 22, 22, 22)
        sidebar_layout.setSpacing(16)

        hero = QFrame()
        hero.setObjectName("SidebarHero")
        hero_layout = QVBoxLayout(hero)
        hero_layout.setContentsMargins(18, 18, 18, 18)
        hero_layout.setSpacing(10)
        title = QLabel("LiDAR Tree Mapper")
        title.setObjectName("TitleLabel")
        subtitle = QLabel(
            "Individual-tree detection and crown mapping for airborne LAS/LAZ point clouds."
        )
        subtitle.setObjectName("SubtitleLabel")
        subtitle.setWordWrap(True)
        hero_layout.addWidget(title)
        hero_layout.addWidget(subtitle)
        sidebar_layout.addWidget(hero)

        action_card = CardFrame("Run Session", highlight=True)
        run_layout = action_card.body_layout
        self.run_button = QPushButton("Run Detection")
        self.run_button.setMinimumHeight(46)
        run_layout.addWidget(self.run_button)
        run_layout.addSpacing(8)
        self.stop_button = QPushButton("Interrupt Run")
        self.stop_button.setObjectName("StopButton")
        self.stop_button.setMinimumHeight(42)
        self.stop_button.setEnabled(False)
        run_layout.addWidget(self.stop_button)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        run_layout.addWidget(self.progress_bar)
        self.timing_label = QLabel("Elapsed: --\nRemaining: --")
        self.timing_label.setObjectName("TimingLabel")
        self.timing_label.setWordWrap(True)
        run_layout.addWidget(self.timing_label)
        self.status_label = QLabel("Idle")
        self.status_label.setObjectName("StatusLabel")
        self.status_label.setWordWrap(True)
        run_layout.addWidget(self.status_label)
        self.summary_label = QLabel("No run started yet.")
        self.summary_label.setObjectName("SummaryLabel")
        self.summary_label.setWordWrap(True)
        run_layout.addWidget(self.summary_label)
        sidebar_layout.addWidget(action_card)

        log_card = CardFrame("Processing Log")
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(280)
        log_card.body_layout.addWidget(self.log_box)
        sidebar_layout.addWidget(log_card, stretch=1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll_body = QWidget()
        scroll_body.setObjectName("ScrollBody")
        scroll_layout = QVBoxLayout(scroll_body)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        scroll_layout.setSpacing(14)

        scroll_layout.addWidget(self._build_input_card())
        scroll_layout.addWidget(self._build_processing_card())
        scroll_layout.addWidget(self._build_execution_card())
        scroll_layout.addWidget(self._build_algorithms_card())
        scroll_layout.addStretch(1)
        scroll.setWidget(scroll_body)

        self.settings_panel = scroll
        root_layout.addWidget(sidebar, stretch=0)
        root_layout.addWidget(scroll, stretch=1)
        self.setCentralWidget(root)

    def _build_input_card(self) -> CardFrame:
        card = CardFrame("Input/Output options")
        layout = card.body_layout
        layout.addWidget(self._hint_label("Choose a single LAS/LAZ tile or a folder batch, then set the output workspace."))
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Single file", "Folder batch"])
        form.addRow("Mode", self.mode_combo)

        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Select a LAS/LAZ file or folder")
        self.input_button = QPushButton("Browse")
        self.input_button.setObjectName("GhostButton")
        input_row = QWidget()
        input_layout = QHBoxLayout(input_row)
        input_layout.setContentsMargins(0, 0, 0, 0)
        input_layout.setSpacing(10)
        input_layout.addWidget(self.input_edit, stretch=1)
        input_layout.addWidget(self.input_button)
        self.input_label = QLabel("Input")
        form.addRow(self.input_label, input_row)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Select an output folder")
        self.output_button = QPushButton("Browse")
        self.output_button.setObjectName("GhostButton")
        output_row = QWidget()
        output_layout = QHBoxLayout(output_row)
        output_layout.setContentsMargins(0, 0, 0, 0)
        output_layout.setSpacing(10)
        output_layout.addWidget(self.output_edit, stretch=1)
        output_layout.addWidget(self.output_button)
        form.addRow("Output folder", output_row)
        layout.addLayout(form)

        config_row = QWidget()
        config_layout = QHBoxLayout(config_row)
        config_layout.setContentsMargins(0, 0, 0, 0)
        config_layout.setSpacing(10)
        self.load_config_button = QPushButton("Load Config")
        self.load_config_button.setObjectName("GhostButton")
        self.save_config_button = QPushButton("Save Config")
        self.save_config_button.setObjectName("GhostButton")
        self.reset_defaults_button = QPushButton("Reset Defaults")
        self.reset_defaults_button.setObjectName("GhostButton")
        config_layout.addWidget(self.load_config_button)
        config_layout.addWidget(self.save_config_button)
        config_layout.addWidget(self.reset_defaults_button)
        config_layout.addStretch(1)
        layout.addWidget(
            self._hint_label(
                "Save the current run configuration to JSON, load a saved configuration, or reset the GUI back to its startup defaults."
            )
        )
        layout.addWidget(config_row)
        return card

    def _build_processing_card(self) -> CardFrame:
        card = CardFrame("Processing")
        card.body_layout.addWidget(
            self._hint_label(
                "These controls affect shared raster generation, normalization, exported preprocessing products, and optional single-file algorithm parallelism."
            )
        )
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)

        self.output_format_combo = QComboBox()
        self.output_format_combo.addItems(["GeoPackage", "Shapefile"])
        self.export_tree_points_only_check = QCheckBox(
            "Export tree points only (skip crown polygon layers)"
        )
        self.export_tree_points_only_check.setChecked(False)
        self.fast_point_only_attributes_check = QCheckBox(
            "Fast point-only output (ID + height only; skip crown metrics)"
        )
        self.fast_point_only_attributes_check.setChecked(False)
        self.fast_point_only_attributes_check.setEnabled(False)
        self.fast_point_only_height_stats_check = QCheckBox(
            "Fast point-only with height stats (skip crown metrics)"
        )
        self.fast_point_only_height_stats_check.setChecked(False)
        self.fast_point_only_height_stats_check.setEnabled(False)
        self.min_tree_height_spin = self._double_spin(1.0, 80.0, 3.0, 0.1)
        self.chm_resolution_spin = self._double_spin(0.1, 5.0, 0.5, 0.1)
        self.ground_resolution_spin = self._double_spin(0.25, 10.0, 2.0, 0.25)
        self.gaussian_sigma_spin = self._double_spin(0.0, 5.0, 0.85, 0.05)
        self.classification_filter_combo = QComboBox()
        self.classification_filter_combo.addItem("Legacy", "legacy")
        self.classification_filter_combo.addItem("Vegetation Priority", "vegetation_priority")
        self.classification_filter_combo.addItem("Vegetation Only", "vegetation_only")
        self.use_pdal_refinement_check = QCheckBox("Use PDAL refinement when available")
        self.use_pdal_refinement_check.setChecked(False)
        self.pdal_executable_edit = QLineEdit()
        self.pdal_executable_edit.setPlaceholderText("Optional full path to pdal.exe")
        self.pdal_browse_button = QPushButton("Browse")
        self.pdal_browse_button.setObjectName("GhostButton")
        self.pdal_test_button = QPushButton("Test PDAL")
        self.pdal_test_button.setObjectName("GhostButton")
        pdal_row = QWidget()
        pdal_layout = QHBoxLayout(pdal_row)
        pdal_layout.setContentsMargins(0, 0, 0, 0)
        pdal_layout.setSpacing(10)
        pdal_layout.addWidget(self.pdal_executable_edit, stretch=1)
        pdal_layout.addWidget(self.pdal_browse_button)
        pdal_layout.addWidget(self.pdal_test_button)
        self.pdal_status_label = self._hint_label(
            "PDAL backend: auto-discover the Python module first, then pdal.exe on PATH."
        )
        self.save_dem_check = QCheckBox("Save DEM GeoTIFF")
        self.save_dsm_check = QCheckBox("Save DSM GeoTIFF")
        self.save_chm_check = QCheckBox("Save CHM GeoTIFF")
        self.single_file_parallel_check = QCheckBox("Run algorithms in parallel for single-file mode")
        self.single_file_parallel_check.setChecked(False)
        self.use_ground_classes_check = QCheckBox("Use LAS class 2 ground classifications when available")
        self.use_ground_classes_check.setChecked(True)
        self.recursive_check = QCheckBox("Scan subfolders in batch mode")

        form.addRow("Output format", self.output_format_combo)
        form.addRow("", self.export_tree_points_only_check)
        form.addRow("", self.fast_point_only_attributes_check)
        form.addRow("", self.fast_point_only_height_stats_check)
        form.addRow("Minimum tree height (m)", self.min_tree_height_spin)
        form.addRow("CHM resolution (m)", self.chm_resolution_spin)
        form.addRow("Ground surface resolution (m)", self.ground_resolution_spin)
        form.addRow("Gaussian smoothing sigma", self.gaussian_sigma_spin)
        form.addRow("Classification cleanup mode", self.classification_filter_combo)
        raster_row = QWidget()
        raster_layout = QHBoxLayout(raster_row)
        raster_layout.setContentsMargins(0, 0, 0, 0)
        raster_layout.setSpacing(14)
        raster_layout.addWidget(self.save_dem_check)
        raster_layout.addWidget(self.save_dsm_check)
        raster_layout.addWidget(self.save_chm_check)
        raster_layout.addStretch(1)
        form.addRow("Preprocessing rasters", raster_row)
        form.addRow("", self.use_pdal_refinement_check)
        form.addRow("PDAL executable", pdal_row)
        form.addRow("", self.pdal_status_label)
        form.addRow("", self.use_ground_classes_check)
        form.addRow("", self.recursive_check)
        card.body_layout.addWidget(
            self._hint_label(
                "DEM, DSM, and CHM are shared preprocessing products and are written once per input tile as GeoTIFF when enabled. Tree-points-only export keeps the existing height and crown-derived attributes on the tree layer but skips writing crown polygon geometry, which reduces vector export time. The two fast point-only modes are available only with tree-points-only export; one writes a minimal point schema, and the intermediate height-stats mode keeps point height statistics while skipping crown metrics. Classification cleanup can optionally prioritize vegetation classes and use PDAL to improve ground labeling when available. If you have multiple PDAL installs, set an explicit pdal.exe path and test it here."
            )
        )
        card.body_layout.addLayout(form)
        return card

    def _build_execution_card(self) -> CardFrame:
        card = CardFrame("Execution")
        card.body_layout.addWidget(
            self._hint_label(
                "Use worker parallelism either across files in folder batch mode or across enabled algorithms in single-file mode. You can also keep a folder batch running after file or algorithm errors, write those errors to a log file, optionally merge all processed tile outputs into combined per-algorithm tree layers and crown layers when available, and turn on stage-by-stage verbose logging for debugging."
            )
        )
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)
        self.verbose_processing_log_check = QCheckBox("Verbose processing log (stage-by-stage messages)")
        self.verbose_processing_log_check.setChecked(True)
        self.parallel_check = QCheckBox("Enable parallel processing for folder mode")
        self.parallel_check.setChecked(True)
        self.combine_batch_outputs_check = QCheckBox(
            "Combine all processed folder outputs into merged tree layers by algorithm (and crowns when exported)"
        )
        self.combine_batch_outputs_check.setChecked(False)
        self.continue_folder_on_error_check = QCheckBox(
            "Continue folder batch after file or algorithm errors and write an error log"
        )
        self.continue_folder_on_error_check.setChecked(False)
        self.skip_completed_check = QCheckBox("Skip completed file and algorithm outputs when they already match")
        self.skip_completed_check.setChecked(False)
        self.parallel_workers_spin = QSpinBox()
        cpu_total = max(1, os.cpu_count() or 1)
        self.parallel_workers_spin.setRange(1, cpu_total)
        self.parallel_workers_spin.setValue(max(1, min(8, cpu_total)))
        form.addRow("", self.single_file_parallel_check)
        form.addRow("", self.verbose_processing_log_check)
        form.addRow("", self.combine_batch_outputs_check)
        form.addRow("", self.continue_folder_on_error_check)
        form.addRow("", self.parallel_check)
        form.addRow("", self.skip_completed_check)
        form.addRow("Worker count", self.parallel_workers_spin)
        card.body_layout.addLayout(form)
        return card

    def _build_algorithms_card(self) -> CardFrame:
        card = CardFrame("Algorithms")
        card.body_layout.addWidget(self._hint_label("Open only the workflows you want to tune. All algorithm sections start collapsed to keep the window compact."))
        self.algorithm_controls: dict[str, dict[str, object]] = {}
        self.algorithm_sections: dict[str, CollapsibleSection] = {}
        for name in (
            "variable_window",
            "watershed",
            "enhanced_watershed",
            "dalponte",
            "silva",
            "wavelet",
            "hdbscan_3d",
        ):
            section = self._build_algorithm_group(name)
            card.body_layout.addWidget(section)
        return card

    def _build_algorithm_group(self, name: str) -> CollapsibleSection:
        section = CollapsibleSection(
            title=ALGORITHM_LABELS[name],
            subtitle=ALGORITHM_SUBTITLES[name],
            expanded=False,
        )
        form_wrap = QVBoxLayout()
        form_wrap.setContentsMargins(0, 0, 0, 0)
        form_wrap.setSpacing(0)
        layout = QFormLayout()
        layout.setHorizontalSpacing(16)
        layout.setVerticalSpacing(10)
        controls: dict[str, object] = {}
        controls["enabled"] = section.enabled_check
        if name in {"enhanced_watershed", "hdbscan_3d"}:
            section.enabled_check.setChecked(False)

        if name == "variable_window":
            controls["window_slope"] = self._double_spin(0.01, 0.4, 0.07, 0.01)
            controls["window_intercept"] = self._double_spin(1.0, 12.0, 3.0, 0.1)
            controls["max_window_size"] = self._double_spin(3.0, 20.0, 11.0, 0.5)
            controls["min_separation"] = self._double_spin(0.5, 10.0, 2.0, 0.1)
            controls["radial_step"] = self._double_spin(0.25, 3.0, 0.75, 0.05)
            controls["radial_drop_fraction"] = self._double_spin(0.1, 0.9, 0.45, 0.05)
            controls["max_crown_factor"] = self._double_spin(0.2, 2.0, 0.7, 0.05)
            layout.addRow("Window slope", controls["window_slope"])
            layout.addRow("Window intercept", controls["window_intercept"])
            layout.addRow("Maximum window size (m)", controls["max_window_size"])
            layout.addRow("Minimum separation (m)", controls["min_separation"])
            layout.addRow("Radial step (m)", controls["radial_step"])
            layout.addRow("Crown drop fraction", controls["radial_drop_fraction"])
            layout.addRow("Maximum crown factor", controls["max_crown_factor"])

        if name == "watershed":
            controls["window_slope"] = self._double_spin(0.01, 0.4, 0.07, 0.01)
            controls["window_intercept"] = self._double_spin(1.0, 12.0, 3.0, 0.1)
            controls["max_window_size"] = self._double_spin(3.0, 20.0, 11.0, 0.5)
            controls["min_separation"] = self._double_spin(0.5, 10.0, 2.0, 0.1)
            controls["compactness"] = self._double_spin(0.0, 0.1, 0.001, 0.0005, decimals=4)
            controls["max_crown_factor"] = self._double_spin(0.2, 2.0, 0.8, 0.05)
            layout.addRow("Seed window slope", controls["window_slope"])
            layout.addRow("Seed window intercept", controls["window_intercept"])
            layout.addRow("Maximum window size (m)", controls["max_window_size"])
            layout.addRow("Minimum separation (m)", controls["min_separation"])
            layout.addRow("Compactness", controls["compactness"])
            layout.addRow("Maximum crown factor", controls["max_crown_factor"])

        if name == "enhanced_watershed":
            controls["sigma"] = self._double_spin(0.0, 5.0, 1.0, 0.05)
            controls["compactness"] = self._double_spin(0.0, 0.1, 0.001, 0.0005, decimals=4)
            controls["window_slope"] = self._double_spin(0.01, 0.4, 0.08, 0.01)
            controls["window_intercept"] = self._double_spin(0.5, 8.0, 1.5, 0.1)
            controls["th_circ"] = self._double_spin(0.0, 1.0, 0.20, 0.01)
            controls["th_solid"] = self._double_spin(0.0, 1.0, 0.35, 0.01)
            controls["th_ecc"] = self._double_spin(0.0, 1.0, 0.97, 0.01)
            controls["th_allom_lo"] = self._double_spin(0.0, 1.0, 0.05, 0.01)
            controls["th_allom_hi"] = self._double_spin(0.5, 6.0, 3.0, 0.05)
            controls["th_rough"] = self._double_spin(0.0, 1.0, 0.03, 0.01)
            controls["th_apex_mean"] = self._double_spin(1.0, 3.0, 1.05, 0.01)
            controls["th_vspread"] = self._double_spin(0.0, 1.0, 0.05, 0.01)
            controls["th_single_ret"] = self._double_spin(0.0, 1.0, 0.90, 0.01)
            controls["max_tree_height"] = self._double_spin(10.0, 150.0, 100.0, 1.0)
            controls["max_crown_radius"] = self._double_spin(1.0, 40.0, 15.0, 0.5)
            layout.addRow("CHM smoothing sigma (m)", controls["sigma"])
            layout.addRow("Watershed compactness", controls["compactness"])
            layout.addRow("Adaptive LMF slope", controls["window_slope"])
            layout.addRow("Adaptive LMF intercept (m)", controls["window_intercept"])
            layout.addRow("Minimum circularity", controls["th_circ"])
            layout.addRow("Minimum solidity", controls["th_solid"])
            layout.addRow("Maximum eccentricity", controls["th_ecc"])
            layout.addRow("Allometric ratio lower bound", controls["th_allom_lo"])
            layout.addRow("Allometric ratio upper bound", controls["th_allom_hi"])
            layout.addRow("Minimum roughness ratio", controls["th_rough"])
            layout.addRow("Minimum apex / mean CHM", controls["th_apex_mean"])
            layout.addRow("Minimum vertical spread", controls["th_vspread"])
            layout.addRow("Maximum single-return fraction", controls["th_single_ret"])
            layout.addRow("Maximum tree height (m)", controls["max_tree_height"])
            layout.addRow("Maximum crown radius (m)", controls["max_crown_radius"])

        if name == "dalponte":
            controls["window_slope"] = self._double_spin(0.01, 0.4, 0.07, 0.01)
            controls["window_intercept"] = self._double_spin(1.0, 12.0, 3.0, 0.1)
            controls["max_window_size"] = self._double_spin(3.0, 20.0, 11.0, 0.5)
            controls["min_separation"] = self._double_spin(0.5, 10.0, 2.0, 0.1)
            controls["threshold_seed"] = self._double_spin(0.1, 1.0, 0.45, 0.05)
            controls["threshold_crown"] = self._double_spin(0.1, 1.0, 0.55, 0.05)
            controls["threshold_tree"] = self._double_spin(0.5, 20.0, 2.0, 0.1)
            controls["max_crown_factor"] = self._double_spin(0.2, 2.0, 0.6, 0.05)
            layout.addRow("Seed window slope", controls["window_slope"])
            layout.addRow("Seed window intercept", controls["window_intercept"])
            layout.addRow("Maximum window size (m)", controls["max_window_size"])
            layout.addRow("Minimum separation (m)", controls["min_separation"])
            layout.addRow("Seed threshold", controls["threshold_seed"])
            layout.addRow("Region threshold", controls["threshold_crown"])
            layout.addRow("Tree threshold (m)", controls["threshold_tree"])
            layout.addRow("Maximum crown factor", controls["max_crown_factor"])

        if name == "silva":
            controls["window_slope"] = self._double_spin(0.01, 0.4, 0.07, 0.01)
            controls["window_intercept"] = self._double_spin(1.0, 12.0, 3.0, 0.1)
            controls["max_window_size"] = self._double_spin(3.0, 20.0, 11.0, 0.5)
            controls["min_separation"] = self._double_spin(0.5, 10.0, 2.0, 0.1)
            controls["max_crown_factor"] = self._double_spin(0.2, 2.0, 0.6, 0.05)
            controls["exclusion_ratio"] = self._double_spin(0.05, 0.95, 0.3, 0.05)
            layout.addRow("Seed window slope", controls["window_slope"])
            layout.addRow("Seed window intercept", controls["window_intercept"])
            layout.addRow("Maximum window size (m)", controls["max_window_size"])
            layout.addRow("Minimum separation (m)", controls["min_separation"])
            layout.addRow("Maximum crown factor", controls["max_crown_factor"])
            layout.addRow("Exclusion ratio", controls["exclusion_ratio"])

        if name == "wavelet":
            controls["min_scale"] = self._double_spin(0.5, 15.0, 2.0, 0.1)
            controls["max_scale"] = self._double_spin(1.0, 25.0, 12.0, 0.1)
            controls["scale_step"] = self._double_spin(0.1, 5.0, 0.5, 0.1)
            controls["response_threshold"] = self._double_spin(0.01, 0.5, 0.10, 0.01)
            controls["min_separation"] = self._double_spin(0.5, 10.0, 2.0, 0.1)
            controls["max_crown_factor"] = self._double_spin(0.2, 2.0, 0.8, 0.05)
            method = QComboBox()
            method.addItems(["watershed", "radial"])
            controls["crown_method"] = method
            layout.addRow("Minimum crown diameter (m)", controls["min_scale"])
            layout.addRow("Maximum crown diameter (m)", controls["max_scale"])
            layout.addRow("Diameter step (m)", controls["scale_step"])
            layout.addRow("Relative response threshold", controls["response_threshold"])
            layout.addRow("Minimum separation (m)", controls["min_separation"])
            layout.addRow("Crown method", controls["crown_method"])
            layout.addRow("Maximum crown factor", controls["max_crown_factor"])

        if name == "hdbscan_3d":
            controls["min_cluster_size"] = self._int_spin(2, 500, 20, 1)
            controls["min_samples"] = self._int_spin(1, 100, 3, 1)
            controls["z_scale"] = self._double_spin(0.05, 2.0, 0.3, 0.05)
            controls["voxel_z"] = self._double_spin(0.1, 5.0, 0.5, 0.1)
            controls["tile_size"] = self._double_spin(25.0, 1000.0, 200.0, 5.0)
            controls["overlap"] = self._double_spin(0.0, 300.0, 20.0, 1.0)
            controls["reach_distance"] = self._double_spin(0.0, 25.0, 5.0, 0.5)
            layout.addRow("Minimum cluster size", controls["min_cluster_size"])
            layout.addRow("Minimum samples", controls["min_samples"])
            layout.addRow("Z-scale factor", controls["z_scale"])
            layout.addRow("Voxel Z size (m)", controls["voxel_z"])
            layout.addRow("Tile size (m)", controls["tile_size"])
            layout.addRow("Tile overlap (m)", controls["overlap"])
            layout.addRow("Noise reach distance (m)", controls["reach_distance"])

        form_wrap.addLayout(layout)
        section.setContentLayout(form_wrap)
        self.algorithm_controls[name] = controls
        self.algorithm_sections[name] = section
        return section

    def _connect_signals(self) -> None:
        self.mode_combo.currentIndexChanged.connect(self._update_mode_ui)
        self.parallel_check.toggled.connect(self._update_parallel_ui)
        self.single_file_parallel_check.toggled.connect(self._update_parallel_ui)
        self.export_tree_points_only_check.toggled.connect(self._update_point_export_ui)
        self.fast_point_only_attributes_check.toggled.connect(self._handle_fast_minimal_toggled)
        self.fast_point_only_height_stats_check.toggled.connect(self._handle_fast_height_stats_toggled)
        self.input_button.clicked.connect(self._browse_input)
        self.output_button.clicked.connect(self._browse_output)
        self.pdal_browse_button.clicked.connect(self._browse_pdal_executable)
        self.pdal_test_button.clicked.connect(self._test_pdal_backend)
        self.pdal_executable_edit.textChanged.connect(self._refresh_pdal_status_label)
        self.save_config_button.clicked.connect(self._save_run_config)
        self.load_config_button.clicked.connect(self._load_run_config)
        self.reset_defaults_button.clicked.connect(self._reset_to_defaults)
        self.run_button.clicked.connect(self._start_processing)
        self.stop_button.clicked.connect(self._request_interrupt)

    def _hint_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("CardHint")
        label.setWordWrap(True)
        return label

    def _update_mode_ui(self) -> None:
        is_single = self.mode_combo.currentIndex() == 0
        self.input_label.setText("Input file" if is_single else "Input folder")
        placeholder = "Select a LAS or LAZ file" if is_single else "Select a folder with LAS or LAZ files"
        self.input_edit.setPlaceholderText(placeholder)
        self._update_parallel_ui()

    def _update_parallel_ui(self) -> None:
        is_single = self.mode_combo.currentIndex() == 0
        self.combine_batch_outputs_check.setEnabled(not is_single)
        self.continue_folder_on_error_check.setEnabled(not is_single)
        enabled = self.parallel_check.isChecked() or (is_single and self.single_file_parallel_check.isChecked())
        self.parallel_workers_spin.setEnabled(enabled)

    def _update_point_export_ui(self) -> None:
        point_only = self.export_tree_points_only_check.isChecked()
        self.fast_point_only_attributes_check.setEnabled(point_only)
        self.fast_point_only_height_stats_check.setEnabled(point_only)
        if not point_only:
            self.fast_point_only_attributes_check.setChecked(False)
            self.fast_point_only_height_stats_check.setChecked(False)
        elif self.fast_point_only_attributes_check.isChecked() and self.fast_point_only_height_stats_check.isChecked():
            self.fast_point_only_height_stats_check.setChecked(False)

    def _handle_fast_minimal_toggled(self, checked: bool) -> None:
        if checked:
            self.fast_point_only_height_stats_check.setChecked(False)
        self._update_point_export_ui()

    def _handle_fast_height_stats_toggled(self, checked: bool) -> None:
        if checked:
            self.fast_point_only_attributes_check.setChecked(False)
        self._update_point_export_ui()

    def _browse_input(self) -> None:
        is_single = self.mode_combo.currentIndex() == 0
        if is_single:
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Select LAS/LAZ file",
                str(Path.home()),
                "LiDAR files (*.las *.laz)",
            )
        else:
            selected = QFileDialog.getExistingDirectory(self, "Select folder", str(Path.home()))
        if selected:
            self.input_edit.setText(selected)

    def _browse_output(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select output folder", str(Path.home()))
        if selected:
            self.output_edit.setText(selected)

    def _browse_pdal_executable(self) -> None:
        start_path = self.pdal_executable_edit.text().strip() or str(Path.home())
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select PDAL executable",
            start_path,
            "Executable (*.exe);;All files (*)",
        )
        if selected:
            self.pdal_executable_edit.setText(selected)

    def _refresh_pdal_status_label(self) -> None:
        configured = self.pdal_executable_edit.text().strip()
        if configured:
            name = Path(configured).name or configured
            self.pdal_status_label.setText(
                f"PDAL backend preference: test and use the explicit executable first ({name})."
            )
            return
        self.pdal_status_label.setText(
            "PDAL backend preference: auto-discover the Python module first, then pdal.exe on PATH."
        )

    def _test_pdal_backend(self) -> None:
        preferred_path = self.pdal_executable_edit.text().strip()
        self.pdal_test_button.setEnabled(False)
        try:
            result = validate_pdal_backend(preferred_path or None, smoke_test=True)
        except Exception as exc:
            self.pdal_status_label.setText(f"PDAL validation failed: {exc}")
            QMessageBox.critical(self, "PDAL validation failed", str(exc))
            return
        finally:
            self.pdal_test_button.setEnabled(True)

        if result.get("available"):
            source = str(result.get("source") or "unknown")
            version = str(result.get("version") or "PDAL version unavailable")
            executable_path = result.get("executable_path")
            backend = str(result.get("backend") or "unknown")
            if executable_path:
                message = f"PDAL ready via {source} ({backend})\n{version}\n{executable_path}"
            else:
                message = f"PDAL ready via {source} ({backend})\n{version}"
            self.pdal_status_label.setText(f"PDAL ready: {version}")
            self._append_log(message)
            QMessageBox.information(self, "PDAL validation succeeded", message)
            return

        reason = str(result.get("reason") or "Unknown PDAL validation failure.")
        missing = result.get("missing_drivers") or []
        detail = reason
        if missing:
            detail = f"{reason}\nMissing drivers: {', '.join(str(item) for item in missing)}"
        self.pdal_status_label.setText(f"PDAL validation failed: {reason}")
        self._append_log(f"PDAL validation failed: {detail}")
        QMessageBox.warning(self, "PDAL validation failed", detail)

    def _current_mode(self) -> str:
        return "single" if self.mode_combo.currentIndex() == 0 else "folder"

    def _build_run_config_payload(self) -> dict[str, object]:
        return {
            "schema": RUN_CONFIG_SCHEMA,
            "version": RUN_CONFIG_VERSION,
            "ui": {
                "mode": self._current_mode(),
                "input_path": self.input_edit.text().strip(),
                "output_path": self.output_edit.text().strip(),
            },
            "settings": self._collect_settings().to_dict(),
        }

    def _set_combo_text(self, combo: QComboBox, text: str) -> None:
        index = combo.findText(text)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _set_combo_data(self, combo: QComboBox, value: object) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    @staticmethod
    def _default_gui_settings() -> ProcessingSettings:
        settings = ProcessingSettings()
        for algorithm_name in (
            "variable_window",
            "watershed",
            "enhanced_watershed",
            "dalponte",
            "silva",
            "wavelet",
            "hdbscan_3d",
        ):
            getattr(settings, algorithm_name).enabled = False
        return settings

    def _apply_settings(self, settings: ProcessingSettings) -> None:
        self._set_combo_text(
            self.output_format_combo,
            "GeoPackage" if settings.output_format == "gpkg" else "Shapefile",
        )
        self.min_tree_height_spin.setValue(settings.min_tree_height)
        self.chm_resolution_spin.setValue(settings.chm_resolution)
        self.ground_resolution_spin.setValue(settings.ground_resolution)
        self.gaussian_sigma_spin.setValue(settings.gaussian_sigma)
        self._set_combo_data(self.classification_filter_combo, settings.classification_filter_mode)
        self.use_pdal_refinement_check.setChecked(settings.use_pdal_refinement)
        self.pdal_executable_edit.setText(settings.pdal_executable_path)
        self.export_tree_points_only_check.setChecked(settings.export_tree_points_only)
        self.fast_point_only_attributes_check.setChecked(
            settings.export_tree_points_only and settings.fast_point_only_attributes
        )
        self.fast_point_only_height_stats_check.setChecked(
            settings.export_tree_points_only
            and settings.fast_point_only_height_stats
            and not settings.fast_point_only_attributes
        )
        self.save_dem_check.setChecked(settings.save_dem)
        self.save_dsm_check.setChecked(settings.save_dsm)
        self.save_chm_check.setChecked(settings.save_chm)
        self.single_file_parallel_check.setChecked(settings.parallelize_single_file_algorithms)
        self.verbose_processing_log_check.setChecked(settings.verbose_processing_log)
        self.combine_batch_outputs_check.setChecked(settings.combine_batch_outputs)
        self.use_ground_classes_check.setChecked(settings.use_ground_classification)
        self.recursive_check.setChecked(settings.recursive_search)
        self.parallel_check.setChecked(settings.use_parallel)
        self.continue_folder_on_error_check.setChecked(settings.continue_folder_on_error)
        self.skip_completed_check.setChecked(settings.skip_completed_outputs)
        self.parallel_workers_spin.setValue(settings.parallel_workers)
        self._update_parallel_ui()

        variable = self.algorithm_controls["variable_window"]
        variable["enabled"].setChecked(settings.variable_window.enabled)
        variable["window_slope"].setValue(settings.variable_window.window_slope)
        variable["window_intercept"].setValue(settings.variable_window.window_intercept)
        variable["max_window_size"].setValue(settings.variable_window.max_window_size)
        variable["min_separation"].setValue(settings.variable_window.min_separation)
        variable["radial_step"].setValue(settings.variable_window.radial_step)
        variable["radial_drop_fraction"].setValue(settings.variable_window.radial_drop_fraction)
        variable["max_crown_factor"].setValue(settings.variable_window.max_crown_factor)

        watershed = self.algorithm_controls["watershed"]
        watershed["enabled"].setChecked(settings.watershed.enabled)
        watershed["window_slope"].setValue(settings.watershed.window_slope)
        watershed["window_intercept"].setValue(settings.watershed.window_intercept)
        watershed["max_window_size"].setValue(settings.watershed.max_window_size)
        watershed["min_separation"].setValue(settings.watershed.min_separation)
        watershed["compactness"].setValue(settings.watershed.compactness)
        watershed["max_crown_factor"].setValue(settings.watershed.max_crown_factor)

        enhanced = self.algorithm_controls["enhanced_watershed"]
        enhanced["enabled"].setChecked(settings.enhanced_watershed.enabled)
        enhanced["sigma"].setValue(settings.enhanced_watershed.sigma)
        enhanced["compactness"].setValue(settings.enhanced_watershed.compactness)
        enhanced["window_slope"].setValue(settings.enhanced_watershed.window_slope)
        enhanced["window_intercept"].setValue(settings.enhanced_watershed.window_intercept)
        enhanced["th_circ"].setValue(settings.enhanced_watershed.th_circ)
        enhanced["th_solid"].setValue(settings.enhanced_watershed.th_solid)
        enhanced["th_ecc"].setValue(settings.enhanced_watershed.th_ecc)
        enhanced["th_allom_lo"].setValue(settings.enhanced_watershed.th_allom_lo)
        enhanced["th_allom_hi"].setValue(settings.enhanced_watershed.th_allom_hi)
        enhanced["th_rough"].setValue(settings.enhanced_watershed.th_rough)
        enhanced["th_apex_mean"].setValue(settings.enhanced_watershed.th_apex_mean)
        enhanced["th_vspread"].setValue(settings.enhanced_watershed.th_vspread)
        enhanced["th_single_ret"].setValue(settings.enhanced_watershed.th_single_ret)
        enhanced["max_tree_height"].setValue(settings.enhanced_watershed.max_tree_height)
        enhanced["max_crown_radius"].setValue(settings.enhanced_watershed.max_crown_radius)

        dalponte = self.algorithm_controls["dalponte"]
        dalponte["enabled"].setChecked(settings.dalponte.enabled)
        dalponte["window_slope"].setValue(settings.dalponte.window_slope)
        dalponte["window_intercept"].setValue(settings.dalponte.window_intercept)
        dalponte["max_window_size"].setValue(settings.dalponte.max_window_size)
        dalponte["min_separation"].setValue(settings.dalponte.min_separation)
        dalponte["threshold_seed"].setValue(settings.dalponte.threshold_seed)
        dalponte["threshold_crown"].setValue(settings.dalponte.threshold_crown)
        dalponte["threshold_tree"].setValue(settings.dalponte.threshold_tree)
        dalponte["max_crown_factor"].setValue(settings.dalponte.max_crown_factor)

        silva = self.algorithm_controls["silva"]
        silva["enabled"].setChecked(settings.silva.enabled)
        silva["window_slope"].setValue(settings.silva.window_slope)
        silva["window_intercept"].setValue(settings.silva.window_intercept)
        silva["max_window_size"].setValue(settings.silva.max_window_size)
        silva["min_separation"].setValue(settings.silva.min_separation)
        silva["max_crown_factor"].setValue(settings.silva.max_crown_factor)
        silva["exclusion_ratio"].setValue(settings.silva.exclusion_ratio)

        wavelet = self.algorithm_controls["wavelet"]
        wavelet["enabled"].setChecked(settings.wavelet.enabled)
        wavelet["min_scale"].setValue(settings.wavelet.min_scale)
        wavelet["max_scale"].setValue(settings.wavelet.max_scale)
        wavelet["scale_step"].setValue(settings.wavelet.scale_step)
        wavelet["response_threshold"].setValue(settings.wavelet.response_threshold)
        wavelet["min_separation"].setValue(settings.wavelet.min_separation)
        self._set_combo_text(wavelet["crown_method"], settings.wavelet.crown_method)
        wavelet["max_crown_factor"].setValue(settings.wavelet.max_crown_factor)

        hdbscan = self.algorithm_controls["hdbscan_3d"]
        hdbscan["enabled"].setChecked(settings.hdbscan_3d.enabled)
        hdbscan["min_cluster_size"].setValue(settings.hdbscan_3d.min_cluster_size)
        hdbscan["min_samples"].setValue(settings.hdbscan_3d.min_samples)
        hdbscan["z_scale"].setValue(settings.hdbscan_3d.z_scale)
        hdbscan["voxel_z"].setValue(settings.hdbscan_3d.voxel_z)
        hdbscan["tile_size"].setValue(settings.hdbscan_3d.tile_size)
        hdbscan["overlap"].setValue(settings.hdbscan_3d.overlap)
        hdbscan["reach_distance"].setValue(settings.hdbscan_3d.reach_distance)

        self._refresh_pdal_status_label()
        self._update_parallel_ui()
        self._update_point_export_ui()

    def _apply_run_config_payload(self, payload: dict[str, object]) -> None:
        if not isinstance(payload, dict):
            raise ValueError("Run configuration must be a JSON object.")

        schema = payload.get("schema")
        settings_data: object
        ui_data: object
        if schema == RUN_CONFIG_SCHEMA:
            settings_data = payload.get("settings")
            ui_data = payload.get("ui", {})
        elif "settings" in payload:
            settings_data = payload.get("settings")
            ui_data = payload.get("ui", {})
        else:
            settings_data = payload
            ui_data = {}

        if not isinstance(settings_data, dict):
            raise ValueError("Run configuration does not contain a valid 'settings' object.")

        settings = ProcessingSettings.from_dict(settings_data)
        self._apply_settings(settings)

        mode = "single"
        input_path = ""
        output_path = ""
        if isinstance(ui_data, dict):
            mode_value = ui_data.get("mode")
            if mode_value in {"single", "folder"}:
                mode = str(mode_value)
            input_value = ui_data.get("input_path")
            output_value = ui_data.get("output_path")
            input_path = str(input_value) if isinstance(input_value, str) else ""
            output_path = str(output_value) if isinstance(output_value, str) else ""

        self.mode_combo.setCurrentIndex(0 if mode == "single" else 1)
        self.input_edit.setText(input_path)
        self.output_edit.setText(output_path)
        self._update_mode_ui()

    def _write_run_config(self, path: Path) -> Path:
        target = path if path.suffix.lower() == ".json" else path.with_suffix(".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self._build_run_config_payload(), indent=2), encoding="utf-8")
        return target

    def _read_run_config(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self._apply_run_config_payload(payload)

    def _reset_session_display(self) -> None:
        self._timing_timer.stop()
        self._current_run_mode = None
        self._run_started_at = None
        self._batch_total = 0
        self._batch_completed = 0
        self._combine_in_progress = False
        self._progress_history.clear()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.timing_label.setText("Elapsed: --\nRemaining: --")
        self.status_label.setText("Idle")
        self.summary_label.setText("No run started yet.")
        self.log_box.clear()
        self._interrupt_requested = False
        self.stop_button.setText("Interrupt Run")
        self.stop_button.setEnabled(False)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(0, int(round(seconds)))
        days, rem = divmod(total_seconds, 86400)
        hours, rem = divmod(rem, 3600)
        minutes, secs = divmod(rem, 60)
        if days >= 1:
            if hours:
                return f"{days} d {hours} hr"
            return f"{days} d"
        if hours >= 1:
            if minutes:
                return f"{hours} hr {minutes} min"
            return f"{hours} hr"
        if minutes >= 1:
            if secs and minutes < 10:
                return f"{minutes} min {secs} sec"
            return f"{minutes} min"
        return f"{secs} sec"

    def _initialize_timing_state(self, mode: str) -> None:
        self._current_run_mode = mode
        self._run_started_at = time.perf_counter()
        self._batch_total = 0
        self._batch_completed = 0
        self._combine_in_progress = False
        self._progress_history.clear()
        assert self._run_started_at is not None
        self._progress_history.append((self._run_started_at, 0))
        self._update_timing_label(self._run_started_at)
        self._timing_timer.start()

    def _estimate_remaining_seconds(self, now: float) -> float | None:
        if self._run_started_at is None or self._batch_total <= 0 or self._batch_completed <= 0:
            return None
        if self._batch_completed >= self._batch_total:
            return 0.0
        elapsed = max(now - self._run_started_at, 1e-6)
        cumulative_rate = self._batch_completed / elapsed
        if cumulative_rate <= 0.0:
            return None

        recent_rate: float | None = None
        recent_window_seconds = 90.0
        recent_start = None
        for sample_time, sample_completed in reversed(self._progress_history):
            if now - sample_time > recent_window_seconds:
                break
            recent_start = (sample_time, sample_completed)
        if recent_start is None and self._progress_history:
            recent_start = self._progress_history[0]
        if recent_start is not None:
            sample_time, sample_completed = recent_start
            delta_completed = self._batch_completed - sample_completed
            delta_elapsed = now - sample_time
            if delta_completed > 0 and delta_elapsed >= 1.0:
                recent_rate = delta_completed / delta_elapsed

        effective_rate = cumulative_rate
        if recent_rate is not None:
            lower_bound = cumulative_rate * 0.4
            upper_bound = cumulative_rate * 2.5
            bounded_recent = min(max(recent_rate, lower_bound), upper_bound)
            effective_rate = 0.55 * bounded_recent + 0.45 * cumulative_rate
        if effective_rate <= 0.0:
            return None
        return max(0.0, (self._batch_total - self._batch_completed) / effective_rate)

    def _update_timing_label(self, now: float | None = None, final_state: str | None = None) -> None:
        if self._run_started_at is None:
            self.timing_label.setText("Elapsed: --\nRemaining: --")
            return
        stamp = time.perf_counter() if now is None else now
        elapsed_text = self._format_duration(stamp - self._run_started_at)

        if final_state == "completed":
            self.timing_label.setText(f"Elapsed: {elapsed_text}\nCompleted in {elapsed_text}")
            return
        if final_state == "cancelled":
            self.timing_label.setText(f"Elapsed: {elapsed_text}\nRun interrupted")
            return
        if final_state == "failed":
            self.timing_label.setText(f"Elapsed: {elapsed_text}\nRun failed")
            return
        if self._combine_in_progress:
            self.timing_label.setText(f"Elapsed: {elapsed_text}\nRemaining: finalizing")
            return
        if self._current_run_mode != "folder":
            self.timing_label.setText(f"Elapsed: {elapsed_text}\nRemaining: n/a for single-file mode")
            return

        remaining_seconds = self._estimate_remaining_seconds(stamp)
        if remaining_seconds is None:
            self.timing_label.setText(f"Elapsed: {elapsed_text}\nRemaining: estimating...\nProjected total: estimating...")
            return
        remaining_text = self._format_duration(remaining_seconds)
        projected_total_text = self._format_duration((stamp - self._run_started_at) + remaining_seconds)
        self.timing_label.setText(
            f"Elapsed: {elapsed_text}\nRemaining: {remaining_text}\nProjected total: {projected_total_text}"
        )

    def _refresh_timing_display(self) -> None:
        if self._run_started_at is None:
            return
        self._update_timing_label()

    def _reset_to_defaults(self) -> None:
        self.mode_combo.setCurrentIndex(0)
        self.input_edit.clear()
        self.output_edit.clear()
        self._apply_settings(self._default_gui_settings())
        for section in self.algorithm_sections.values():
            section.set_expanded(False)
        self._update_mode_ui()
        self._reset_session_display()

    def _save_run_config(self) -> None:
        default_root = self.output_edit.text().strip() or self.input_edit.text().strip() or str(Path.home())
        default_path = Path(default_root)
        if default_path.is_dir():
            default_path = default_path / "treemapper_run_config.json"
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Save Run Configuration",
            str(default_path),
            "JSON files (*.json)",
        )
        if not selected:
            return
        try:
            saved_path = self._write_run_config(Path(selected))
        except Exception as exc:
            QMessageBox.critical(self, "Failed to save configuration", str(exc))
            return
        self._append_log(f"Saved run configuration: {saved_path}")

    def _load_run_config(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Load Run Configuration",
            str(Path.home()),
            "JSON files (*.json)",
        )
        if not selected:
            return
        try:
            self._read_run_config(Path(selected))
        except Exception as exc:
            QMessageBox.critical(self, "Failed to load configuration", str(exc))
            return
        self._append_log(f"Loaded run configuration: {selected}")

    def _double_spin(
        self,
        minimum: float,
        maximum: float,
        value: float,
        step: float,
        decimals: int = 2,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    def _int_spin(
        self,
        minimum: int,
        maximum: int,
        value: int,
        step: int,
    ) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    def _collect_settings(self) -> ProcessingSettings:
        output_format = "gpkg" if self.output_format_combo.currentText() == "GeoPackage" else "shapefile"
        variable = self.algorithm_controls["variable_window"]
        watershed = self.algorithm_controls["watershed"]
        enhanced = self.algorithm_controls["enhanced_watershed"]
        dalponte = self.algorithm_controls["dalponte"]
        silva = self.algorithm_controls["silva"]
        wavelet = self.algorithm_controls["wavelet"]
        hdbscan = self.algorithm_controls["hdbscan_3d"]
        export_tree_points_only = self.export_tree_points_only_check.isChecked()

        return ProcessingSettings(
            chm_resolution=self.chm_resolution_spin.value(),
            ground_resolution=self.ground_resolution_spin.value(),
            gaussian_sigma=self.gaussian_sigma_spin.value(),
            min_tree_height=self.min_tree_height_spin.value(),
            use_ground_classification=self.use_ground_classes_check.isChecked(),
            classification_filter_mode=self.classification_filter_combo.currentData() or "legacy",
            use_pdal_refinement=self.use_pdal_refinement_check.isChecked(),
            pdal_executable_path=self.pdal_executable_edit.text().strip(),
            output_format=output_format,
            export_tree_points_only=export_tree_points_only,
            fast_point_only_attributes=(
                export_tree_points_only and self.fast_point_only_attributes_check.isChecked()
            ),
            fast_point_only_height_stats=(
                export_tree_points_only
                and self.fast_point_only_height_stats_check.isChecked()
                and not self.fast_point_only_attributes_check.isChecked()
            ),
            save_dem=self.save_dem_check.isChecked(),
            save_dsm=self.save_dsm_check.isChecked(),
            save_chm=self.save_chm_check.isChecked(),
            parallelize_single_file_algorithms=self.single_file_parallel_check.isChecked(),
            verbose_processing_log=self.verbose_processing_log_check.isChecked(),
            combine_batch_outputs=self.combine_batch_outputs_check.isChecked(),
            continue_folder_on_error=self.continue_folder_on_error_check.isChecked(),
            skip_completed_outputs=self.skip_completed_check.isChecked(),
            use_parallel=self.parallel_check.isChecked(),
            parallel_workers=self.parallel_workers_spin.value(),
            recursive_search=self.recursive_check.isChecked(),
            variable_window=VariableWindowConfig(
                enabled=variable["enabled"].isChecked(),
                window_slope=variable["window_slope"].value(),
                window_intercept=variable["window_intercept"].value(),
                max_window_size=variable["max_window_size"].value(),
                min_separation=variable["min_separation"].value(),
                radial_step=variable["radial_step"].value(),
                radial_drop_fraction=variable["radial_drop_fraction"].value(),
                max_crown_factor=variable["max_crown_factor"].value(),
            ),
            watershed=WatershedConfig(
                enabled=watershed["enabled"].isChecked(),
                window_slope=watershed["window_slope"].value(),
                window_intercept=watershed["window_intercept"].value(),
                max_window_size=watershed["max_window_size"].value(),
                min_separation=watershed["min_separation"].value(),
                compactness=watershed["compactness"].value(),
                max_crown_factor=watershed["max_crown_factor"].value(),
            ),
            enhanced_watershed=EnhancedWatershedConfig(
                enabled=enhanced["enabled"].isChecked(),
                sigma=enhanced["sigma"].value(),
                compactness=enhanced["compactness"].value(),
                window_slope=enhanced["window_slope"].value(),
                window_intercept=enhanced["window_intercept"].value(),
                th_circ=enhanced["th_circ"].value(),
                th_solid=enhanced["th_solid"].value(),
                th_ecc=enhanced["th_ecc"].value(),
                th_allom_lo=enhanced["th_allom_lo"].value(),
                th_allom_hi=enhanced["th_allom_hi"].value(),
                th_rough=enhanced["th_rough"].value(),
                th_apex_mean=enhanced["th_apex_mean"].value(),
                th_vspread=enhanced["th_vspread"].value(),
                th_single_ret=enhanced["th_single_ret"].value(),
                max_tree_height=enhanced["max_tree_height"].value(),
                max_crown_radius=enhanced["max_crown_radius"].value(),
            ),
            dalponte=DalponteConfig(
                enabled=dalponte["enabled"].isChecked(),
                window_slope=dalponte["window_slope"].value(),
                window_intercept=dalponte["window_intercept"].value(),
                max_window_size=dalponte["max_window_size"].value(),
                min_separation=dalponte["min_separation"].value(),
                threshold_seed=dalponte["threshold_seed"].value(),
                threshold_crown=dalponte["threshold_crown"].value(),
                threshold_tree=dalponte["threshold_tree"].value(),
                max_crown_factor=dalponte["max_crown_factor"].value(),
            ),
            silva=SilvaConfig(
                enabled=silva["enabled"].isChecked(),
                window_slope=silva["window_slope"].value(),
                window_intercept=silva["window_intercept"].value(),
                max_window_size=silva["max_window_size"].value(),
                min_separation=silva["min_separation"].value(),
                max_crown_factor=silva["max_crown_factor"].value(),
                exclusion_ratio=silva["exclusion_ratio"].value(),
            ),
            wavelet=WaveletConfig(
                enabled=wavelet["enabled"].isChecked(),
                min_scale=wavelet["min_scale"].value(),
                max_scale=wavelet["max_scale"].value(),
                scale_step=wavelet["scale_step"].value(),
                response_threshold=wavelet["response_threshold"].value(),
                min_separation=wavelet["min_separation"].value(),
                crown_method=wavelet["crown_method"].currentText(),
                max_crown_factor=wavelet["max_crown_factor"].value(),
            ),
            hdbscan_3d=HDBSCANConfig(
                enabled=hdbscan["enabled"].isChecked(),
                min_cluster_size=hdbscan["min_cluster_size"].value(),
                min_samples=hdbscan["min_samples"].value(),
                z_scale=hdbscan["z_scale"].value(),
                voxel_z=hdbscan["voxel_z"].value(),
                tile_size=hdbscan["tile_size"].value(),
                overlap=hdbscan["overlap"].value(),
                reach_distance=hdbscan["reach_distance"].value(),
            ),
        )

    def _validate(self) -> tuple[str, str, ProcessingSettings] | None:
        input_path = self.input_edit.text().strip()
        output_path = self.output_edit.text().strip()
        if not input_path:
            QMessageBox.warning(self, "Missing input", "Select an input file or folder.")
            return None
        if not output_path:
            QMessageBox.warning(self, "Missing output folder", "Select an output folder.")
            return None
        settings = self._collect_settings()
        if settings.pdal_executable_path:
            pdal_path = Path(settings.pdal_executable_path).expanduser()
            if not pdal_path.exists() or not pdal_path.is_file():
                QMessageBox.warning(
                    self,
                    "Invalid PDAL executable",
                    f"Choose an existing pdal.exe file or clear the PDAL executable field.\n\n{pdal_path}",
                )
                return None
        if not settings.enabled_algorithms():
            QMessageBox.warning(self, "No algorithms enabled", "Enable at least one detection workflow.")
            return None
        if settings.hdbscan_3d.enabled and settings.hdbscan_3d.overlap >= settings.hdbscan_3d.tile_size:
            QMessageBox.warning(
                self,
                "Invalid HDBSCAN settings",
                "HDBSCAN overlap must be smaller than the tile size.",
            )
            return None
        if (
            settings.enhanced_watershed.enabled
            and settings.enhanced_watershed.max_tree_height <= settings.min_tree_height
        ):
            QMessageBox.warning(
                self,
                "Invalid Enhanced Watershed settings",
                "Enhanced Watershed maximum tree height must exceed the global minimum tree height.",
            )
            return None
        mode = "single" if self.mode_combo.currentIndex() == 0 else "folder"
        in_path = Path(input_path)
        if mode == "single" and (not in_path.exists() or in_path.suffix.lower() not in {".las", ".laz"}):
            QMessageBox.warning(self, "Invalid input file", "Choose an existing LAS or LAZ file.")
            return None
        if mode == "folder" and not in_path.is_dir():
            QMessageBox.warning(self, "Invalid input folder", "Choose an existing folder.")
            return None
        Path(output_path).mkdir(parents=True, exist_ok=True)
        return mode, input_path, settings

    def _set_running_state(self, running: bool) -> None:
        self.run_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        self.settings_panel.setEnabled(not running)
        self.input_button.setEnabled(not running)
        self.output_button.setEnabled(not running)
        self.mode_combo.setEnabled(not running)

    def _request_interrupt(self) -> None:
        if self.worker is None or self._interrupt_requested:
            return
        self._interrupt_requested = True
        self.status_label.setText("Interrupt requested")
        self.summary_label.setText("Waiting for active tasks to reach a safe checkpoint.")
        self._append_log("Interrupt requested. Pending tasks will be cancelled and active tasks will stop at the next safe checkpoint.")
        self.worker.request_cancel()

    def _start_processing(self) -> None:
        payload = self._validate()
        if payload is None:
            return
        mode, input_path, settings = payload
        self._interrupt_requested = False
        self.stop_button.setText("Interrupt Run")
        self.log_box.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setRange(0, 0 if mode == "single" else 1)
        self.status_label.setText("Preparing run...")
        self.summary_label.setText("Building task queue.")
        self._initialize_timing_state(mode)
        self._set_running_state(True)

        self.worker_thread = QThread(self)
        self.worker = ProcessingWorker(
            mode=mode,
            input_path=input_path,
            output_dir=self.output_edit.text().strip(),
            settings=settings,
        )
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._handle_progress)
        self.worker.log.connect(self._append_log)
        self.worker.stage_status.connect(self._handle_stage_status)
        self.worker.finished.connect(self._handle_finished)
        self.worker.cancelled.connect(self._handle_cancelled)
        self.worker.failed.connect(self._handle_failed)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.cancelled.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    def _handle_progress(self, completed: int, total: int, current_name: str) -> None:
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(completed)
        if self._run_started_at is not None:
            self._batch_total = total
            self._batch_completed = completed
        if current_name == COMBINE_PROGRESS_LABEL:
            self._combine_in_progress = True
            self.status_label.setText("Combining batch outputs...")
            self._update_timing_label()
            return
        if self._run_started_at is not None:
            self._combine_in_progress = False
            stamp = time.perf_counter()
            if not self._progress_history or self._progress_history[-1][1] != completed:
                self._progress_history.append((stamp, completed))
        self.status_label.setText(f"Processed {completed}/{total}: {current_name}")
        self._update_timing_label()

    def _handle_stage_status(self, text: str) -> None:
        if self._current_run_mode == "single" and text:
            self.status_label.setText(text)

    def _handle_finished(self, results: list[dict]) -> None:
        self._interrupt_requested = False
        self._timing_timer.stop()
        total_files = len(results)
        total_detections = sum(output["tree_count"] for result in results for output in result["outputs"])
        skipped_algorithms = sum(
            1 for result in results for output in result["outputs"] if output.get("skipped")
        )
        skipped_rasters = sum(len(result.get("skipped_rasters") or {}) for result in results)
        error_count = sum(len(result.get("errors") or []) for result in results)
        failed_files = sum(1 for result in results if result.get("failed"))
        algorithms = sorted(
            {
                output["name"]
                for result in results
                for output in result["outputs"]
            }
        )
        self.progress_bar.setValue(self.progress_bar.maximum())
        self.status_label.setText("Completed")
        self._combine_in_progress = False
        self._update_timing_label(final_state="completed")
        algo_text = ", ".join(ALGORITHM_LABELS.get(name, name) for name in algorithms) if algorithms else "none"
        self.summary_label.setText(
            f"Files processed: {total_files}\nDetections available: {total_detections}\nSkipped algorithms: {skipped_algorithms} | Skipped rasters: {skipped_rasters}\nErrors: {error_count} | Failed files: {failed_files}\nAlgorithms: {algo_text}"
        )
        self._append_log("Run completed.")
        self._set_running_state(False)
        self.stop_button.setText("Interrupt Run")
        self.worker = None
        self.worker_thread = None

    def _handle_cancelled(self, results: list[dict]) -> None:
        self._interrupt_requested = False
        self._timing_timer.stop()
        total_files = len(results)
        total_detections = sum(output["tree_count"] for result in results for output in result["outputs"])
        skipped_algorithms = sum(
            1 for result in results for output in result["outputs"] if output.get("skipped")
        )
        skipped_rasters = sum(len(result.get("skipped_rasters") or {}) for result in results)
        error_count = sum(len(result.get("errors") or []) for result in results)
        failed_files = sum(1 for result in results if result.get("failed"))
        algorithms = sorted(
            {
                output["name"]
                for result in results
                for output in result["outputs"]
            }
        )
        self.status_label.setText("Interrupted")
        self._combine_in_progress = False
        self._update_timing_label(final_state="cancelled")
        algo_text = ", ".join(ALGORITHM_LABELS.get(name, name) for name in algorithms) if algorithms else "none"
        self.summary_label.setText(
            f"Run interrupted after {total_files} file(s).\nDetections available: {total_detections}\nSkipped algorithms: {skipped_algorithms} | Skipped rasters: {skipped_rasters}\nErrors: {error_count} | Failed files: {failed_files}\nAlgorithms: {algo_text}"
        )
        self._append_log("Run interrupted.")
        self._set_running_state(False)
        self.stop_button.setText("Interrupt Run")
        self.worker = None
        self.worker_thread = None

    def _handle_failed(self, error_text: str) -> None:
        self._interrupt_requested = False
        self._timing_timer.stop()
        self.status_label.setText("Run failed")
        self._combine_in_progress = False
        self._update_timing_label(final_state="failed")
        self.summary_label.setText("See the processing log for details.")
        self._append_log(error_text)
        QMessageBox.critical(self, "Processing failed", error_text.splitlines()[-1] if error_text else "Unknown error")
        self._set_running_state(False)
        self.stop_button.setText("Interrupt Run")
        self.worker = None
        self.worker_thread = None

    def _append_log(self, text: str) -> None:
        self.log_box.append(text)
