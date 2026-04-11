from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import laspy
import numpy as np
from pyproj import CRS
import rasterio
import treemapper.pipeline as pipeline_module
import geopandas as gpd

from treemapper.models import EnhancedWatershedConfig, HDBSCANConfig, ProcessingSettings, SeedSet, SegmentationResult
from treemapper.pipeline import process_file
from treemapper.preprocessing import prepare_tile


def _make_test_dir(name: str) -> Path:
    root = Path(__file__).resolve().parents[1] / ".test-runs" / f"{name}_{uuid.uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _write_las(path: Path, x: np.ndarray, y: np.ndarray, z: np.ndarray, classification: np.ndarray) -> None:
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [0.01, 0.01, 0.01]
    header.offsets = [0.0, 0.0, 0.0]
    header.add_crs(CRS.from_epsg(32629))
    las = laspy.LasData(header)
    las.x = x
    las.y = y
    las.z = z
    las.classification = classification
    las.write(path)


def _tree_cluster(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    peak: float,
    radius: float,
    count: int = 450,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    local_x = rng.uniform(cx - radius, cx + radius, count)
    local_y = rng.uniform(cy - radius, cy + radius, count)
    dist = np.hypot(local_x - cx, local_y - cy)
    keep = dist <= radius
    local_x = local_x[keep]
    local_y = local_y[keep]
    local_z = peak * np.exp(-(dist[keep] ** 2) / (2.0 * (radius * 0.55) ** 2))
    local_z += rng.normal(0.0, 0.25, size=local_z.size)
    local_z = np.clip(local_z, 0.5, None)
    return local_x, local_y, local_z


def _write_synthetic_las(path: Path) -> None:
    rng = np.random.default_rng(42)
    grid_x, grid_y = np.meshgrid(np.arange(0.0, 60.0, 1.0), np.arange(0.0, 60.0, 1.0))
    ground_x = grid_x.ravel()
    ground_y = grid_y.ravel()
    ground_z = np.zeros_like(ground_x) + rng.normal(0.0, 0.03, size=ground_x.size)

    crowns = [
        _tree_cluster(rng, 15.0, 18.0, 18.0, 5.0),
        _tree_cluster(rng, 34.0, 22.0, 23.0, 6.0),
        _tree_cluster(rng, 44.0, 42.0, 20.0, 5.5),
    ]

    crown_x = np.concatenate([item[0] for item in crowns])
    crown_y = np.concatenate([item[1] for item in crowns])
    crown_z = np.concatenate([item[2] for item in crowns])

    x = np.concatenate([ground_x, crown_x])
    y = np.concatenate([ground_y, crown_y])
    z = np.concatenate([ground_z, crown_z])
    classification = np.concatenate(
        [
            np.full(ground_x.shape, 2, dtype=np.uint8),
            np.full(crown_x.shape, 5, dtype=np.uint8),
        ]
    )
    _write_las(path, x, y, z, classification)


def _write_support_strip_las(path: Path) -> None:
    rng = np.random.default_rng(1234)
    grid_x, grid_y = np.meshgrid(np.arange(0.0, 80.0, 1.0), np.arange(0.0, 60.0, 1.0))
    ground_x = grid_x.ravel()
    ground_y = grid_y.ravel()
    ground_z = rng.normal(0.0, 0.03, size=ground_x.size)
    ground_class = np.full(ground_x.shape, 2, dtype=np.uint8)
    water_strip = (ground_x >= 30.0) & (ground_x <= 38.0)
    ground_class[water_strip] = 9

    left_tree = _tree_cluster(rng, 18.0, 30.0, 18.0, 4.5, count=1400)
    right_tree = _tree_cluster(rng, 50.0, 30.0, 19.0, 4.5, count=1400)

    crown_x = np.concatenate([left_tree[0], right_tree[0]])
    crown_y = np.concatenate([left_tree[1], right_tree[1]])
    crown_z = np.concatenate([left_tree[2], right_tree[2]])
    crown_class = np.full(crown_x.shape, 5, dtype=np.uint8)

    x = np.concatenate([ground_x, crown_x])
    y = np.concatenate([ground_y, crown_y])
    z = np.concatenate([ground_z, crown_z])
    classification = np.concatenate([ground_class, crown_class])
    _write_las(path, x, y, z, classification)


def _write_unknown_structure_las(path: Path) -> None:
    rng = np.random.default_rng(5678)
    grid_x, grid_y = np.meshgrid(np.arange(0.0, 70.0, 1.0), np.arange(0.0, 60.0, 1.0))
    ground_x = grid_x.ravel()
    ground_y = grid_y.ravel()
    ground_z = rng.normal(0.0, 0.03, size=ground_x.size)

    true_tree = _tree_cluster(rng, 18.0, 28.0, 20.0, 4.8, count=1800)
    fake_structure = _tree_cluster(rng, 48.0, 28.0, 22.0, 4.5, count=1800)

    x = np.concatenate([ground_x, true_tree[0], fake_structure[0]])
    y = np.concatenate([ground_y, true_tree[1], fake_structure[1]])
    z = np.concatenate([ground_z, true_tree[2], fake_structure[2]])
    classification = np.concatenate(
        [
            np.full(ground_x.shape, 2, dtype=np.uint8),
            np.full(true_tree[0].shape, 5, dtype=np.uint8),
            np.full(fake_structure[0].shape, 1, dtype=np.uint8),
        ]
    )
    _write_las(path, x, y, z, classification)


def _write_no_vegetation_classes_las(path: Path) -> None:
    rng = np.random.default_rng(9012)
    grid_x, grid_y = np.meshgrid(np.arange(0.0, 60.0, 1.0), np.arange(0.0, 60.0, 1.0))
    ground_x = grid_x.ravel()
    ground_y = grid_y.ravel()
    ground_z = rng.normal(0.0, 0.03, size=ground_x.size)
    classification = np.full(ground_x.shape, 2, dtype=np.uint8)
    water = (ground_x >= 24.0) & (ground_x <= 36.0)
    classification[water] = 9

    noise_x = rng.uniform(8.0, 52.0, 180)
    noise_y = rng.uniform(8.0, 52.0, 180)
    noise_z = rng.uniform(8.0, 14.0, 180)
    noise_class = np.full(noise_x.shape, 7, dtype=np.uint8)

    x = np.concatenate([ground_x, noise_x])
    y = np.concatenate([ground_y, noise_y])
    z = np.concatenate([ground_z, noise_z])
    classes = np.concatenate([classification, noise_class])
    _write_las(path, x, y, z, classes)


def test_pipeline_outputs_files() -> None:
    tmp_path = _make_test_dir("pipeline_outputs")
    lidar_path = tmp_path / "synthetic.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
    )

    summary = process_file(lidar_path, output_dir, settings)

    assert summary.outputs
    assert any(item.tree_count >= 2 for item in summary.outputs)
    for item in summary.outputs:
        assert item.trees_path.exists()
        assert item.execution_seconds is not None
        assert item.execution_seconds >= 0.0
    assert (output_dir / "synthetic__summary.json").exists()
    manifest = json.loads((output_dir / "synthetic__summary.json").read_text(encoding="utf-8"))
    assert all(entry["execution_seconds"] is not None for entry in manifest["outputs"])


def test_pipeline_tree_points_only_skips_crown_exports_and_invalidates_skip_cache() -> None:
    tmp_path = _make_test_dir("pipeline_points_only")
    lidar_path = tmp_path / "synthetic_points_only.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    full_settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
    )
    full_settings.watershed.enabled = False
    full_settings.enhanced_watershed.enabled = False
    full_settings.dalponte.enabled = False
    full_settings.silva.enabled = False
    full_settings.wavelet.enabled = False
    full_settings.hdbscan_3d.enabled = False

    first = process_file(lidar_path, output_dir, full_settings)
    assert len(first.outputs) == 1
    assert first.outputs[0].crowns_path is not None
    assert first.outputs[0].crowns_path.exists()

    points_only_settings = ProcessingSettings.from_dict(full_settings.to_dict())
    points_only_settings.export_tree_points_only = True
    points_only_settings.skip_completed_outputs = True

    second = process_file(lidar_path, output_dir, points_only_settings)

    assert len(second.outputs) == 1
    assert second.outputs[0].skipped is False
    assert second.outputs[0].crowns_path is None
    assert second.outputs[0].trees_path != first.outputs[0].trees_path
    manifest = json.loads((output_dir / "synthetic_points_only__summary.json").read_text(encoding="utf-8"))
    assert manifest["settings"]["export_tree_points_only"] is True
    assert manifest["settings"]["fast_point_only_attributes"] is False
    assert manifest["settings"]["fast_point_only_height_stats"] is False
    assert manifest["outputs"][0]["crowns_path"] is None

    height_stats_settings = ProcessingSettings.from_dict(points_only_settings.to_dict())
    height_stats_settings.fast_point_only_height_stats = True

    third = process_file(lidar_path, output_dir, height_stats_settings)

    assert len(third.outputs) == 1
    assert third.outputs[0].skipped is False
    assert third.outputs[0].crowns_path is None
    assert third.outputs[0].trees_path != second.outputs[0].trees_path
    height_stats_trees = gpd.read_file(third.outputs[0].trees_path)
    assert "crown_area" not in height_stats_trees.columns
    assert "crown_dpth" not in height_stats_trees.columns
    assert "h_p95" in height_stats_trees.columns
    assert "h_mean" in height_stats_trees.columns
    assert third.outputs[0].metadata["postprocess"]["point_attribute_mode"] == "height_stats"
    assert third.outputs[0].metadata["postprocess"]["point_assignment_source"] == "nearest_seed"
    assert third.outputs[0].metadata["crown_segmentation_built"] is False
    height_stats_manifest = json.loads((output_dir / "synthetic_points_only__summary.json").read_text(encoding="utf-8"))
    assert height_stats_manifest["settings"]["fast_point_only_height_stats"] is True
    assert height_stats_manifest["outputs"][0]["metadata"]["postprocess"]["point_attribute_mode"] == "height_stats"

    fast_settings = ProcessingSettings.from_dict(points_only_settings.to_dict())
    fast_settings.fast_point_only_attributes = True

    fourth = process_file(lidar_path, output_dir, fast_settings)

    assert len(fourth.outputs) == 1
    assert fourth.outputs[0].skipped is False
    assert fourth.outputs[0].crowns_path is None
    assert fourth.outputs[0].trees_path != third.outputs[0].trees_path
    fast_trees = gpd.read_file(fourth.outputs[0].trees_path)
    assert "crown_area" not in fast_trees.columns
    assert "h_p95" not in fast_trees.columns
    assert {"algorithm", "source", "tree_id", "tree_h", "pt_count", "geometry"}.issubset(fast_trees.columns)
    timing = fourth.outputs[0].metadata["timing_seconds"]
    for key in (
        "detection",
        "postprocess_total",
        "spatial_outputs",
        "point_metric_assignment",
        "crown_polygon_metrics",
        "geodataframe_build",
        "export",
        "total",
    ):
        assert key in timing
        assert timing[key] >= 0.0
    assert fourth.outputs[0].metadata["postprocess"]["point_attribute_mode"] == "minimal"
    assert fourth.outputs[0].metadata["crown_segmentation_built"] is False
    fast_manifest = json.loads((output_dir / "synthetic_points_only__summary.json").read_text(encoding="utf-8"))
    assert fast_manifest["settings"]["fast_point_only_attributes"] is True
    assert fast_manifest["settings"]["fast_point_only_height_stats"] is False
    assert fast_manifest["outputs"][0]["metadata"]["postprocess"]["point_attribute_mode"] == "minimal"


def test_fast_minimal_mode_requests_seed_only_algorithm_output(monkeypatch) -> None:
    calls: list[bool] = []
    seeds = SeedSet(
        label_ids=np.array([], dtype=int),
        rows=np.array([], dtype=int),
        cols=np.array([], dtype=int),
        xs=np.array([], dtype=float),
        ys=np.array([], dtype=float),
        heights=np.array([], dtype=float),
    )

    def _fake_run(chm, min_tree_height, config, build_polygons: bool = True):
        calls.append(build_polygons)
        return SegmentationResult(name="variable_window", seeds=seeds)

    monkeypatch.setattr("treemapper.pipeline.variable_window.run", _fake_run)
    settings = ProcessingSettings(
        export_tree_points_only=True,
        fast_point_only_attributes=True,
    )

    result = pipeline_module._compute_algorithm_result(
        SimpleNamespace(chm=object()),
        settings,
        "variable_window",
    )

    assert result.name == "variable_window"
    assert calls == [False]

    height_stats_settings = ProcessingSettings(
        export_tree_points_only=True,
        fast_point_only_height_stats=True,
    )
    result = pipeline_module._compute_algorithm_result(
        SimpleNamespace(chm=object()),
        height_stats_settings,
        "variable_window",
    )

    assert result.name == "variable_window"
    assert calls == [False, False]


def test_single_file_algorithm_parallelism_matches_sequential_results() -> None:
    tmp_path = _make_test_dir("pipeline_single_parallel")
    lidar_path = tmp_path / "synthetic_parallel.las"
    sequential_dir = tmp_path / "outputs_sequential"
    parallel_dir = tmp_path / "outputs_parallel"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
        parallel_workers=3,
    )

    sequential = process_file(lidar_path, sequential_dir, settings)
    parallel = process_file(lidar_path, parallel_dir, settings, parallelize_algorithms=True)

    assert [item.name for item in parallel.outputs] == [item.name for item in sequential.outputs]
    sequential_counts = {item.name: item.tree_count for item in sequential.outputs}
    parallel_counts = {item.name: item.tree_count for item in parallel.outputs}
    assert parallel_counts == sequential_counts
    assert all(item.execution_seconds is not None for item in parallel.outputs)
    assert all(item.trees_path.exists() for item in parallel.outputs)


def test_single_file_parallel_mode_handles_zero_detection_outputs() -> None:
    tmp_path = _make_test_dir("pipeline_single_parallel_empty")
    lidar_path = tmp_path / "synthetic_parallel_empty.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=100.0,
        output_format="shapefile",
        parallel_workers=5,
    )

    summary = process_file(lidar_path, output_dir, settings, parallelize_algorithms=True)

    assert [item.name for item in summary.outputs] == settings.enabled_algorithms()
    assert all(item.tree_count == 0 for item in summary.outputs)
    assert all(item.trees_path.exists() for item in summary.outputs)
    assert len(summary.warnings) == len(summary.outputs)


def test_process_file_can_continue_after_algorithm_error(monkeypatch) -> None:
    tmp_path = _make_test_dir("pipeline_continue_algorithm_error")
    lidar_path = tmp_path / "synthetic_continue_algorithm_error.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("synthetic wavelet failure")

    monkeypatch.setattr("treemapper.pipeline.wavelet.run", _boom)
    summary = process_file(lidar_path, output_dir, settings, continue_on_algorithm_errors=True)

    output_names = {item.name for item in summary.outputs}
    assert "wavelet" not in output_names
    assert {"variable_window", "watershed", "dalponte", "silva"}.issubset(output_names)
    assert len(summary.errors) == 1
    assert summary.errors[0]["algorithm"] == "wavelet"
    assert "synthetic wavelet failure" in summary.errors[0]["message"]
    manifest = json.loads((output_dir / "synthetic_continue_algorithm_error__summary.json").read_text(encoding="utf-8"))
    assert len(manifest["errors"]) == 1
    assert manifest["errors"][0]["algorithm"] == "wavelet"


def test_process_file_can_cancel_after_safe_checkpoint(monkeypatch) -> None:
    tmp_path = _make_test_dir("pipeline_cancel_checkpoint")
    lidar_path = tmp_path / "synthetic_cancel_checkpoint.las"
    output_dir = tmp_path / "outputs"
    cancel_flag = tmp_path / "cancel.flag"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
    )

    original_run = pipeline_module.watershed.run

    def _cancel_after_first_algorithm(*args, **kwargs):
        result = original_run(*args, **kwargs)
        cancel_flag.write_text("cancelled\n", encoding="utf-8")
        return result

    monkeypatch.setattr("treemapper.pipeline.watershed.run", _cancel_after_first_algorithm)
    summary = process_file(lidar_path, output_dir, settings, cancel_flag_path=str(cancel_flag))

    assert summary.cancelled is True
    assert [item.name for item in summary.outputs] == ["variable_window"]
    manifest = json.loads((output_dir / "synthetic_cancel_checkpoint__summary.json").read_text(encoding="utf-8"))
    assert manifest["cancelled"] is True


def test_pipeline_optionally_writes_preprocessing_rasters() -> None:
    tmp_path = _make_test_dir("pipeline_rasters")
    lidar_path = tmp_path / "synthetic_rasters.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
        save_dem=True,
        save_dsm=True,
        save_chm=True,
    )

    summary = process_file(lidar_path, output_dir, settings)

    assert set(summary.raster_outputs) == {"dem", "dsm", "chm"}
    for name, path in summary.raster_outputs.items():
        assert path.exists(), name
        with rasterio.open(path) as dataset:
            assert dataset.driver == "GTiff"
            assert dataset.width > 0
            assert dataset.height > 0
            assert dataset.count == 1
            band = dataset.read(1)
            assert np.isfinite(band).all()
            if dataset.nodata is not None:
                assert not np.any(band == dataset.nodata)


def test_class_aware_cleanup_keeps_chm_zero_in_unsupported_water_strip() -> None:
    tmp_path = _make_test_dir("pipeline_support_strip")
    lidar_path = tmp_path / "support_strip.las"
    _write_support_strip_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        classification_filter_mode="vegetation_priority",
        output_format="shapefile",
    )

    prepared = prepare_tile(lidar_path, settings)
    row, col = prepared.chm.indices_from_xy(np.array([34.0]), np.array([30.0]), clip=True)

    assert not prepared.support_mask[row[0], col[0]]
    assert prepared.chm.data[row[0], col[0]] == 0.0
    assert prepared.classification_audit["filter_mode_applied"] == "vegetation_priority"


def test_vegetation_priority_falls_back_cleanly_without_vegetation_classes() -> None:
    tmp_path = _make_test_dir("pipeline_veg_priority_fallback")
    lidar_path = tmp_path / "no_veg_priority.las"
    output_dir = tmp_path / "outputs"
    _write_no_vegetation_classes_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        classification_filter_mode="vegetation_priority",
        output_format="shapefile",
    )
    settings.watershed.enabled = False
    settings.enhanced_watershed.enabled = False
    settings.dalponte.enabled = False
    settings.silva.enabled = False
    settings.wavelet.enabled = False
    settings.hdbscan_3d.enabled = False

    summary = process_file(lidar_path, output_dir, settings)

    assert summary.classification_audit["fallback_used"] is True
    assert summary.classification_audit["filter_mode_applied"] == "legacy"
    assert summary.classification_audit["candidate_canopy_points"] == 0
    assert len(summary.outputs) == 1
    assert summary.outputs[0].tree_count == 0
    assert any("fell back to legacy mode" in warning for warning in summary.warnings)


def test_vegetation_only_returns_zero_when_reliable_vegetation_missing() -> None:
    tmp_path = _make_test_dir("pipeline_veg_only_empty")
    lidar_path = tmp_path / "no_veg_only.las"
    output_dir = tmp_path / "outputs"
    _write_no_vegetation_classes_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        classification_filter_mode="vegetation_only",
        output_format="shapefile",
    )
    settings.watershed.enabled = False
    settings.enhanced_watershed.enabled = False
    settings.dalponte.enabled = False
    settings.silva.enabled = False
    settings.wavelet.enabled = False
    settings.hdbscan_3d.enabled = False

    summary = process_file(lidar_path, output_dir, settings)

    assert summary.classification_audit["filter_mode_applied"] == "vegetation_only"
    assert summary.classification_audit["suppressed_due_to_missing_vegetation_support"] is True
    assert summary.classification_audit["candidate_canopy_points"] == 0
    assert summary.outputs[0].tree_count == 0
    assert any("Vegetation-only cleanup could not find enough reliable vegetation classes" in warning for warning in summary.warnings)


def test_class_aware_variable_window_ignores_unknown_high_object() -> None:
    tmp_path = _make_test_dir("pipeline_unknown_structure")
    lidar_path = tmp_path / "unknown_structure.las"
    legacy_dir = tmp_path / "legacy"
    class_aware_dir = tmp_path / "class_aware"
    _write_unknown_structure_las(lidar_path)

    legacy_settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
    )
    legacy_settings.watershed.enabled = False
    legacy_settings.enhanced_watershed.enabled = False
    legacy_settings.dalponte.enabled = False
    legacy_settings.silva.enabled = False
    legacy_settings.wavelet.enabled = False
    legacy_settings.hdbscan_3d.enabled = False

    class_aware_settings = ProcessingSettings.from_dict(legacy_settings.to_dict())
    class_aware_settings.classification_filter_mode = "vegetation_only"

    legacy_summary = process_file(lidar_path, legacy_dir, legacy_settings)
    class_aware_summary = process_file(lidar_path, class_aware_dir, class_aware_settings)
    manifest = json.loads((class_aware_dir / "unknown_structure__summary.json").read_text(encoding="utf-8"))

    assert legacy_summary.outputs[0].tree_count >= 2
    assert class_aware_summary.outputs[0].tree_count == 1
    assert class_aware_summary.classification_audit["candidate_canopy_points"] > 0
    assert manifest["classification_audit"]["filter_mode_requested"] == "vegetation_only"
    assert manifest["outputs"][0]["metadata"]["postprocess"]["rejected_for_low_candidate_points"] >= 0


def test_class_aware_external_algorithms_respect_candidate_mask() -> None:
    tmp_path = _make_test_dir("pipeline_class_aware_external")
    lidar_path = tmp_path / "class_aware_external.las"
    output_dir = tmp_path / "outputs"
    _write_unknown_structure_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        classification_filter_mode="vegetation_only",
        output_format="shapefile",
        hdbscan_3d=HDBSCANConfig(
            enabled=True,
            min_cluster_size=30,
            min_samples=5,
            z_scale=0.4,
            voxel_z=0.5,
            tile_size=120.0,
            overlap=0.0,
            reach_distance=6.0,
        ),
        enhanced_watershed=EnhancedWatershedConfig(enabled=True, th_single_ret=1.0),
    )
    settings.variable_window.enabled = False
    settings.watershed.enabled = False
    settings.dalponte.enabled = False
    settings.silva.enabled = False
    settings.wavelet.enabled = False

    summary = process_file(lidar_path, output_dir, settings)
    outputs = {item.name: item for item in summary.outputs}

    assert outputs["enhanced_watershed"].tree_count == 1
    assert summary.classification_audit["filter_mode_applied"] == "vegetation_only"
    enhanced_trees = gpd.read_file(outputs["enhanced_watershed"].trees_path)
    hdbscan_trees = gpd.read_file(outputs["hdbscan_3d"].trees_path)
    assert float(enhanced_trees.geometry.x.iloc[0]) < 30.0
    assert not hdbscan_trees.empty
    assert all(float(x) < 30.0 for x in hdbscan_trees.geometry.x)


def test_pipeline_skips_completed_outputs_when_requested() -> None:
    tmp_path = _make_test_dir("pipeline_skip")
    lidar_path = tmp_path / "synthetic_skip.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    base_settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
        save_dem=True,
    )

    first = process_file(lidar_path, output_dir, base_settings)
    files_before = {path.name for path in output_dir.iterdir()}

    skip_settings = ProcessingSettings.from_dict(base_settings.to_dict())
    skip_settings.skip_completed_outputs = True
    second = process_file(lidar_path, output_dir, skip_settings)
    files_after = {path.name for path in output_dir.iterdir()}

    assert files_before == files_after
    assert set(second.skipped_rasters) == {"dem"}
    assert set(second.raster_outputs) == {"dem"}
    assert second.outputs
    assert all(item.skipped for item in second.outputs)
    first_by_name = {item.name: item for item in first.outputs}
    second_by_name = {item.name: item for item in second.outputs}
    assert set(first_by_name) == set(second_by_name)


def test_verbose_stage_events_cover_preprocessing_rasters_and_algorithms() -> None:
    tmp_path = _make_test_dir("pipeline_verbose_stage_events")
    lidar_path = tmp_path / "synthetic_verbose.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
        save_dem=True,
        save_chm=True,
        verbose_processing_log=True,
    )
    settings.watershed.enabled = False
    settings.enhanced_watershed.enabled = False
    settings.dalponte.enabled = False
    settings.silva.enabled = False
    settings.wavelet.enabled = False
    settings.hdbscan_3d.enabled = False

    summary = process_file(lidar_path, output_dir, settings)
    stage_names = {event.stage for event in summary.stage_events}
    messages = [event.message for event in summary.stage_events]

    assert summary.stage_events
    assert {"run", "preprocess", "raster", "algorithm", "export"}.issubset(stage_names)
    assert any("Estimating ground surface" in message for message in messages)
    assert any("Generating DSM raster" in message for message in messages)
    assert any("Saved DEM GeoTIFF" in message for message in messages)
    assert any("Writing Variable Window outputs" in message for message in messages)


def test_verbose_stage_events_include_algorithm_error_context(monkeypatch) -> None:
    tmp_path = _make_test_dir("pipeline_verbose_error_context")
    lidar_path = tmp_path / "synthetic_verbose_error.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
        verbose_processing_log=True,
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("synthetic wavelet failure")

    monkeypatch.setattr("treemapper.pipeline.wavelet.run", _boom)
    summary = process_file(lidar_path, output_dir, settings, continue_on_algorithm_errors=True)

    error_events = [event for event in summary.stage_events if event.stage == "error"]
    assert error_events
    assert any(event.algorithm_name == "wavelet" for event in error_events)
    assert any("synthetic wavelet failure" in event.message for event in error_events)


def test_pipeline_reruns_only_algorithms_with_changed_settings() -> None:
    tmp_path = _make_test_dir("pipeline_partial_skip")
    lidar_path = tmp_path / "synthetic_partial_skip.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    initial_settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
    )
    first = process_file(lidar_path, output_dir, initial_settings)

    rerun_settings = ProcessingSettings.from_dict(initial_settings.to_dict())
    rerun_settings.skip_completed_outputs = True
    rerun_settings.wavelet.response_threshold = 0.25

    second = process_file(lidar_path, output_dir, rerun_settings)
    first_by_name = {item.name: item for item in first.outputs}
    second_by_name = {item.name: item for item in second.outputs}

    for name in ("variable_window", "watershed", "dalponte", "silva"):
        assert second_by_name[name].skipped is True
        assert second_by_name[name].trees_path == first_by_name[name].trees_path
        assert second_by_name[name].execution_seconds == first_by_name[name].execution_seconds

    assert second_by_name["wavelet"].skipped is False
    assert second_by_name["wavelet"].trees_path != first_by_name["wavelet"].trees_path
    assert second_by_name["wavelet"].execution_seconds is not None


def test_pipeline_runs_imported_external_algorithms() -> None:
    tmp_path = _make_test_dir("pipeline_external_algorithms")
    lidar_path = tmp_path / "synthetic_external_algorithms.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
        hdbscan_3d=HDBSCANConfig(enabled=True, min_cluster_size=12, min_samples=3),
        enhanced_watershed=EnhancedWatershedConfig(enabled=True, th_single_ret=1.0),
    )
    settings.variable_window.enabled = False
    settings.watershed.enabled = False
    settings.dalponte.enabled = False
    settings.silva.enabled = False
    settings.wavelet.enabled = False

    summary = process_file(lidar_path, output_dir, settings)
    outputs = {item.name: item for item in summary.outputs}

    assert set(outputs) == {"enhanced_watershed", "hdbscan_3d"}
    assert outputs["enhanced_watershed"].trees_path.exists()
    assert outputs["hdbscan_3d"].trees_path.exists()
    assert outputs["enhanced_watershed"].tree_count >= 1
    assert outputs["hdbscan_3d"].tree_count >= 1
    assert outputs["enhanced_watershed"].execution_seconds is not None
    assert outputs["hdbscan_3d"].execution_seconds is not None


def test_wavelet_defaults_produce_reasonable_tree_count() -> None:
    tmp_path = _make_test_dir("wavelet_defaults")
    lidar_path = tmp_path / "synthetic_wavelet.las"
    output_dir = tmp_path / "outputs"
    _write_synthetic_las(lidar_path)

    settings = ProcessingSettings(
        chm_resolution=0.75,
        ground_resolution=2.0,
        gaussian_sigma=0.8,
        min_tree_height=4.0,
        output_format="shapefile",
    )
    settings.variable_window.enabled = False
    settings.watershed.enabled = False
    settings.enhanced_watershed.enabled = False
    settings.dalponte.enabled = False
    settings.silva.enabled = False
    settings.hdbscan_3d.enabled = False

    summary = process_file(lidar_path, output_dir, settings)
    assert len(summary.outputs) == 1
    assert summary.outputs[0].name == "wavelet"
    assert 2 <= summary.outputs[0].tree_count <= 4
