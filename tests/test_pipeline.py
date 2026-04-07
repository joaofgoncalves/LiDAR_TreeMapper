from __future__ import annotations

import json
from pathlib import Path
import uuid

import laspy
import numpy as np
from pyproj import CRS
import rasterio
import treemapper.pipeline as pipeline_module

from treemapper.models import EnhancedWatershedConfig, HDBSCANConfig, ProcessingSettings
from treemapper.pipeline import process_file


def _make_test_dir(name: str) -> Path:
    root = Path(__file__).resolve().parents[1] / ".test-runs" / f"{name}_{uuid.uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _write_synthetic_las(path: Path) -> None:
    rng = np.random.default_rng(42)
    grid_x, grid_y = np.meshgrid(np.arange(0.0, 60.0, 1.0), np.arange(0.0, 60.0, 1.0))
    ground_x = grid_x.ravel()
    ground_y = grid_y.ravel()
    ground_z = np.zeros_like(ground_x) + rng.normal(0.0, 0.03, size=ground_x.size)

    crowns = []
    for cx, cy, peak, radius in ((15.0, 18.0, 18.0, 5.0), (34.0, 22.0, 23.0, 6.0), (44.0, 42.0, 20.0, 5.5)):
        local_x = rng.uniform(cx - radius, cx + radius, 450)
        local_y = rng.uniform(cy - radius, cy + radius, 450)
        dist = np.hypot(local_x - cx, local_y - cy)
        keep = dist <= radius
        local_x = local_x[keep]
        local_y = local_y[keep]
        local_z = peak * np.exp(-(dist[keep] ** 2) / (2.0 * (radius * 0.55) ** 2))
        local_z += rng.normal(0.0, 0.25, size=local_z.size)
        local_z = np.clip(local_z, 0.5, None)
        crowns.append((local_x, local_y, local_z))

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
    for name in first_by_name:
        assert first_by_name[name].trees_path == second_by_name[name].trees_path
        assert second_by_name[name].execution_seconds == first_by_name[name].execution_seconds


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
