from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from math import ceil
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import mkdtemp
import time
from typing import Callable

import laspy
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates

from .models import PointCloudTile, ProcessingSettings, RasterGrid


GROUND_CLASSES = {2}
VEGETATION_CLASSES = {3, 4, 5}
EXCLUDED_SURFACE_CLASSES = {6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}
REQUIRED_PDAL_DRIVERS = {
    "filters.outlier",
    "filters.smrf",
    "filters.hag_nn",
    "readers.las",
    "writers.las",
}


StageCallback = Callable[[str, str, str | None], None]


@dataclass(slots=True)
class PreparedTile:
    tile: PointCloudTile
    normalized_heights: np.ndarray
    ground: RasterGrid
    dem: RasterGrid
    dsm: RasterGrid
    chm: RasterGrid
    exclusion_mask: np.ndarray
    support_mask: np.ndarray
    canopy_candidate_mask: np.ndarray
    analysis_point_mask: np.ndarray
    analysis_rows: np.ndarray
    analysis_cols: np.ndarray
    class_aware_mode: bool
    classification_audit: dict[str, object]


def _emit_stage(
    stage_callback: StageCallback | None,
    stage: str,
    message: str,
    algorithm_name: str | None = None,
) -> None:
    if stage_callback is not None:
        stage_callback(stage, message, algorithm_name)


def _read_optional_dimension(las: laspy.LasData, *names: str) -> np.ndarray | None:
    for name in names:
        if hasattr(las, name):
            try:
                return np.asarray(getattr(las, name))
            except Exception:
                pass
        try:
            if name in las.point_format.dimension_names:
                return np.asarray(las[name])
        except Exception:
            pass
    return None


def read_lidar_file(path: Path, source_path: Path | None = None) -> PointCloudTile:
    las = laspy.read(path)
    classification = _read_optional_dimension(las, "classification")
    return_number = _read_optional_dimension(las, "return_number")
    number_of_returns = _read_optional_dimension(las, "number_of_returns")
    height_above_ground = _read_optional_dimension(las, "HeightAboveGround", "height_above_ground")
    crs = None
    try:
        crs = las.header.parse_crs()
    except Exception:
        crs = None
    x = np.asarray(las.x, dtype=float)
    y = np.asarray(las.y, dtype=float)
    z = np.asarray(las.z, dtype=float)
    bounds = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    return PointCloudTile(
        path=source_path or path,
        x=x,
        y=y,
        z=z,
        classification=np.asarray(classification) if classification is not None else None,
        return_number=np.asarray(return_number) if return_number is not None else None,
        number_of_returns=np.asarray(number_of_returns) if number_of_returns is not None else None,
        height_above_ground=np.asarray(height_above_ground, dtype=float) if height_above_ground is not None else None,
        crs=crs,
        bounds=bounds,
    )


def _pdal_pipeline_definition(input_path: Path, output_path: Path) -> list[object]:
    return [
        str(input_path),
        {"type": "filters.outlier", "method": "statistical", "mean_k": 12, "multiplier": 2.5},
        {"type": "filters.smrf", "window": 16.0, "slope": 0.2, "threshold": 0.45, "scalar": 1.25},
        {"type": "filters.hag_nn"},
        {"type": "writers.las", "filename": str(output_path), "compression": "false", "extra_dims": "all"},
    ]


def _normalize_pdal_executable(path_like: str | Path | None) -> Path | None:
    if path_like is None:
        return None
    text = str(path_like).strip()
    if not text:
        return None
    candidate = Path(text).expanduser()
    try:
        candidate = candidate.resolve(strict=False)
    except Exception:
        candidate = candidate.absolute()
    return candidate


def _resolve_pdal_cli_from_path() -> Path | None:
    pdal_exe = shutil.which("pdal")
    return Path(pdal_exe) if pdal_exe else None


def _pdal_subprocess_env(pdal_executable: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    if pdal_executable is None:
        return env
    parent = str(pdal_executable.parent)
    current_path = env.get("PATH", "")
    env["PATH"] = parent if not current_path else f"{parent}{os.pathsep}{current_path}"
    return env


def _extract_pdal_version(output: str) -> str | None:
    for line in output.splitlines():
        text = line.strip()
        if text.lower().startswith("pdal "):
            return text
    return None


def _required_driver_check(drivers_output: str) -> tuple[bool, list[str]]:
    missing = sorted(driver for driver in REQUIRED_PDAL_DRIVERS if driver not in drivers_output)
    return not missing, missing


def _write_validation_las(path: Path) -> None:
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [0.01, 0.01, 0.01]
    header.offsets = [0.0, 0.0, 0.0]
    las = laspy.LasData(header)

    grid_x, grid_y = np.meshgrid(np.arange(0.0, 10.0, 1.0), np.arange(0.0, 10.0, 1.0))
    ground_x = grid_x.ravel()
    ground_y = grid_y.ravel()
    ground_z = np.zeros_like(ground_x, dtype=float)

    canopy_x = np.array([4.5, 5.0, 5.5, 4.8, 5.2], dtype=float)
    canopy_y = np.array([4.5, 5.0, 5.5, 5.2, 4.8], dtype=float)
    canopy_z = np.array([10.0, 12.5, 11.0, 9.5, 10.8], dtype=float)

    las.x = np.concatenate([ground_x, canopy_x])
    las.y = np.concatenate([ground_y, canopy_y])
    las.z = np.concatenate([ground_z, canopy_z])
    las.classification = np.concatenate(
        [
            np.full(ground_x.shape, 2, dtype=np.uint8),
            np.full(canopy_x.shape, 5, dtype=np.uint8),
        ]
    )
    las.write(path)


def _cleanup_temp_root(path: Path) -> None:
    for _ in range(6):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.2)
    # Leave the directory in place rather than failing a successful PDAL run.


def _run_pdal_smoke_test(
    *,
    backend: str,
    executable_path: Path | None = None,
) -> dict[str, object]:
    temp_root = Path(mkdtemp(prefix="treemapper_pdal_validate_"))
    try:
        input_path = temp_root / "validation_input.las"
        output_path = temp_root / "validation_output.las"
        pipeline_path = temp_root / "validation_pipeline.json"
        _write_validation_las(input_path)
        pipeline_json = json.dumps(_pdal_pipeline_definition(input_path, output_path))
        if backend == "python":
            _run_pdal_pipeline_python(pipeline_json)
        elif backend == "cli":
            if executable_path is None:
                raise RuntimeError("CLI smoke test requires a PDAL executable path.")
            _run_pdal_pipeline_cli(pipeline_json, pipeline_path, executable_path)
        else:
            raise ValueError(f"Unsupported PDAL backend: {backend}")
        if not output_path.exists():
            raise RuntimeError("PDAL smoke test did not produce an output LAS file.")
        refined = read_lidar_file(output_path)
        if refined.height_above_ground is None:
            raise RuntimeError("PDAL smoke test output did not include HeightAboveGround support.")
        return {
            "point_count": int(refined.x.size),
            "height_above_ground": True,
        }
    finally:
        _cleanup_temp_root(temp_root)


def _run_pdal_pipeline_python(pipeline_json: str) -> None:
    module = importlib.import_module("pdal")
    pipeline = module.Pipeline(pipeline_json)
    pipeline.execute()


def _run_pdal_pipeline_cli(pipeline_json: str, pipeline_path: Path, pdal_executable: Path) -> None:
    pipeline_path.write_text(pipeline_json, encoding="utf-8")
    completed = subprocess.run(
        [str(pdal_executable), "pipeline", str(pipeline_path)],
        check=False,
        capture_output=True,
        text=True,
        env=_pdal_subprocess_env(pdal_executable),
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(detail or "PDAL pipeline execution failed.")


def validate_pdal_backend(
    preferred_executable: str | None = None,
    *,
    smoke_test: bool = True,
) -> dict[str, object]:
    result: dict[str, object] = {
        "available": False,
        "backend": None,
        "source": None,
        "version": None,
        "reason": None,
        "executable_path": None,
        "required_drivers": sorted(REQUIRED_PDAL_DRIVERS),
        "smoke_test_requested": smoke_test,
    }
    explicit_path = _normalize_pdal_executable(preferred_executable)
    if preferred_executable and explicit_path is None:
        result["source"] = "explicit_path"
        result["reason"] = "The selected PDAL executable path is empty or invalid."
        return result

    if explicit_path is not None:
        if not explicit_path.exists() or not explicit_path.is_file():
            result["source"] = "explicit_path"
            result["executable_path"] = str(explicit_path)
            result["reason"] = f"PDAL executable was not found: {explicit_path}"
            return result
        version_run = subprocess.run(
            [str(explicit_path), "--version"],
            check=False,
            capture_output=True,
            text=True,
            env=_pdal_subprocess_env(explicit_path),
        )
        if version_run.returncode != 0:
            detail = (version_run.stderr or version_run.stdout or "").strip()
            result["source"] = "explicit_path"
            result["executable_path"] = str(explicit_path)
            result["reason"] = detail or "PDAL version check failed."
            return result
        drivers_run = subprocess.run(
            [str(explicit_path), "--drivers"],
            check=False,
            capture_output=True,
            text=True,
            env=_pdal_subprocess_env(explicit_path),
        )
        if drivers_run.returncode != 0:
            detail = (drivers_run.stderr or drivers_run.stdout or "").strip()
            result["source"] = "explicit_path"
            result["executable_path"] = str(explicit_path)
            result["reason"] = detail or "PDAL driver inspection failed."
            return result
        drivers_text = f"{drivers_run.stdout}\n{drivers_run.stderr or ''}"
        drivers_ok, missing = _required_driver_check(drivers_text)
        if not drivers_ok:
            result["source"] = "explicit_path"
            result["executable_path"] = str(explicit_path)
            result["version"] = _extract_pdal_version(f"{version_run.stdout}\n{version_run.stderr or ''}")
            result["missing_drivers"] = missing
            result["reason"] = "PDAL is missing required filters or readers/writers."
            return result
        smoke_details: dict[str, object] = {}
        if smoke_test:
            try:
                smoke_details = _run_pdal_smoke_test(backend="cli", executable_path=explicit_path)
            except Exception as exc:
                result["source"] = "explicit_path"
                result["executable_path"] = str(explicit_path)
                result["version"] = _extract_pdal_version(f"{version_run.stdout}\n{version_run.stderr or ''}")
                result["reason"] = f"PDAL smoke test failed: {exc}"
                return result
        result.update(
            {
                "available": True,
                "backend": "cli",
                "source": "explicit_path",
                "version": _extract_pdal_version(f"{version_run.stdout}\n{version_run.stderr or ''}"),
                "executable_path": str(explicit_path),
                "missing_drivers": [],
                "smoke_test_passed": smoke_test,
            }
        )
        result.update(smoke_details)
        return result

    try:
        module = importlib.import_module("pdal")
    except Exception as module_exc:
        module = None
        module_error = str(module_exc)
    else:
        module_error = None
        smoke_details = {}
        if smoke_test:
            try:
                smoke_details = _run_pdal_smoke_test(backend="python")
            except Exception as exc:
                module_error = f"PDAL Python module smoke test failed: {exc}"
            else:
                result.update(
                    {
                        "available": True,
                        "backend": "python",
                        "source": "python_module",
                        "version": getattr(module, "__version__", None),
                        "executable_path": None,
                        "missing_drivers": [],
                        "smoke_test_passed": True,
                    }
                )
                result.update(smoke_details)
                return result
        else:
            result.update(
                {
                    "available": True,
                    "backend": "python",
                    "source": "python_module",
                    "version": getattr(module, "__version__", None),
                    "executable_path": None,
                    "missing_drivers": [],
                    "smoke_test_passed": False,
                }
            )
            return result

    path_cli = _resolve_pdal_cli_from_path()
    if path_cli is None:
        result["source"] = "auto"
        result["reason"] = module_error or "No PDAL backend was available."
        return result

    version_run = subprocess.run(
        [str(path_cli), "--version"],
        check=False,
        capture_output=True,
        text=True,
        env=_pdal_subprocess_env(path_cli),
    )
    if version_run.returncode != 0:
        detail = (version_run.stderr or version_run.stdout or "").strip()
        result["source"] = "path"
        result["executable_path"] = str(path_cli)
        result["reason"] = detail or module_error or "PDAL version check failed."
        return result
    drivers_run = subprocess.run(
        [str(path_cli), "--drivers"],
        check=False,
        capture_output=True,
        text=True,
        env=_pdal_subprocess_env(path_cli),
    )
    if drivers_run.returncode != 0:
        detail = (drivers_run.stderr or drivers_run.stdout or "").strip()
        result["source"] = "path"
        result["executable_path"] = str(path_cli)
        result["reason"] = detail or module_error or "PDAL driver inspection failed."
        return result
    drivers_text = f"{drivers_run.stdout}\n{drivers_run.stderr or ''}"
    drivers_ok, missing = _required_driver_check(drivers_text)
    if not drivers_ok:
        result["source"] = "path"
        result["version"] = _extract_pdal_version(f"{version_run.stdout}\n{version_run.stderr or ''}")
        result["executable_path"] = str(path_cli)
        result["missing_drivers"] = missing
        result["reason"] = "PDAL executable on PATH is missing required filters or readers/writers."
        return result
    smoke_details = {}
    if smoke_test:
        try:
            smoke_details = _run_pdal_smoke_test(backend="cli", executable_path=path_cli)
        except Exception as exc:
            result["source"] = "path"
            result["executable_path"] = str(path_cli)
            result["version"] = _extract_pdal_version(f"{version_run.stdout}\n{version_run.stderr or ''}")
            result["reason"] = f"PDAL smoke test failed: {exc}"
            return result
    result.update(
        {
            "available": True,
            "backend": "cli",
            "source": "path",
            "version": _extract_pdal_version(f"{version_run.stdout}\n{version_run.stderr or ''}"),
            "executable_path": str(path_cli),
            "missing_drivers": [],
            "smoke_test_passed": smoke_test,
        }
    )
    result.update(smoke_details)
    if module_error:
        result["fallback_note"] = module_error
    return result


def _load_lidar_tile(
    path: Path,
    settings: ProcessingSettings,
    stage_callback: StageCallback | None = None,
) -> tuple[PointCloudTile, dict[str, object]]:
    pdal_refinement: dict[str, object] = {
        "requested": bool(settings.use_pdal_refinement),
        "used": False,
        "backend": None,
        "source": None,
        "requested_executable_path": settings.pdal_executable_path or None,
        "executable_path": None,
        "reason": None,
    }
    if not settings.use_pdal_refinement:
        _emit_stage(stage_callback, "run", "Reading input LAS/LAZ tile")
        tile = read_lidar_file(path)
        _emit_stage(stage_callback, "run", "Loaded input LAS/LAZ tile")
        return tile, pdal_refinement

    _emit_stage(stage_callback, "pdal", "PDAL refinement requested")

    temp_root = Path(mkdtemp(prefix="treemapper_pdal_"))
    try:
        output_path = temp_root / "refined.las"
        pipeline_path = temp_root / "pipeline.json"
        pipeline_json = json.dumps(_pdal_pipeline_definition(path, output_path))
        backend = None
        source = None
        errors: list[str] = []

        explicit_executable = _normalize_pdal_executable(settings.pdal_executable_path)
        if settings.pdal_executable_path.strip():
            if explicit_executable is None or not explicit_executable.exists() or not explicit_executable.is_file():
                errors.append(
                    f"Explicit PDAL executable was not found: {settings.pdal_executable_path.strip()}"
                )
                _emit_stage(
                    stage_callback,
                    "pdal",
                    "Configured PDAL executable was not found; trying fallback backends",
                )
            else:
                try:
                    _emit_stage(
                        stage_callback,
                        "pdal",
                        "Running PDAL refinement pipeline via configured executable",
                    )
                    _run_pdal_pipeline_cli(pipeline_json, pipeline_path, explicit_executable)
                    backend = "cli"
                    source = "explicit_path"
                    pdal_refinement["executable_path"] = str(explicit_executable)
                except Exception as explicit_exc:
                    errors.append(f"Explicit CLI backend failed: {explicit_exc}")
                    _emit_stage(
                        stage_callback,
                        "pdal",
                        "Configured PDAL executable failed; trying fallback backends",
                    )

        if backend is None:
            try:
                _emit_stage(stage_callback, "pdal", "Trying Python PDAL backend")
                _run_pdal_pipeline_python(pipeline_json)
                backend = "python"
                source = "python_module"
            except Exception as python_exc:
                errors.append(f"Python backend failed: {python_exc}")
                _emit_stage(stage_callback, "pdal", "Python PDAL backend failed")

        if backend is None:
            path_executable = _resolve_pdal_cli_from_path()
            if path_executable is None:
                errors.append("PDAL executable was not found in PATH.")
                _emit_stage(stage_callback, "pdal", "PDAL executable was not found on PATH")
            else:
                try:
                    _emit_stage(stage_callback, "pdal", "Running PDAL refinement pipeline via PATH executable")
                    _run_pdal_pipeline_cli(pipeline_json, pipeline_path, path_executable)
                    backend = "cli"
                    source = "path"
                    pdal_refinement["executable_path"] = str(path_executable)
                except Exception as cli_exc:
                    errors.append(f"PATH CLI backend failed: {cli_exc}")
                    _emit_stage(stage_callback, "pdal", "PDAL executable on PATH failed")

        if backend is None:
            pdal_refinement["reason"] = "PDAL refinement was unavailable or failed. " + " ".join(errors)
            _emit_stage(stage_callback, "pdal", "PDAL refinement unavailable; falling back to direct LAS/LAZ read")
            _emit_stage(stage_callback, "run", "Reading input LAS/LAZ tile")
            tile = read_lidar_file(path)
            _emit_stage(stage_callback, "run", "Loaded input LAS/LAZ tile without PDAL refinement")
            return tile, pdal_refinement

        if not output_path.exists():
            pdal_refinement["reason"] = "PDAL refinement did not produce an output LAS file."
            _emit_stage(stage_callback, "pdal", "PDAL refinement did not produce an output; falling back to direct LAS/LAZ read")
            _emit_stage(stage_callback, "run", "Reading input LAS/LAZ tile")
            tile = read_lidar_file(path)
            _emit_stage(stage_callback, "run", "Loaded input LAS/LAZ tile without PDAL refinement")
            return tile, pdal_refinement

        tile = read_lidar_file(output_path, source_path=path)
        pdal_refinement["used"] = True
        pdal_refinement["backend"] = backend
        pdal_refinement["source"] = source
        pdal_refinement["point_count"] = int(tile.x.size)
        backend_message = "PDAL refinement completed"
        if source == "explicit_path":
            backend_message += " via configured executable"
        elif source == "python_module":
            backend_message += " via Python backend"
        elif source == "path":
            backend_message += " via PATH executable"
        _emit_stage(stage_callback, "pdal", backend_message)
        _emit_stage(stage_callback, "run", "Loaded refined LAS/LAZ tile")
        return tile, pdal_refinement
    finally:
        _cleanup_temp_root(temp_root)


def fill_nan_nearest(data: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    if not np.isnan(data).any():
        return data
    valid = ~np.isnan(data)
    if not valid.any():
        return np.full_like(data, fallback, dtype=float)
    indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = data[tuple(indices)]
    return filled


def fill_nan_linear_then_nearest(data: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    if not np.isnan(data).any():
        return data
    valid = ~np.isnan(data)
    if not valid.any():
        return np.full_like(data, fallback, dtype=float)
    rows, cols = data.shape
    row_grid, col_grid = np.mgrid[0:rows, 0:cols]
    filled = data.copy()
    if int(valid.sum()) >= 3:
        try:
            linear = griddata(
                np.column_stack((row_grid[valid], col_grid[valid])),
                data[valid],
                np.column_stack((row_grid[~valid], col_grid[~valid])),
                method="linear",
            )
            if linear is not None:
                filled[~valid] = linear
        except Exception:
            pass
    return fill_nan_nearest(filled, fallback=fallback)


def _grid_shape(bounds: tuple[float, float, float, float], resolution: float) -> tuple[int, int]:
    xmin, ymin, xmax, ymax = bounds
    cols = int(np.ceil((xmax - xmin) / resolution)) + 1
    rows = int(np.ceil((ymax - ymin) / resolution)) + 1
    return rows, cols


def _point_indices(
    x: np.ndarray,
    y: np.ndarray,
    bounds: tuple[float, float, float, float],
    resolution: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    xmin, ymin, _, _ = bounds
    rows, cols = _grid_shape(bounds, resolution)
    row_idx = np.floor((y - ymin) / resolution).astype(int)
    col_idx = np.floor((x - xmin) / resolution).astype(int)
    row_idx = np.clip(row_idx, 0, rows - 1)
    col_idx = np.clip(col_idx, 0, cols - 1)
    return row_idx, col_idx, rows, cols


def _grid_minimum(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bounds: tuple[float, float, float, float],
    resolution: float,
) -> RasterGrid:
    xmin, ymin, _, _ = bounds
    row_idx, col_idx, rows, cols = _point_indices(x, y, bounds, resolution)
    grid = np.full((rows, cols), np.inf, dtype=float)
    np.minimum.at(grid, (row_idx, col_idx), z)
    grid[~np.isfinite(grid)] = np.nan
    fallback = float(np.nanmin(grid)) if np.isfinite(grid).any() else 0.0
    filled = fill_nan_linear_then_nearest(grid, fallback=fallback)
    return RasterGrid(
        data=filled.astype(np.float32, copy=False),
        xmin=xmin,
        ymin=ymin,
        resolution=resolution,
        mask=np.ones((rows, cols), dtype=bool),
    )


def _grid_maximum(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bounds: tuple[float, float, float, float],
    resolution: float,
    smooth_sigma: float,
    fill_mask: np.ndarray | None = None,
) -> tuple[RasterGrid, np.ndarray, np.ndarray]:
    xmin, ymin, _, _ = bounds
    row_idx, col_idx, rows, cols = _point_indices(x, y, bounds, resolution)
    grid = np.full((rows, cols), -np.inf, dtype=float)
    np.maximum.at(grid, (row_idx, col_idx), z)
    valid_mask = np.isfinite(grid)
    grid[~valid_mask] = np.nan
    fallback = float(np.nanmax(grid)) if np.isfinite(grid).any() else 0.0
    if fill_mask is None:
        filled = fill_nan_nearest(grid, fallback=fallback)
    else:
        constrained = np.where(fill_mask, grid, np.nan)
        filled = fill_nan_linear_then_nearest(constrained, fallback=0.0)
        filled = np.where(fill_mask, filled, 0.0)
    if smooth_sigma > 0.0:
        output = gaussian_filter(filled, sigma=smooth_sigma, mode="nearest")
    else:
        output = filled
    if fill_mask is not None:
        output = np.where(fill_mask, output, 0.0)
    return (
        RasterGrid(
            data=output.astype(np.float32, copy=False),
            xmin=xmin,
            ymin=ymin,
            resolution=resolution,
            mask=np.ones((rows, cols), dtype=bool),
        ),
        row_idx,
        col_idx,
    )


def _sample_raster(raster: RasterGrid, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    rows = (y - raster.ymin) / raster.resolution
    cols = (x - raster.xmin) / raster.resolution
    coords = np.vstack([rows, cols])
    return map_coordinates(raster.data, coords, order=1, mode="nearest")


def _resample_raster_to_grid(
    raster: RasterGrid,
    bounds: tuple[float, float, float, float],
    resolution: float,
    mask: np.ndarray | None = None,
) -> RasterGrid:
    xmin, ymin, _, _ = bounds
    rows, cols = _grid_shape(bounds, resolution)
    row_idx, col_idx = np.indices((rows, cols))
    xs = xmin + (col_idx + 0.5) * resolution
    ys = ymin + (row_idx + 0.5) * resolution
    data = _sample_raster(raster, xs.ravel(), ys.ravel()).reshape(rows, cols)
    output_mask = mask if mask is not None else np.ones((rows, cols), dtype=bool)
    return RasterGrid(data=data, xmin=xmin, ymin=ymin, resolution=resolution, mask=output_mask)


def estimate_ground_surface(tile: PointCloudTile, settings: ProcessingSettings) -> RasterGrid:
    x = tile.x
    y = tile.y
    z = tile.z
    if settings.use_ground_classification and tile.classification is not None:
        ground_mask = np.isin(tile.classification, tuple(GROUND_CLASSES))
    else:
        ground_mask = np.zeros_like(z, dtype=bool)
    if ground_mask.sum() < max(200, int(0.01 * z.size)):
        z_threshold = float(np.percentile(z, 5))
        ground_mask = z <= z_threshold
    return _grid_minimum(
        x=x[ground_mask],
        y=y[ground_mask],
        z=z[ground_mask],
        bounds=tile.bounds,
        resolution=settings.ground_resolution,
    )


def normalize_heights(tile: PointCloudTile, ground: RasterGrid) -> np.ndarray:
    if tile.height_above_ground is not None and tile.height_above_ground.shape == tile.z.shape:
        normalized = np.nan_to_num(
            tile.height_above_ground.astype(float, copy=False),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        return np.clip(normalized, 0.0, None)
    sampled_ground = _sample_raster(ground, tile.x, tile.y)
    normalized = tile.z - sampled_ground
    return np.clip(normalized, 0.0, None)


def build_dsm(tile: PointCloudTile, settings: ProcessingSettings) -> RasterGrid:
    dsm, _, _ = _grid_maximum(
        x=tile.x,
        y=tile.y,
        z=tile.z,
        bounds=tile.bounds,
        resolution=settings.chm_resolution,
        smooth_sigma=0.0,
    )
    return dsm


def _class_counts(classification: np.ndarray | None) -> dict[str, int]:
    if classification is None or classification.size == 0:
        return {}
    codes, counts = np.unique(classification.astype(int, copy=False), return_counts=True)
    return {str(int(code)): int(count) for code, count in zip(codes.tolist(), counts.tolist(), strict=False)}


def _point_ratio_mask(
    tile: PointCloudTile,
    grid: RasterGrid,
    point_mask: np.ndarray,
    ratio_threshold: float = 0.5,
) -> np.ndarray:
    if point_mask.size == 0 or not point_mask.any():
        return np.zeros_like(grid.data, dtype=bool)
    rows, cols = grid.indices_from_xy(tile.x, tile.y, clip=True)
    flat = rows * grid.data.shape[1] + cols
    match_count = np.zeros(grid.data.size, dtype=np.int32)
    total_count = np.zeros(grid.data.size, dtype=np.int32)
    np.add.at(match_count, flat, point_mask.astype(np.int32))
    np.add.at(total_count, flat, 1)
    return ((match_count / np.maximum(total_count, 1)) > ratio_threshold).reshape(grid.data.shape)


def _select_canopy_candidates(
    tile: PointCloudTile,
    normalized_heights: np.ndarray,
    settings: ProcessingSettings,
    pdal_refinement: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    total_points = int(tile.z.size)
    vegetation_threshold = max(1000, int(ceil(0.001 * total_points)))
    candidate_height_threshold = max(0.75, min(1.5, settings.min_tree_height * 0.25))
    classification_present = tile.classification is not None
    if classification_present:
        vegetation_mask = np.isin(tile.classification, tuple(VEGETATION_CLASSES))
        hard_excluded_mask = np.isin(tile.classification, tuple(EXCLUDED_SURFACE_CLASSES))
    else:
        vegetation_mask = np.zeros(total_points, dtype=bool)
        hard_excluded_mask = np.zeros(total_points, dtype=bool)

    vegetation_points = int(vegetation_mask.sum())
    vegetation_reliable = classification_present and vegetation_points >= vegetation_threshold
    requested_mode = settings.classification_filter_mode
    applied_mode = requested_mode
    fallback_used = False
    fallback_reason: str | None = None
    suppressed = False

    if requested_mode == "legacy":
        class_mask = ~hard_excluded_mask if classification_present else np.ones(total_points, dtype=bool)
    elif requested_mode == "vegetation_priority":
        if vegetation_reliable:
            class_mask = vegetation_mask
        else:
            class_mask = ~hard_excluded_mask if classification_present else np.ones(total_points, dtype=bool)
            applied_mode = "legacy"
            fallback_used = True
            fallback_reason = "Vegetation classes were unavailable or below the reliability threshold."
    else:
        class_mask = vegetation_mask
        if not vegetation_reliable:
            suppressed = True
            fallback_reason = "Vegetation-only cleanup could not find enough reliable vegetation classes."

    canopy_candidate_mask = class_mask & (normalized_heights >= candidate_height_threshold)
    audit: dict[str, object] = {
        "classification_present": classification_present,
        "class_counts": _class_counts(tile.classification),
        "total_points": total_points,
        "vegetation_threshold_points": vegetation_threshold,
        "candidate_height_threshold": candidate_height_threshold,
        "vegetation_points": vegetation_points,
        "vegetation_fraction": float(vegetation_points / total_points) if total_points else 0.0,
        "vegetation_reliable": vegetation_reliable,
        "hard_excluded_points": int(hard_excluded_mask.sum()),
        "filter_mode_requested": requested_mode,
        "filter_mode_applied": applied_mode,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "suppressed_due_to_missing_vegetation_support": suppressed,
        "pdal_refinement": pdal_refinement,
    }
    return canopy_candidate_mask, hard_excluded_mask, audit


def _legacy_chm(
    tile: PointCloudTile,
    normalized_heights: np.ndarray,
    settings: ProcessingSettings,
    hard_excluded_point_mask: np.ndarray,
) -> tuple[RasterGrid, np.ndarray, np.ndarray]:
    include_mask = (~hard_excluded_point_mask) & (normalized_heights >= 0.0)
    if not include_mask.any():
        include_mask = normalized_heights >= 0.0
    chm, _, _ = _grid_maximum(
        x=tile.x[include_mask],
        y=tile.y[include_mask],
        z=normalized_heights[include_mask],
        bounds=tile.bounds,
        resolution=settings.chm_resolution,
        smooth_sigma=settings.gaussian_sigma,
    )
    exclusion_mask = _point_ratio_mask(tile, chm, hard_excluded_point_mask)
    chm.data = np.where(exclusion_mask, 0.0, chm.data)
    support_mask = ~exclusion_mask
    return chm, exclusion_mask, support_mask


def _class_aware_chm(
    tile: PointCloudTile,
    normalized_heights: np.ndarray,
    settings: ProcessingSettings,
    canopy_candidate_mask: np.ndarray,
    hard_excluded_point_mask: np.ndarray,
) -> tuple[RasterGrid, np.ndarray, np.ndarray]:
    rows, cols = _grid_shape(tile.bounds, settings.chm_resolution)
    xmin, ymin, _, _ = tile.bounds
    if not canopy_candidate_mask.any():
        empty = RasterGrid(
            data=np.zeros((rows, cols), dtype=np.float32),
            xmin=xmin,
            ymin=ymin,
            resolution=settings.chm_resolution,
            mask=np.ones((rows, cols), dtype=bool),
        )
        exclusion_mask = np.ones((rows, cols), dtype=bool)
        support_mask = np.zeros((rows, cols), dtype=bool)
        return empty, exclusion_mask, support_mask

    proto = RasterGrid(
        data=np.zeros((rows, cols), dtype=np.float32),
        xmin=xmin,
        ymin=ymin,
        resolution=settings.chm_resolution,
        mask=np.ones((rows, cols), dtype=bool),
    )
    candidate_rows, candidate_cols = proto.indices_from_xy(
        tile.x[canopy_candidate_mask],
        tile.y[canopy_candidate_mask],
        clip=True,
    )
    support_counts = np.zeros((rows, cols), dtype=np.int32)
    np.add.at(support_counts, (candidate_rows, candidate_cols), 1)
    support_mask = binary_dilation(support_counts > 0, structure=np.ones((3, 3), dtype=bool))
    hard_exclusion_mask = _point_ratio_mask(tile, proto, hard_excluded_point_mask)
    support_mask &= ~hard_exclusion_mask
    chm, _, _ = _grid_maximum(
        x=tile.x[canopy_candidate_mask],
        y=tile.y[canopy_candidate_mask],
        z=normalized_heights[canopy_candidate_mask],
        bounds=tile.bounds,
        resolution=settings.chm_resolution,
        smooth_sigma=settings.gaussian_sigma,
        fill_mask=support_mask,
    )
    exclusion_mask = ~support_mask
    chm.data = np.where(support_mask, chm.data, 0.0)
    return chm, exclusion_mask, support_mask


def prepare_tile(
    path: Path,
    settings: ProcessingSettings,
    stage_callback: StageCallback | None = None,
) -> PreparedTile:
    tile, pdal_refinement = _load_lidar_tile(path, settings, stage_callback=stage_callback)
    _emit_stage(stage_callback, "preprocess", "Estimating ground surface")
    ground = estimate_ground_surface(tile, settings)
    _emit_stage(stage_callback, "preprocess", "Ground surface ready")
    _emit_stage(stage_callback, "preprocess", "Normalizing point heights above ground")
    normalized = normalize_heights(tile, ground)
    _emit_stage(stage_callback, "preprocess", "Height normalization complete")
    _emit_stage(stage_callback, "preprocess", "Generating DSM raster")
    dsm = build_dsm(tile, settings)
    _emit_stage(stage_callback, "preprocess", "DSM raster ready")
    _emit_stage(stage_callback, "preprocess", "Resampling DEM to the CHM grid")
    dem = _resample_raster_to_grid(ground, tile.bounds, settings.chm_resolution)
    _emit_stage(stage_callback, "preprocess", "DEM raster ready")
    canopy_candidate_mask, hard_excluded_point_mask, classification_audit = _select_canopy_candidates(
        tile,
        normalized,
        settings,
        pdal_refinement,
    )
    _emit_stage(
        stage_callback,
        "preprocess",
        (
            "Classification cleanup prepared "
            f"{int(canopy_candidate_mask.sum())} canopy candidate points "
            f"using {classification_audit['filter_mode_applied']} mode"
        ),
    )

    if settings.classification_filter_mode == "legacy":
        _emit_stage(stage_callback, "preprocess", "Generating CHM with legacy interpolation")
        chm, exclusion_mask, support_mask = _legacy_chm(tile, normalized, settings, hard_excluded_point_mask)
    else:
        _emit_stage(stage_callback, "preprocess", "Generating CHM with support-constrained interpolation")
        chm, exclusion_mask, support_mask = _class_aware_chm(
            tile,
            normalized,
            settings,
            canopy_candidate_mask,
            hard_excluded_point_mask,
        )
    _emit_stage(stage_callback, "preprocess", "CHM raster ready")

    analysis_point_mask = normalized > 0.0 if settings.classification_filter_mode == "legacy" else canopy_candidate_mask
    analysis_rows, analysis_cols = chm.indices_from_xy(
        tile.x[analysis_point_mask],
        tile.y[analysis_point_mask],
        clip=True,
    )

    classification_audit["candidate_canopy_points"] = int(canopy_candidate_mask.sum())
    classification_audit["candidate_canopy_fraction"] = (
        float(canopy_candidate_mask.mean()) if canopy_candidate_mask.size else 0.0
    )
    classification_audit["analysis_point_count"] = int(analysis_point_mask.sum())
    classification_audit["support_cell_count"] = int(support_mask.sum())
    classification_audit["support_cell_fraction"] = float(support_mask.mean()) if support_mask.size else 0.0
    classification_audit["support_strategy"] = (
        "support_constrained" if settings.classification_filter_mode != "legacy" else "legacy"
    )
    _emit_stage(stage_callback, "preprocess", "Preprocessing complete")

    return PreparedTile(
        tile=tile,
        normalized_heights=normalized,
        ground=ground,
        dem=dem,
        dsm=dsm,
        chm=chm,
        exclusion_mask=exclusion_mask,
        support_mask=support_mask,
        canopy_candidate_mask=canopy_candidate_mask,
        analysis_point_mask=analysis_point_mask,
        analysis_rows=analysis_rows,
        analysis_cols=analysis_cols,
        class_aware_mode=settings.classification_filter_mode != "legacy",
        classification_audit=classification_audit,
    )
