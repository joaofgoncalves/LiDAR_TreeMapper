from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from dataclasses import asdict
from pathlib import Path
from threading import Lock
import time
import traceback
from typing import Any

from . import __version__
from .algorithms import dalponte, enhanced_watershed, hdbscan_3d, silva, variable_window, wavelet, watershed
from .export import export_algorithm_outputs, export_preprocessing_rasters
from .models import AlgorithmOutputs, JobSummary, ProcessingSettings
from .postprocessing import build_geodataframes
from .preprocessing import prepare_tile
from .utils import safe_stem


ALGORITHM_LABELS = {
    "variable_window": "Variable Window",
    "watershed": "Watershed",
    "enhanced_watershed": "Enhanced Watershed",
    "dalponte": "Dalponte",
    "silva": "Silva",
    "wavelet": "Wavelet",
    "hdbscan_3d": "3D HDBSCAN",
}

ALGORITHM_COMMON_KEYS = (
    "chm_resolution",
    "ground_resolution",
    "gaussian_sigma",
    "min_tree_height",
    "use_ground_classification",
    "output_format",
)

RASTER_SETTING_KEYS = {
    "dem": ("ground_resolution", "chm_resolution", "use_ground_classification"),
    "dsm": ("chm_resolution",),
    "chm": ("ground_resolution", "chm_resolution", "gaussian_sigma", "use_ground_classification"),
}

_EXPORT_LOCK = Lock()


class ProcessingCancelled(Exception):
    pass


def _cancel_requested(cancel_flag_path: str | None) -> bool:
    return bool(cancel_flag_path) and Path(cancel_flag_path).exists()


def _error_record(
    input_path: Path,
    message: str,
    *,
    scope: str,
    algorithm_name: str | None = None,
    traceback_text: str | None = None,
) -> dict[str, Any]:
    return {
        "scope": scope,
        "file": str(input_path),
        "algorithm": algorithm_name,
        "algorithm_label": ALGORITHM_LABELS.get(algorithm_name, algorithm_name) if algorithm_name else None,
        "message": message,
        "traceback": traceback_text,
    }


def _compute_algorithm_result(prepared: Any, settings: ProcessingSettings, algorithm_name: str) -> Any:
    if algorithm_name == "variable_window":
        return variable_window.run(prepared.chm, settings.min_tree_height, settings.variable_window)
    if algorithm_name == "watershed":
        return watershed.run(prepared.chm, settings.min_tree_height, settings.watershed)
    if algorithm_name == "enhanced_watershed":
        return enhanced_watershed.run(prepared, settings.min_tree_height, settings.enhanced_watershed)
    if algorithm_name == "dalponte":
        return dalponte.run(prepared.chm, settings.min_tree_height, settings.dalponte)
    if algorithm_name == "silva":
        return silva.run(prepared.chm, settings.min_tree_height, settings.silva)
    if algorithm_name == "wavelet":
        return wavelet.run(prepared.chm, settings.min_tree_height, settings.wavelet)
    if algorithm_name == "hdbscan_3d":
        return hdbscan_3d.run(prepared, settings.min_tree_height, settings.hdbscan_3d)
    raise KeyError(f"Unsupported algorithm: {algorithm_name}")


def _run_algorithm_workflow(
    prepared: Any,
    input_path: Path,
    output_dir: Path,
    settings: ProcessingSettings,
    algorithm_name: str,
    cancel_flag_path: str | None = None,
) -> tuple[AlgorithmOutputs, str | None]:
    if _cancel_requested(cancel_flag_path):
        raise ProcessingCancelled()
    start = time.perf_counter()
    result = _compute_algorithm_result(prepared, settings, algorithm_name)
    if _cancel_requested(cancel_flag_path):
        raise ProcessingCancelled()
    trees, crowns = build_geodataframes(prepared, result, settings.min_tree_height)
    if _cancel_requested(cancel_flag_path):
        raise ProcessingCancelled()
    with _EXPORT_LOCK:
        if _cancel_requested(cancel_flag_path):
            raise ProcessingCancelled()
        output = export_algorithm_outputs(
            source_path=input_path,
            algorithm_name=result.name,
            output_dir=output_dir,
            output_format=settings.output_format,
            trees_gdf=trees,
            crowns_gdf=crowns,
        )
    output.execution_seconds = round(time.perf_counter() - start, 6)
    warning = None
    if trees.empty:
        warning = f"{ALGORITHM_LABELS[algorithm_name]} workflow did not detect trees."
    return output, warning


def _manifest_path(output_dir: Path, input_path: Path) -> Path:
    return output_dir / f"{safe_stem(input_path)}__summary.json"


def _input_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _load_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _settings_match(manifest_settings: dict[str, Any] | None, settings: ProcessingSettings, keys: tuple[str, ...]) -> bool:
    if manifest_settings is None:
        return False
    current = asdict(settings)
    return all(manifest_settings.get(key) == current.get(key) for key in keys)


def _algorithm_completed(
    manifest: dict[str, Any] | None,
    settings: ProcessingSettings,
    input_path: Path,
    algorithm_name: str,
) -> dict[str, Any] | None:
    if manifest is None or manifest.get("app_version") != __version__:
        return None
    if manifest.get("input_metadata") != _input_metadata(input_path):
        return None
    manifest_settings = manifest.get("settings")
    if not _settings_match(manifest_settings, settings, ALGORITHM_COMMON_KEYS):
        return None
    if manifest_settings.get(algorithm_name) != asdict(getattr(settings, algorithm_name)):
        return None
    for item in manifest.get("outputs", []):
        if item.get("name") != algorithm_name:
            continue
        trees_path = item.get("trees_path")
        if not trees_path or not Path(trees_path).exists():
            return None
        crowns_path = item.get("crowns_path")
        if crowns_path and not Path(crowns_path).exists():
            return None
        return item
    return None


def _raster_completed(
    manifest: dict[str, Any] | None,
    settings: ProcessingSettings,
    input_path: Path,
    raster_name: str,
) -> Path | None:
    if manifest is None or manifest.get("app_version") != __version__:
        return None
    if manifest.get("input_metadata") != _input_metadata(input_path):
        return None
    manifest_settings = manifest.get("settings")
    if not _settings_match(manifest_settings, settings, RASTER_SETTING_KEYS[raster_name]):
        return None
    raster_entries = manifest.get("raster_outputs", {})
    entry = raster_entries.get(raster_name)
    if isinstance(entry, dict):
        raster_path = entry.get("path")
    else:
        raster_path = entry
    if not raster_path:
        return None
    path = Path(raster_path)
    return path if path.exists() else None


def process_file(
    input_path: Path,
    output_dir: Path,
    settings: ProcessingSettings,
    parallelize_algorithms: bool = False,
    continue_on_algorithm_errors: bool = False,
    cancel_flag_path: str | None = None,
) -> JobSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(_manifest_path(output_dir, input_path)) if settings.skip_completed_outputs else None
    outputs: list[AlgorithmOutputs] = []
    raster_outputs: dict[str, Path] = {}
    skipped_rasters: dict[str, Path] = {}
    warnings: list[str] = []
    errors: list[dict[str, Any]] = []
    cancelled = _cancel_requested(cancel_flag_path)

    pending_algorithms: list[str] = []
    for algorithm_name in settings.enabled_algorithms():
        existing = _algorithm_completed(manifest, settings, input_path, algorithm_name)
        if existing is not None:
            outputs.append(
                AlgorithmOutputs(
                    name=algorithm_name,
                    trees_path=Path(existing["trees_path"]),
                    crowns_path=Path(existing["crowns_path"]) if existing.get("crowns_path") else None,
                    tree_count=int(existing.get("tree_count", 0)),
                    execution_seconds=float(existing["execution_seconds"])
                    if existing.get("execution_seconds") is not None
                    else None,
                    skipped=True,
                )
            )
        else:
            pending_algorithms.append(algorithm_name)

    requested_rasters = {
        "dem": settings.save_dem,
        "dsm": settings.save_dsm,
        "chm": settings.save_chm,
    }
    pending_rasters: list[str] = []
    for raster_name, requested in requested_rasters.items():
        if not requested:
            continue
        existing = _raster_completed(manifest, settings, input_path, raster_name)
        if existing is not None:
            raster_outputs[raster_name] = existing
            skipped_rasters[raster_name] = existing
        else:
            pending_rasters.append(raster_name)

    if not pending_algorithms and not pending_rasters:
        summary = JobSummary(
            input_path=input_path,
            outputs=outputs,
            raster_outputs=raster_outputs,
            skipped_rasters=skipped_rasters,
            warnings=warnings,
            errors=errors,
            cancelled=cancelled,
        )
        return summary

    if cancelled:
        return JobSummary(
            input_path=input_path,
            outputs=outputs,
            raster_outputs=raster_outputs,
            skipped_rasters=skipped_rasters,
            warnings=warnings,
            errors=errors,
            cancelled=True,
        )

    prepared = prepare_tile(input_path, settings)
    if _cancel_requested(cancel_flag_path):
        cancelled = True

    if pending_rasters:
        exported_rasters = export_preprocessing_rasters(
            source_path=input_path,
            output_dir=output_dir,
            crs=prepared.tile.crs,
            dem=prepared.dem if "dem" in pending_rasters else None,
            dsm=prepared.dsm if "dsm" in pending_rasters else None,
            chm=prepared.chm if "chm" in pending_rasters else None,
        )
        raster_outputs.update(exported_rasters)
        if _cancel_requested(cancel_flag_path):
            cancelled = True

    if pending_algorithms and not cancelled:
        should_parallelize = (
            parallelize_algorithms and len(pending_algorithms) > 1 and settings.parallel_workers > 1
        )
        if should_parallelize:
            max_workers = min(settings.parallel_workers, len(pending_algorithms))
            future_map = {}
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="algo") as executor:
                for algorithm_name in pending_algorithms:
                    future = executor.submit(
                        _run_algorithm_workflow,
                        prepared,
                        input_path,
                        output_dir,
                        settings,
                        algorithm_name,
                        cancel_flag_path,
                    )
                    future_map[future] = algorithm_name
                pending_futures = set(future_map)
                while pending_futures:
                    if _cancel_requested(cancel_flag_path):
                        cancelled = True
                        for future in list(pending_futures):
                            future.cancel()
                    done, pending_futures = wait(
                        pending_futures,
                        timeout=0.1,
                        return_when=FIRST_COMPLETED,
                    )
                    if not done:
                        continue
                    for future in done:
                        if future.cancelled():
                            continue
                        algorithm_name = future_map[future]
                        try:
                            output, warning = future.result()
                        except ProcessingCancelled:
                            cancelled = True
                            continue
                        except Exception as exc:
                            if not continue_on_algorithm_errors:
                                raise
                            errors.append(
                                _error_record(
                                    input_path,
                                    str(exc) or exc.__class__.__name__,
                                    scope="algorithm",
                                    algorithm_name=algorithm_name,
                                    traceback_text=traceback.format_exc(),
                                )
                            )
                            continue
                        outputs.append(output)
                        if warning:
                            warnings.append(warning)
                if _cancel_requested(cancel_flag_path):
                    cancelled = True
        else:
            for algorithm_name in pending_algorithms:
                if _cancel_requested(cancel_flag_path):
                    cancelled = True
                    break
                try:
                    output, warning = _run_algorithm_workflow(
                        prepared,
                        input_path,
                        output_dir,
                        settings,
                        algorithm_name,
                        cancel_flag_path,
                    )
                except ProcessingCancelled:
                    cancelled = True
                    break
                except Exception as exc:
                    if not continue_on_algorithm_errors:
                        raise
                    errors.append(
                        _error_record(
                            input_path,
                            str(exc) or exc.__class__.__name__,
                            scope="algorithm",
                            algorithm_name=algorithm_name,
                            traceback_text=traceback.format_exc(),
                        )
                    )
                    continue
                outputs.append(output)
                if warning:
                    warnings.append(warning)

    outputs.sort(key=lambda item: settings.enabled_algorithms().index(item.name))
    summary = JobSummary(
        input_path=input_path,
        outputs=outputs,
        raster_outputs=raster_outputs,
        skipped_rasters=skipped_rasters,
        warnings=warnings,
        errors=errors,
        cancelled=cancelled,
    )
    manifest_path = _manifest_path(output_dir, input_path)
    manifest = {
        "app_version": __version__,
        "input_path": str(summary.input_path),
        "input_metadata": _input_metadata(input_path),
        "raster_outputs": {name: {"path": str(path)} for name, path in raster_outputs.items()},
        "warnings": warnings,
        "errors": errors,
        "cancelled": summary.cancelled,
        "outputs": [
            {
                "name": item.name,
                "trees_path": str(item.trees_path),
                "crowns_path": str(item.crowns_path) if item.crowns_path else None,
                "tree_count": item.tree_count,
                "execution_seconds": item.execution_seconds,
                "skipped": item.skipped,
            }
            for item in outputs
        ],
        "settings": asdict(settings),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def run_processing_job(
    input_path: str,
    output_dir: str,
    settings_dict: dict,
    parallelize_algorithms: bool = False,
    continue_on_algorithm_errors: bool = False,
    cancel_flag_path: str | None = None,
) -> dict:
    settings = ProcessingSettings.from_dict(settings_dict)
    summary = process_file(
        Path(input_path),
        Path(output_dir),
        settings,
        parallelize_algorithms=parallelize_algorithms,
        continue_on_algorithm_errors=continue_on_algorithm_errors,
        cancel_flag_path=cancel_flag_path,
    )
    return {
        "input_path": str(summary.input_path),
        "raster_outputs": {name: str(path) for name, path in summary.raster_outputs.items()},
        "skipped_rasters": {name: str(path) for name, path in summary.skipped_rasters.items()},
        "warnings": summary.warnings,
        "errors": summary.errors,
        "cancelled": summary.cancelled,
        "outputs": [
            {
                "name": output.name,
                "trees_path": str(output.trees_path),
                "crowns_path": str(output.crowns_path) if output.crowns_path else None,
                "tree_count": output.tree_count,
                "execution_seconds": output.execution_seconds,
                "skipped": output.skipped,
            }
            for output in summary.outputs
        ],
    }
