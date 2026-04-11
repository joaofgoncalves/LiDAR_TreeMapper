from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from dataclasses import asdict
from pathlib import Path
from threading import Lock
import time
import traceback
from typing import Any, Callable
import numpy as np

from . import __version__
from .algorithms import dalponte, enhanced_watershed, hdbscan_3d, silva, variable_window, wavelet, watershed
from .export import export_algorithm_outputs, export_preprocessing_rasters
from .models import AlgorithmOutputs, JobSummary, ProcessingSettings, StageEvent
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
    "classification_filter_mode",
    "use_pdal_refinement",
    "pdal_executable_path",
    "output_format",
    "export_tree_points_only",
    "fast_point_only_attributes",
    "fast_point_only_height_stats",
)

RASTER_SETTING_KEYS = {
    "dem": (
        "ground_resolution",
        "chm_resolution",
        "use_ground_classification",
        "use_pdal_refinement",
        "pdal_executable_path",
    ),
    "dsm": ("chm_resolution", "use_pdal_refinement", "pdal_executable_path"),
    "chm": (
        "ground_resolution",
        "chm_resolution",
        "gaussian_sigma",
        "use_ground_classification",
        "classification_filter_mode",
        "use_pdal_refinement",
        "pdal_executable_path",
    ),
}

_EXPORT_LOCK = Lock()


class ProcessingCancelled(Exception):
    pass


StageSink = Callable[[StageEvent], None]
StageEmitter = Callable[[str, str, str | None], None]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            return value.tolist()
        except Exception:
            pass
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def _elapsed_seconds(started_at: float) -> float:
    return round(time.perf_counter() - started_at, 6)


def _cancel_requested(cancel_flag_path: str | None) -> bool:
    return bool(cancel_flag_path) and Path(cancel_flag_path).exists()


def _serialize_stage_event(event: StageEvent) -> dict[str, Any]:
    return {
        "time_offset_s": event.time_offset_s,
        "file_name": event.file_name,
        "stage": event.stage,
        "message": event.message,
        "algorithm_name": event.algorithm_name,
    }


def _make_stage_emitter(
    input_path: Path,
    enabled: bool,
    live_stage_sink: StageSink | None = None,
) -> tuple[list[StageEvent], StageEmitter]:
    events: list[StageEvent] = []
    started_at = time.perf_counter()
    stage_lock = Lock()

    if not enabled:
        return events, lambda stage, message, algorithm_name=None: None

    def _emit(stage: str, message: str, algorithm_name: str | None = None) -> None:
        event = StageEvent(
            time_offset_s=round(time.perf_counter() - started_at, 3),
            file_name=input_path.name,
            stage=stage,
            message=message,
            algorithm_name=algorithm_name,
        )
        with stage_lock:
            events.append(event)
        if live_stage_sink is not None:
            try:
                live_stage_sink(event)
            except Exception:
                pass

    return events, _emit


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
    fast_point_only = settings.export_tree_points_only and (
        settings.fast_point_only_attributes or settings.fast_point_only_height_stats
    )
    if algorithm_name == "variable_window":
        return variable_window.run(
            prepared.chm,
            settings.min_tree_height,
            settings.variable_window,
            build_polygons=not fast_point_only,
        )
    if algorithm_name == "watershed":
        return watershed.run(
            prepared.chm,
            settings.min_tree_height,
            settings.watershed,
            build_labels=not fast_point_only,
        )
    if algorithm_name == "enhanced_watershed":
        return enhanced_watershed.run(prepared, settings.min_tree_height, settings.enhanced_watershed)
    if algorithm_name == "dalponte":
        return dalponte.run(
            prepared.chm,
            settings.min_tree_height,
            settings.dalponte,
            build_labels=not fast_point_only,
        )
    if algorithm_name == "silva":
        return silva.run(
            prepared.chm,
            settings.min_tree_height,
            settings.silva,
            build_labels=not fast_point_only,
        )
    if algorithm_name == "wavelet":
        return wavelet.run(
            prepared.chm,
            settings.min_tree_height,
            settings.wavelet,
            build_crowns=not fast_point_only,
        )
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
    stage_callback: StageEmitter | None = None,
) -> tuple[AlgorithmOutputs, str | None]:
    if _cancel_requested(cancel_flag_path):
        raise ProcessingCancelled()
    label = ALGORITHM_LABELS[algorithm_name]
    if stage_callback is not None:
        stage_callback("algorithm", f"Starting {label} detection", algorithm_name)
    start = time.perf_counter()
    timings: dict[str, float] = {}
    detection_started_at = time.perf_counter()
    result = _compute_algorithm_result(prepared, settings, algorithm_name)
    timings["detection"] = _elapsed_seconds(detection_started_at)
    if stage_callback is not None:
        stage_callback("algorithm", f"{label} detection finished in {timings['detection']:.2f}s", algorithm_name)
    if _cancel_requested(cancel_flag_path):
        raise ProcessingCancelled()
    if stage_callback is not None:
        if settings.export_tree_points_only and settings.fast_point_only_attributes:
            postprocess_scope = "Building fast minimal tree points"
        elif settings.export_tree_points_only and settings.fast_point_only_height_stats:
            postprocess_scope = "Building fast tree points with height statistics"
        elif settings.export_tree_points_only:
            postprocess_scope = "Building tree points with full attributes"
        else:
            postprocess_scope = "Building tree points and crown polygons"
        stage_callback("algorithm", postprocess_scope, algorithm_name)
    postprocess_started_at = time.perf_counter()
    point_attribute_mode = "full"
    if settings.export_tree_points_only and settings.fast_point_only_attributes:
        point_attribute_mode = "minimal"
    elif settings.export_tree_points_only and settings.fast_point_only_height_stats:
        point_attribute_mode = "height_stats"
    trees, crowns, postprocess_metadata = build_geodataframes(
        prepared,
        result,
        settings.min_tree_height,
        include_crown_geometries=not settings.export_tree_points_only,
        point_attribute_mode=point_attribute_mode,
    )
    timings["postprocess_total"] = _elapsed_seconds(postprocess_started_at)
    postprocess_timings = dict(postprocess_metadata.pop("timing_seconds", {}) or {})
    for key in (
        "spatial_outputs",
        "point_metric_assignment",
        "crown_polygon_metrics",
        "geodataframe_build",
    ):
        timings[key] = round(float(postprocess_timings.get(key, 0.0)), 6)
    if stage_callback is not None:
        stage_callback(
            "algorithm",
            (
                f"Postprocessing finished in {timings['postprocess_total']:.2f}s "
                f"(spatial={timings['spatial_outputs']:.2f}s, "
                f"point metrics={timings['point_metric_assignment']:.2f}s, "
                f"crown metrics={timings['crown_polygon_metrics']:.2f}s)"
            ),
            algorithm_name,
        )
    if _cancel_requested(cancel_flag_path):
        raise ProcessingCancelled()
    with _EXPORT_LOCK:
        if _cancel_requested(cancel_flag_path):
            raise ProcessingCancelled()
        if stage_callback is not None:
            export_scope = settings.output_format
            if settings.export_tree_points_only and settings.fast_point_only_attributes:
                export_scope = f"{export_scope}, fast tree points only"
            elif settings.export_tree_points_only and settings.fast_point_only_height_stats:
                export_scope = f"{export_scope}, fast tree points with height stats"
            elif settings.export_tree_points_only:
                export_scope = f"{export_scope}, tree points only"
            stage_callback("export", f"Writing {label} outputs ({export_scope})", algorithm_name)
        export_started_at = time.perf_counter()
        output = export_algorithm_outputs(
            source_path=input_path,
            algorithm_name=result.name,
            output_dir=output_dir,
            output_format=settings.output_format,
            trees_gdf=trees,
            crowns_gdf=crowns,
        )
    timings["export"] = _elapsed_seconds(export_started_at)
    timings["total"] = _elapsed_seconds(start)
    output.execution_seconds = timings["total"]
    output.metadata = _json_safe(dict(result.metadata))
    output.metadata["timing_seconds"] = _json_safe(timings)
    if postprocess_metadata:
        output.metadata["postprocess"] = _json_safe(postprocess_metadata)
    if stage_callback is not None:
        stage_callback("export", f"Wrote {label} outputs in {timings['export']:.2f}s", algorithm_name)
    if stage_callback is not None:
        stage_callback(
            "algorithm",
            f"Completed {label} with {output.tree_count} trees in {output.execution_seconds:.2f}s",
            algorithm_name,
        )
    warning = None
    if trees.empty:
        warning = f"{ALGORITHM_LABELS[algorithm_name]} workflow did not detect trees."
        if stage_callback is not None:
            stage_callback("algorithm", "No trees were detected", algorithm_name)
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
    stage_sink: StageSink | None = None,
) -> JobSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_events, emit_stage = _make_stage_emitter(
        input_path,
        settings.verbose_processing_log,
        live_stage_sink=stage_sink,
    )
    emit_stage("run", "Starting file processing")
    manifest = _load_manifest(_manifest_path(output_dir, input_path)) if settings.skip_completed_outputs else None
    outputs: list[AlgorithmOutputs] = []
    raster_outputs: dict[str, Path] = {}
    skipped_rasters: dict[str, Path] = {}
    warnings: list[str] = []
    errors: list[dict[str, Any]] = []
    cancelled = _cancel_requested(cancel_flag_path)
    classification_audit: dict[str, Any] = dict((manifest or {}).get("classification_audit") or {})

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
                    metadata=dict(existing.get("metadata") or {}),
                )
            )
            emit_stage(
                "algorithm",
                f"Reused cached {ALGORITHM_LABELS[algorithm_name]} outputs",
                algorithm_name,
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
            emit_stage("raster", f"Reused cached {raster_name.upper()} GeoTIFF")
        else:
            pending_rasters.append(raster_name)

    if not pending_algorithms and not pending_rasters:
        emit_stage("run", "No new work required; reused cached outputs")
        emit_stage("run", "Completed file processing")
        summary = JobSummary(
            input_path=input_path,
            outputs=outputs,
            raster_outputs=raster_outputs,
            skipped_rasters=skipped_rasters,
            warnings=warnings,
            errors=errors,
            cancelled=cancelled,
            classification_audit=classification_audit,
            stage_events=stage_events,
        )
        return summary

    if cancelled:
        emit_stage("run", "File processing cancelled before preprocessing started")
        return JobSummary(
            input_path=input_path,
            outputs=outputs,
            raster_outputs=raster_outputs,
            skipped_rasters=skipped_rasters,
            warnings=warnings,
            errors=errors,
            cancelled=True,
            classification_audit=classification_audit,
            stage_events=stage_events,
        )

    try:
        prepared = prepare_tile(input_path, settings, stage_callback=emit_stage)
    except Exception as exc:
        emit_stage("error", f"Preprocessing failed: {exc}")
        raise
    classification_audit = dict(prepared.classification_audit)
    if settings.use_pdal_refinement:
        pdal_refinement = classification_audit.get("pdal_refinement") or {}
        if not pdal_refinement.get("used"):
            reason = pdal_refinement.get("reason") or "PDAL refinement was unavailable."
            warnings.append(f"PDAL refinement was skipped: {reason}")
    if classification_audit.get("fallback_used"):
        reason = classification_audit.get("fallback_reason") or "Unknown fallback reason."
        warnings.append(f"Classification cleanup fell back to legacy mode: {reason}")
    elif classification_audit.get("suppressed_due_to_missing_vegetation_support"):
        reason = classification_audit.get("fallback_reason") or "Vegetation-only cleanup could not find reliable vegetation support."
        warnings.append(reason)
    if _cancel_requested(cancel_flag_path):
        cancelled = True

    if pending_rasters:
        emit_stage("raster", f"Exporting raster outputs: {', '.join(name.upper() for name in pending_rasters)}")
        try:
            exported_rasters = export_preprocessing_rasters(
                source_path=input_path,
                output_dir=output_dir,
                crs=prepared.tile.crs,
                dem=prepared.dem if "dem" in pending_rasters else None,
                dsm=prepared.dsm if "dsm" in pending_rasters else None,
                chm=prepared.chm if "chm" in pending_rasters else None,
            )
        except Exception as exc:
            emit_stage("error", f"Raster export failed: {exc}")
            raise
        raster_outputs.update(exported_rasters)
        for raster_name in pending_rasters:
            path = exported_rasters.get(raster_name)
            if path is not None:
                emit_stage("raster", f"Saved {raster_name.upper()} GeoTIFF")
        if _cancel_requested(cancel_flag_path):
            cancelled = True

    if pending_algorithms and not cancelled:
        should_parallelize = (
            parallelize_algorithms and len(pending_algorithms) > 1 and settings.parallel_workers > 1
        )
        if should_parallelize:
            max_workers = min(settings.parallel_workers, len(pending_algorithms))
            emit_stage("run", f"Running {len(pending_algorithms)} algorithms in parallel")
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
                        emit_stage,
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
                            emit_stage(
                                "error",
                                f"{ALGORITHM_LABELS[algorithm_name]} failed: {exc}",
                                algorithm_name,
                            )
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
            emit_stage("run", f"Running {len(pending_algorithms)} algorithms sequentially")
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
                        emit_stage,
                    )
                except ProcessingCancelled:
                    cancelled = True
                    break
                except Exception as exc:
                    emit_stage(
                        "error",
                        f"{ALGORITHM_LABELS[algorithm_name]} failed: {exc}",
                        algorithm_name,
                    )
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
    if cancelled:
        emit_stage("run", "File processing cancelled")
    else:
        emit_stage("run", f"Completed file processing with {len(outputs)} workflow output(s)")
    summary = JobSummary(
        input_path=input_path,
        outputs=outputs,
        raster_outputs=raster_outputs,
        skipped_rasters=skipped_rasters,
        warnings=warnings,
        errors=errors,
        cancelled=cancelled,
        classification_audit=classification_audit,
        stage_events=stage_events,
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
        "classification_audit": _json_safe(summary.classification_audit),
        "outputs": [
            {
                "name": item.name,
                "trees_path": str(item.trees_path),
                "crowns_path": str(item.crowns_path) if item.crowns_path else None,
                "tree_count": item.tree_count,
                "execution_seconds": item.execution_seconds,
                "skipped": item.skipped,
                "metadata": _json_safe(item.metadata),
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
    stage_callback: StageSink | None = None,
) -> dict:
    settings = ProcessingSettings.from_dict(settings_dict)
    summary = process_file(
        Path(input_path),
        Path(output_dir),
        settings,
        parallelize_algorithms=parallelize_algorithms,
        continue_on_algorithm_errors=continue_on_algorithm_errors,
        cancel_flag_path=cancel_flag_path,
        stage_sink=stage_callback,
    )
    return {
        "input_path": str(summary.input_path),
        "raster_outputs": {name: str(path) for name, path in summary.raster_outputs.items()},
        "skipped_rasters": {name: str(path) for name, path in summary.skipped_rasters.items()},
        "warnings": summary.warnings,
        "errors": summary.errors,
        "cancelled": summary.cancelled,
        "classification_audit": _json_safe(summary.classification_audit),
        "stage_events": [_serialize_stage_event(event) for event in summary.stage_events],
        "outputs": [
            {
                "name": output.name,
                "trees_path": str(output.trees_path),
                "crowns_path": str(output.crowns_path) if output.crowns_path else None,
                "tree_count": output.tree_count,
                "execution_seconds": output.execution_seconds,
                "skipped": output.skipped,
                "metadata": _json_safe(output.metadata),
            }
            for output in summary.outputs
        ],
    }
