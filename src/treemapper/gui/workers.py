from __future__ import annotations

from datetime import datetime
from tempfile import gettempdir
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from ..export import combine_batch_algorithm_outputs
from ..models import ProcessingSettings, StageEvent
from ..pipeline import ALGORITHM_LABELS, run_processing_job
from ..utils import iter_lidar_files

COMBINE_PROGRESS_LABEL = "__combine_batch_outputs__"


class ProcessingWorker(QObject):
    progress = Signal(int, int, str)
    log = Signal(str)
    stage_status = Signal(str)
    finished = Signal(list)
    cancelled = Signal(list)
    failed = Signal(str)

    def __init__(
        self,
        mode: str,
        input_path: str,
        output_dir: str,
        settings: ProcessingSettings,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.settings = settings
        self.error_log_path: Path | None = None
        self.cancel_flag_path: Path | None = None
        self.cancel_event = Event()

    def _discover_files(self) -> list[Path]:
        if self.mode == "single":
            return [self.input_path]
        return iter_lidar_files(self.input_path, recursive=self.settings.recursive_search)

    def _continue_batch_on_error(self) -> bool:
        return self.mode == "folder" and self.settings.continue_folder_on_error

    def _get_error_log_path(self) -> Path:
        if self.error_log_path is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.error_log_path = self.output_dir / f"treemapper_batch_errors_{stamp}.log"
        return self.error_log_path

    def _prepare_cancel_flag(self) -> None:
        control_dir = Path(gettempdir()) / "treemapper_cancel_flags"
        control_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.cancel_flag_path = control_dir / f"treemapper_cancel_{stamp}.flag"
        try:
            self.cancel_flag_path.unlink()
        except FileNotFoundError:
            pass

    def _cleanup_cancel_flag(self) -> None:
        if self.cancel_flag_path is None:
            return
        try:
            self.cancel_flag_path.unlink()
        except (FileNotFoundError, PermissionError):
            pass

    def _is_cancel_requested(self) -> bool:
        return self.cancel_event.is_set() or (self.cancel_flag_path is not None and self.cancel_flag_path.exists())

    @Slot()
    def request_cancel(self) -> None:
        if self.cancel_event.is_set():
            return
        self.cancel_event.set()
        if self.cancel_flag_path is not None:
            self.cancel_flag_path.parent.mkdir(parents=True, exist_ok=True)
            self.cancel_flag_path.touch(exist_ok=True)

    def _write_batch_errors(self, result: dict) -> None:
        errors = result.get("errors") or []
        if not errors:
            return
        path = self._get_error_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = path.exists()
        with path.open("a", encoding="utf-8") as stream:
            if not file_exists:
                stream.write("TreeMapper batch error log\n")
                stream.write(f"Created: {datetime.now().isoformat(timespec='seconds')}\n\n")
            for error in errors:
                stream.write(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
                stream.write(f"File: {error.get('file', result.get('input_path', ''))}\n")
                algorithm = error.get("algorithm_label") or error.get("algorithm") or "File-level"
                stream.write(f"Algorithm: {algorithm}\n")
                stream.write(f"Scope: {error.get('scope', 'unknown')}\n")
                stream.write(f"Message: {error.get('message', 'Unknown error')}\n")
                traceback_text = error.get("traceback")
                if traceback_text:
                    stream.write("Traceback:\n")
                    stream.write(traceback_text.rstrip() + "\n")
                stream.write("\n")

    def _failed_result(self, path: Path, exc: BaseException) -> dict:
        return {
            "input_path": str(path),
            "raster_outputs": {},
            "skipped_rasters": {},
            "classification_audit": {},
            "stage_events": [
                {
                    "time_offset_s": 0.0,
                    "file_name": path.name,
                    "stage": "error",
                    "message": str(exc) or exc.__class__.__name__,
                    "algorithm_name": None,
                }
            ],
            "warnings": [],
            "errors": [
                {
                    "scope": "file",
                    "file": str(path),
                    "algorithm": None,
                    "algorithm_label": None,
                    "message": str(exc) or exc.__class__.__name__,
                    "traceback": traceback.format_exc(),
                }
            ],
            "outputs": [],
            "failed": True,
        }

    @staticmethod
    def _format_stage_offset(seconds: float) -> str:
        total_seconds = max(0, int(round(float(seconds))))
        hours, rem = divmod(total_seconds, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    @staticmethod
    def _stage_value(event: StageEvent | dict, key: str) -> object:
        if isinstance(event, dict):
            return event.get(key)
        return getattr(event, key)

    def _format_stage_line(self, event: StageEvent | dict) -> str:
        time_offset = self._stage_value(event, "time_offset_s") or 0.0
        file_name = str(self._stage_value(event, "file_name") or "unknown")
        stage = str(self._stage_value(event, "stage") or "run")
        message = str(self._stage_value(event, "message") or "")
        algorithm_name = self._stage_value(event, "algorithm_name")
        stage_label = stage
        if algorithm_name:
            stage_label = f"{stage}:{ALGORITHM_LABELS.get(str(algorithm_name), str(algorithm_name))}"
        return f"[{self._format_stage_offset(float(time_offset))}][{file_name}][{stage_label}] {message}"

    def _format_stage_status(self, event: StageEvent | dict) -> str:
        stage = str(self._stage_value(event, "stage") or "run")
        message = str(self._stage_value(event, "message") or "")
        algorithm_name = self._stage_value(event, "algorithm_name")
        if algorithm_name:
            return f"{ALGORITHM_LABELS.get(str(algorithm_name), str(algorithm_name))}: {message}"
        return f"{stage.title()}: {message}"

    def _handle_stage_event(self, event: StageEvent | dict) -> None:
        self.log.emit(self._format_stage_line(event))
        if self.mode == "single":
            self.stage_status.emit(self._format_stage_status(event))

    def _replay_stage_events(self, events: list[dict] | None) -> None:
        if not events:
            return
        for event in events:
            self._handle_stage_event(event)

    def _emit_worker_stage(
        self,
        file_name: str,
        stage: str,
        message: str,
        algorithm_name: str | None = None,
    ) -> None:
        event = {
            "time_offset_s": 0.0,
            "file_name": file_name,
            "stage": stage,
            "message": message,
            "algorithm_name": algorithm_name,
        }
        self._handle_stage_event(event)

    def _combine_batch_outputs(self, results: list[dict], total_files: int) -> None:
        if self.mode != "folder" or not self.settings.combine_batch_outputs or not results:
            return
        combine_description = (
            "merged per-algorithm tree layers"
            if self.settings.export_tree_points_only
            else "merged per-algorithm tree and crown layers"
        )
        try:
            self.progress.emit(total_files, total_files, COMBINE_PROGRESS_LABEL)
            if self.settings.verbose_processing_log:
                self._emit_worker_stage(
                    "batch",
                    "combine",
                    f"Combining processed folder outputs into {combine_description}",
                )
            self.log.emit(f"Combining processed folder outputs into {combine_description}.")
            combined_outputs = combine_batch_algorithm_outputs(
                results,
                self.output_dir,
                self.settings.output_format,
            )
        except Exception as exc:
            if self.settings.verbose_processing_log:
                self._emit_worker_stage("batch", "error", f"Batch combination failed: {exc}")
            self.log.emit(f"Batch combination failed: {exc}")
            return
        if not combined_outputs:
            if self.settings.verbose_processing_log:
                self._emit_worker_stage("batch", "combine", "No algorithm outputs were available to combine")
            self.log.emit("No algorithm outputs were available to combine.")
            return
        for algorithm_name in sorted(combined_outputs):
            label = ALGORITHM_LABELS.get(algorithm_name, algorithm_name)
            paths = combined_outputs[algorithm_name]
            trees_path = paths.get("trees")
            crowns_path = paths.get("crowns")
            if trees_path is not None:
                if self.settings.verbose_processing_log:
                    self._emit_worker_stage("batch", "combine", f"Saved combined {label} tree points", algorithm_name)
                self.log.emit(f"Combined {label} trees: {trees_path}")
            if crowns_path is not None:
                if self.settings.verbose_processing_log:
                    self._emit_worker_stage("batch", "combine", f"Saved combined {label} crown polygons", algorithm_name)
                self.log.emit(f"Combined {label} crowns: {crowns_path}")

    @Slot()
    def run(self) -> None:
        try:
            self.cancel_event.clear()
            self.error_log_path = None
            self._prepare_cancel_flag()
            files = self._discover_files()
            if not files:
                raise FileNotFoundError("No LAS or LAZ files were found for the selected input.")
            total = len(files)
            self.log.emit(f"Queued {total} LiDAR file(s).")
            settings_dict = self.settings.to_dict()
            results: list[dict] = []
            parallelize_single = self.mode == "single" and self.settings.parallelize_single_file_algorithms
            continue_batch = self._continue_batch_on_error()
            verbose = self.settings.verbose_processing_log
            if continue_batch:
                self.log.emit(
                    "Continue-on-error mode enabled for folder batches. Failed files or algorithms will be logged and skipped."
                )
            if total > 1 and self.settings.use_parallel and self.settings.parallel_workers > 1:
                self.log.emit(f"Parallel mode enabled with {self.settings.parallel_workers} workers.")
                if verbose:
                    self._emit_worker_stage(
                        "batch",
                        "run",
                        f"Dispatching {total} files across {self.settings.parallel_workers} workers",
                    )
                    self.log.emit("Verbose stage traces are replayed after each file completes in folder parallel mode.")
                with ProcessPoolExecutor(
                    max_workers=self.settings.parallel_workers,
                    mp_context=get_context("spawn"),
                ) as executor:
                    future_map = {
                        executor.submit(
                            run_processing_job,
                            str(path),
                            str(self.output_dir),
                            settings_dict,
                            False,
                            continue_batch,
                            str(self.cancel_flag_path) if self.cancel_flag_path is not None else None,
                        ): path
                        for path in files
                    }
                    completed = 0
                    pending_futures = set(future_map)
                    while pending_futures:
                        if self._is_cancel_requested():
                            for future in list(pending_futures):
                                future.cancel()
                        done, pending_futures = wait(
                            pending_futures,
                            timeout=0.2,
                            return_when=FIRST_COMPLETED,
                        )
                        if not done:
                            continue
                        for future in done:
                            if future.cancelled():
                                continue
                            completed += 1
                            path = future_map[future]
                            try:
                                result = future.result()
                            except Exception as exc:
                                if not continue_batch:
                                    raise
                                result = self._failed_result(path, exc)
                            results.append(result)
                            self._write_batch_errors(result)
                            if verbose:
                                self._replay_stage_events(result.get("stage_events"))
                            self.log.emit(_format_result_line(result))
                            self.progress.emit(completed, total, Path(result["input_path"]).name)
            else:
                if total > 1:
                    self.log.emit("Running batch sequentially.")
                elif parallelize_single and len(self.settings.enabled_algorithms()) > 1 and self.settings.parallel_workers > 1:
                    self.log.emit(
                        f"Single-file algorithm parallelism enabled with {self.settings.parallel_workers} workers."
                    )
                for index, path in enumerate(files, start=1):
                    if self._is_cancel_requested():
                        break
                    try:
                        result = run_processing_job(
                            str(path),
                            str(self.output_dir),
                            settings_dict,
                            parallelize_single,
                            continue_batch,
                            str(self.cancel_flag_path) if self.cancel_flag_path is not None else None,
                            self._handle_stage_event if verbose else None,
                        )
                    except Exception as exc:
                        if not continue_batch:
                            raise
                        result = self._failed_result(path, exc)
                    results.append(result)
                    self._write_batch_errors(result)
                    self.log.emit(_format_result_line(result))
                    self.progress.emit(index, total, path.name)
                    if self._is_cancel_requested():
                        break
            self._combine_batch_outputs(results, total)
            if continue_batch and self.error_log_path is not None and self.error_log_path.exists():
                self.log.emit(f"Batch errors were written to {self.error_log_path}")
            if self._is_cancel_requested():
                self.cancelled.emit(results)
            else:
                self.finished.emit(results)
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            self._cleanup_cancel_flag()


def _format_result_line(result: dict) -> str:
    parts = [Path(result["input_path"]).name]
    audit = result.get("classification_audit") or {}
    requested_mode = audit.get("filter_mode_requested")
    applied_mode = audit.get("filter_mode_applied")
    if requested_mode:
        if audit.get("fallback_used") and applied_mode:
            parts.append(f"cleanup: {requested_mode}->{applied_mode}")
        elif applied_mode:
            parts.append(f"cleanup: {applied_mode}")
        candidate_points = audit.get("candidate_canopy_points")
        if candidate_points is not None:
            parts.append(f"candidates={candidate_points}")
        support_fraction = audit.get("support_cell_fraction")
        if isinstance(support_fraction, (int, float)):
            parts.append(f"support={support_fraction * 100.0:.1f}%")
        pdal_refinement = audit.get("pdal_refinement") or {}
        if pdal_refinement.get("used"):
            source = pdal_refinement.get("source")
            parts.append(f"PDAL=used[{source}]" if source else "PDAL=used")
        elif pdal_refinement.get("requested"):
            parts.append("PDAL=fallback")
    raster_outputs = result.get("raster_outputs") or {}
    skipped_rasters = result.get("skipped_rasters") or {}
    if result.get("failed"):
        parts.append("failed")
    if result.get("cancelled"):
        parts.append("cancelled")
    new_rasters = sorted(set(raster_outputs) - set(skipped_rasters))
    if new_rasters:
        parts.append("rasters: " + ", ".join(new_rasters))
    if skipped_rasters:
        parts.append("rasters skipped: " + ", ".join(sorted(skipped_rasters)))
    for output in result.get("outputs") or []:
        label = ALGORITHM_LABELS.get(output["name"], output["name"])
        runtime = output.get("execution_seconds")
        runtime_text = f", {runtime:.2f}s" if isinstance(runtime, (int, float)) else ""
        if output.get("skipped"):
            parts.append(f"{label}: skipped ({output['tree_count']} trees{runtime_text})")
        else:
            parts.append(f"{label}: {output['tree_count']} trees{runtime_text}")
    warnings = result.get("warnings") or []
    if warnings:
        parts.append(f"warnings={len(warnings)}")
    errors = result.get("errors") or []
    if errors:
        parts.append(f"errors={len(errors)}")
    return " | ".join(parts)
