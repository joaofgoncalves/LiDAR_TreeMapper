from __future__ import annotations

import os
from pathlib import Path
import uuid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from treemapper.gui.workers import COMBINE_PROGRESS_LABEL, ProcessingWorker
from treemapper.models import ProcessingSettings, StageEvent


def _make_test_dir(name: str) -> Path:
    root = Path(__file__).resolve().parents[1] / ".test-runs" / f"{name}_{uuid.uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_folder_worker_continues_after_errors_and_writes_log(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_continue_errors")
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    first = input_dir / "broken.las"
    second = input_dir / "ok.las"
    first.write_text("", encoding="utf-8")
    second.write_text("", encoding="utf-8")

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
        continue_folder_on_error=True,
    )

    finished_payloads: list[list[dict]] = []
    failures: list[str] = []
    logs: list[str] = []
    worker = ProcessingWorker(
        mode="folder",
        input_path=str(input_dir),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.finished.connect(lambda results: finished_payloads.append(results))
    worker.failed.connect(failures.append)
    worker.log.connect(logs.append)

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        if Path(input_path).name == "broken.las":
            raise RuntimeError("synthetic file failure")
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [
                {
                    "scope": "algorithm",
                    "file": input_path,
                    "algorithm": "wavelet",
                    "algorithm_label": "Wavelet",
                    "message": "synthetic wavelet failure",
                    "traceback": "Traceback: synthetic wavelet failure",
                }
            ],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / "ok__variable_window__trees.shp"),
                    "crowns_path": None,
                    "tree_count": 12,
                    "execution_seconds": 1.25,
                    "skipped": False,
                }
            ],
            "cancelled": False,
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)

    worker.run()

    assert not failures
    assert len(finished_payloads) == 1
    results = finished_payloads[0]
    assert len(results) == 2
    assert any(result.get("failed") for result in results)
    assert any(len(result.get("errors") or []) == 1 for result in results)

    error_logs = list(output_dir.glob("treemapper_batch_errors_*.log"))
    assert len(error_logs) == 1
    error_text = error_logs[0].read_text(encoding="utf-8")
    assert "broken.las" in error_text
    assert "synthetic file failure" in error_text
    assert "ok.las" in error_text
    assert "Wavelet" in error_text
    assert "synthetic wavelet failure" in error_text
    assert any("Batch errors were written to" in line for line in logs)


def test_worker_combines_folder_outputs_when_enabled(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_combine_batch")
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "tile_a.las").write_text("", encoding="utf-8")

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
        combine_batch_outputs=True,
        verbose_processing_log=True,
    )

    finished_payloads: list[list[dict]] = []
    logs: list[str] = []
    progress_events: list[tuple[int, int, str]] = []
    worker = ProcessingWorker(
        mode="folder",
        input_path=str(input_dir),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.finished.connect(lambda results: finished_payloads.append(results))
    worker.log.connect(logs.append)
    worker.progress.connect(lambda completed, total, name: progress_events.append((completed, total, name)))

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / "tile_a__variable_window__trees.shp"),
                    "crowns_path": str(Path(output_path) / "tile_a__variable_window__crowns.shp"),
                    "tree_count": 12,
                    "execution_seconds": 1.25,
                    "skipped": False,
                }
            ],
            "cancelled": False,
        }

    combine_calls: list[tuple[list[dict], Path, str]] = []

    def _fake_combine_batch_algorithm_outputs(results: list[dict], out_dir: Path, output_format: str) -> dict:
        combine_calls.append((results, out_dir, output_format))
        return {
            "variable_window": {
                "trees": out_dir / "batch_combined__variable_window__trees.shp",
                "crowns": out_dir / "batch_combined__variable_window__crowns.shp",
            }
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)
    monkeypatch.setattr(
        "treemapper.gui.workers.combine_batch_algorithm_outputs",
        _fake_combine_batch_algorithm_outputs,
    )

    worker.run()

    assert len(finished_payloads) == 1
    assert len(combine_calls) == 1
    assert combine_calls[0][1] == output_dir
    assert combine_calls[0][2] == "shapefile"
    assert any("[00:00][batch][combine] Combining processed folder outputs into merged per-algorithm tree and crown layers" in line for line in logs)
    assert any("Combining processed folder outputs" in line for line in logs)
    assert any("[00:00][batch][combine:Variable Window] Saved combined Variable Window tree points" in line for line in logs)
    assert any("[00:00][batch][combine:Variable Window] Saved combined Variable Window crown polygons" in line for line in logs)
    assert any("Combined Variable Window trees:" in line for line in logs)
    assert any("Combined Variable Window crowns:" in line for line in logs)
    assert progress_events[-1] == (1, 1, COMBINE_PROGRESS_LABEL)


def test_worker_request_cancel_emits_cancelled_and_cleans_flag(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_interrupt")
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "first.las").write_text("", encoding="utf-8")
    (input_dir / "second.las").write_text("", encoding="utf-8")

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
    )

    finished_payloads: list[list[dict]] = []
    cancelled_payloads: list[list[dict]] = []
    failures: list[str] = []
    worker = ProcessingWorker(
        mode="folder",
        input_path=str(input_dir),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.finished.connect(lambda results: finished_payloads.append(results))
    worker.cancelled.connect(lambda results: cancelled_payloads.append(results))
    worker.failed.connect(failures.append)

    state = {"calls": 0}

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        state["calls"] += 1
        assert cancel_flag_path is not None
        if state["calls"] == 1:
            worker.request_cancel()
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / f"{Path(input_path).stem}__variable_window__trees.shp"),
                    "crowns_path": None,
                    "tree_count": 5,
                    "execution_seconds": 0.5,
                    "skipped": False,
                }
            ],
            "cancelled": state["calls"] == 1,
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)

    worker.run()

    assert not failures
    assert not finished_payloads
    assert len(cancelled_payloads) == 1
    assert len(cancelled_payloads[0]) == 1
    assert state["calls"] == 1
    assert not list(output_dir.glob("treemapper_cancel_*.flag"))


def test_single_file_worker_emits_live_verbose_stage_logs(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_single_verbose")
    input_path = tmp_path / "tile.las"
    output_dir = tmp_path / "outputs"
    input_path.write_text("", encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
        verbose_processing_log=True,
    )

    logs: list[str] = []
    statuses: list[str] = []
    failures: list[str] = []
    worker = ProcessingWorker(
        mode="single",
        input_path=str(input_path),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.log.connect(logs.append)
    worker.stage_status.connect(statuses.append)
    worker.failed.connect(failures.append)

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        assert stage_callback is not None
        stage_callback(StageEvent(0.1, Path(input_path).name, "run", "Reading input LAS/LAZ tile"))
        stage_callback(StageEvent(0.8, Path(input_path).name, "preprocess", "Generating DSM raster"))
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / "tile__variable_window__trees.shp"),
                    "crowns_path": None,
                    "tree_count": 4,
                    "execution_seconds": 0.42,
                    "skipped": False,
                }
            ],
            "cancelled": False,
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)

    worker.run()

    assert not failures
    assert any("[00:00][tile.las][run] Reading input LAS/LAZ tile" in line for line in logs)
    assert any("[00:01][tile.las][preprocess] Generating DSM raster" in line for line in logs)
    assert statuses[-1] == "Preprocess: Generating DSM raster"


def test_worker_passes_fast_point_only_setting_to_processing_job(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_fast_points_only")
    input_path = tmp_path / "tile_fast.las"
    output_dir = tmp_path / "outputs"
    input_path.write_text("", encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
        export_tree_points_only=True,
        fast_point_only_attributes=True,
    )

    finished_payloads: list[list[dict]] = []
    worker = ProcessingWorker(
        mode="single",
        input_path=str(input_path),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.finished.connect(lambda results: finished_payloads.append(results))

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        assert settings_dict["export_tree_points_only"] is True
        assert settings_dict["fast_point_only_attributes"] is True
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / "tile_fast__variable_window__trees.shp"),
                    "crowns_path": None,
                    "tree_count": 4,
                    "execution_seconds": 0.42,
                    "skipped": False,
                }
            ],
            "cancelled": False,
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)

    worker.run()

    assert len(finished_payloads) == 1


def test_worker_passes_fast_point_only_height_stats_setting_to_processing_job(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_fast_points_only_height_stats")
    input_path = tmp_path / "tile_fast_height_stats.las"
    output_dir = tmp_path / "outputs"
    input_path.write_text("", encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
        export_tree_points_only=True,
        fast_point_only_height_stats=True,
    )

    finished_payloads: list[list[dict]] = []
    worker = ProcessingWorker(
        mode="single",
        input_path=str(input_path),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.finished.connect(lambda results: finished_payloads.append(results))

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        assert settings_dict["export_tree_points_only"] is True
        assert settings_dict["fast_point_only_attributes"] is False
        assert settings_dict["fast_point_only_height_stats"] is True
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / "tile_fast_height_stats__variable_window__trees.shp"),
                    "crowns_path": None,
                    "tree_count": 4,
                    "execution_seconds": 0.42,
                    "skipped": False,
                }
            ],
            "cancelled": False,
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)

    worker.run()

    assert len(finished_payloads) == 1


def test_single_file_parallel_verbose_logs_include_algorithm_labels(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_single_parallel_verbose")
    input_path = tmp_path / "tile_parallel.las"
    output_dir = tmp_path / "outputs"
    input_path.write_text("", encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
        verbose_processing_log=True,
        parallelize_single_file_algorithms=True,
        parallel_workers=3,
    )

    logs: list[str] = []
    worker = ProcessingWorker(
        mode="single",
        input_path=str(input_path),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.log.connect(logs.append)

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        assert parallelize_algorithms is True
        assert stage_callback is not None
        stage_callback(StageEvent(0.3, Path(input_path).name, "algorithm", "Starting Variable Window detection", "variable_window"))
        stage_callback(StageEvent(1.1, Path(input_path).name, "algorithm", "Starting Watershed detection", "watershed"))
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / "tile_parallel__variable_window__trees.shp"),
                    "crowns_path": None,
                    "tree_count": 4,
                    "execution_seconds": 0.42,
                    "skipped": False,
                }
            ],
            "cancelled": False,
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)

    worker.run()

    assert any("Single-file algorithm parallelism enabled with 3 workers." in line for line in logs)
    assert any("[00:00][tile_parallel.las][algorithm:Variable Window]" in line for line in logs)
    assert any("[00:01][tile_parallel.las][algorithm:Watershed]" in line for line in logs)


def test_folder_sequential_worker_emits_live_verbose_stage_logs(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_folder_verbose")
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_path = input_dir / "tile_a.las"
    tile_path.write_text("", encoding="utf-8")

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
        verbose_processing_log=True,
    )

    logs: list[str] = []
    worker = ProcessingWorker(
        mode="folder",
        input_path=str(input_dir),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.log.connect(logs.append)

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        assert stage_callback is not None
        stage_callback(StageEvent(0.5, Path(input_path).name, "raster", "Saved CHM GeoTIFF"))
        return {
            "input_path": input_path,
            "raster_outputs": {"chm": str(Path(output_path) / "tile_a__chm.tif")},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / "tile_a__variable_window__trees.shp"),
                    "crowns_path": None,
                    "tree_count": 4,
                    "execution_seconds": 0.42,
                    "skipped": False,
                }
            ],
            "cancelled": False,
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)

    worker.run()

    assert any("[00:00][tile_a.las][raster] Saved CHM GeoTIFF" in line for line in logs)


def test_folder_parallel_worker_replays_verbose_stage_traces(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_folder_parallel_verbose")
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "tile_a.las").write_text("", encoding="utf-8")
    (input_dir / "tile_b.las").write_text("", encoding="utf-8")

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=True,
        parallel_workers=2,
        verbose_processing_log=True,
    )

    logs: list[str] = []
    worker = ProcessingWorker(
        mode="folder",
        input_path=str(input_dir),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.log.connect(logs.append)

    class _FakeFuture:
        def __init__(self, result: dict) -> None:
            self._result = result

        def cancelled(self) -> bool:
            return False

        def cancel(self) -> bool:
            return False

        def result(self) -> dict:
            return self._result

    class _FakeExecutor:
        def __init__(self, *args, **kwargs) -> None:
            self._futures: list[_FakeFuture] = []

        def __enter__(self) -> "_FakeExecutor":
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def submit(self, fn, input_path: str, output_path: str, *args) -> _FakeFuture:
            file_name = Path(input_path).name
            result = {
                "input_path": input_path,
                "raster_outputs": {},
                "skipped_rasters": {},
                "warnings": [],
                "errors": [],
                "stage_events": [
                    {
                        "time_offset_s": 0.6,
                        "file_name": file_name,
                        "stage": "preprocess",
                        "message": "Generating CHM with support-constrained interpolation",
                        "algorithm_name": None,
                    }
                ],
                "outputs": [
                    {
                        "name": "variable_window",
                        "trees_path": str(Path(output_path) / f"{Path(input_path).stem}__variable_window__trees.shp"),
                        "crowns_path": None,
                        "tree_count": 4,
                        "execution_seconds": 0.42,
                        "skipped": False,
                    }
                ],
                "cancelled": False,
            }
            future = _FakeFuture(result)
            self._futures.append(future)
            return future

    def _fake_wait(pending, timeout=None, return_when=None):
        return set(pending), set()

    monkeypatch.setattr("treemapper.gui.workers.ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr("treemapper.gui.workers.wait", _fake_wait)

    worker.run()

    assert any("Verbose stage traces are replayed after each file completes in folder parallel mode." in line for line in logs)
    assert any("[00:01][tile_a.las][preprocess] Generating CHM with support-constrained interpolation" in line for line in logs)
    assert any("[00:01][tile_b.las][preprocess] Generating CHM with support-constrained interpolation" in line for line in logs)
    stage_index = next(i for i, line in enumerate(logs) if "[00:01][tile_a.las][preprocess]" in line)
    summary_index = next(i for i, line in enumerate(logs) if line.startswith("tile_a.las |"))
    assert stage_index < summary_index


def test_verbose_processing_log_off_keeps_concise_worker_logging(monkeypatch) -> None:
    _app()
    tmp_path = _make_test_dir("worker_verbose_off")
    input_path = tmp_path / "tile_off.las"
    output_dir = tmp_path / "outputs"
    input_path.write_text("", encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = ProcessingSettings(
        output_format="shapefile",
        use_parallel=False,
        verbose_processing_log=False,
    )

    logs: list[str] = []
    worker = ProcessingWorker(
        mode="single",
        input_path=str(input_path),
        output_dir=str(output_dir),
        settings=settings,
    )
    worker.log.connect(logs.append)

    def _fake_run_processing_job(
        input_path: str,
        output_path: str,
        settings_dict: dict,
        parallelize_algorithms: bool = False,
        continue_on_algorithm_errors: bool = False,
        cancel_flag_path: str | None = None,
        stage_callback: object | None = None,
    ) -> dict:
        assert stage_callback is None
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
            "stage_events": [],
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(Path(output_path) / "tile_off__variable_window__trees.shp"),
                    "crowns_path": None,
                    "tree_count": 4,
                    "execution_seconds": 0.42,
                    "skipped": False,
                }
            ],
            "cancelled": False,
        }

    monkeypatch.setattr("treemapper.gui.workers.run_processing_job", _fake_run_processing_job)

    worker.run()

    assert not any(line.startswith("[00:") for line in logs)
