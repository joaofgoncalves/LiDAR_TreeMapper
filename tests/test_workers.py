from __future__ import annotations

import os
from pathlib import Path
import uuid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from treemapper.gui.workers import COMBINE_PROGRESS_LABEL, ProcessingWorker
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
    ) -> dict:
        return {
            "input_path": input_path,
            "raster_outputs": {},
            "skipped_rasters": {},
            "warnings": [],
            "errors": [],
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
    assert any("Combining processed folder outputs" in line for line in logs)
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
