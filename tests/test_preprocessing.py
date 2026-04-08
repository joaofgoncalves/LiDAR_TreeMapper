from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import uuid

import laspy
import numpy as np
from pyproj import CRS

from treemapper.models import ProcessingSettings
from treemapper.preprocessing import _load_lidar_tile, validate_pdal_backend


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


def _write_synthetic_las(path: Path) -> None:
    grid_x, grid_y = np.meshgrid(np.arange(0.0, 10.0, 1.0), np.arange(0.0, 10.0, 1.0))
    ground_x = grid_x.ravel()
    ground_y = grid_y.ravel()
    ground_z = np.zeros_like(ground_x, dtype=float)
    crown_x = np.array([4.0, 4.5, 5.0, 5.5, 6.0], dtype=float)
    crown_y = np.array([4.0, 5.0, 5.5, 5.0, 4.5], dtype=float)
    crown_z = np.array([8.0, 10.0, 12.0, 9.5, 8.5], dtype=float)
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


def test_validate_pdal_backend_accepts_explicit_cli_path(monkeypatch) -> None:
    temp_dir = _make_test_dir("pdal_validate")
    pdal_exe = temp_dir / "pdal.exe"
    pdal_exe.write_text("", encoding="utf-8")

    def _fake_run(args, **kwargs):
        if args[1] == "--version":
            return SimpleNamespace(returncode=0, stdout="pdal 2.9.0\n", stderr="")
        if args[1] == "--drivers":
            return SimpleNamespace(
                returncode=0,
                stdout="\n".join(
                    [
                        "filters.outlier",
                        "filters.smrf",
                        "filters.hag_nn",
                        "readers.las",
                        "writers.las",
                    ]
                ),
                stderr="",
            )
        raise AssertionError(f"Unexpected PDAL command: {args}")

    monkeypatch.setattr("treemapper.preprocessing.subprocess.run", _fake_run)
    monkeypatch.setattr(
        "treemapper.preprocessing._run_pdal_smoke_test",
        lambda **kwargs: {"point_count": 105, "height_above_ground": True},
    )

    result = validate_pdal_backend(str(pdal_exe), smoke_test=True)

    assert result["available"] is True
    assert result["backend"] == "cli"
    assert result["source"] == "explicit_path"
    assert result["version"] == "pdal 2.9.0"
    assert result["executable_path"] == str(pdal_exe.resolve(strict=False))


def test_load_lidar_tile_prefers_explicit_cli_backend(monkeypatch) -> None:
    temp_dir = _make_test_dir("pdal_runtime")
    lidar_path = temp_dir / "input.las"
    pdal_exe = temp_dir / "pdal.exe"
    pdal_exe.write_text("", encoding="utf-8")
    _write_synthetic_las(lidar_path)
    working_temp = temp_dir / "pdal_work"
    working_temp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("treemapper.preprocessing.mkdtemp", lambda prefix="treemapper_pdal_": str(working_temp))

    def _fake_cli(pipeline_json: str, pipeline_path: Path, pdal_executable: Path) -> None:
        assert pdal_executable == pdal_exe.resolve(strict=False)
        pipeline = json.loads(pipeline_json)
        input_path = Path(pipeline[0])
        output_path = Path(pipeline[-1]["filename"])
        shutil.copyfile(input_path, output_path)

    monkeypatch.setattr("treemapper.preprocessing._run_pdal_pipeline_cli", _fake_cli)

    def _unexpected_python(*args, **kwargs):
        raise AssertionError("Python PDAL backend should not be used when an explicit executable succeeds.")

    monkeypatch.setattr("treemapper.preprocessing._run_pdal_pipeline_python", _unexpected_python)

    settings = ProcessingSettings(
        use_pdal_refinement=True,
        pdal_executable_path=str(pdal_exe),
    )

    tile, pdal_refinement = _load_lidar_tile(lidar_path, settings)

    assert tile.path == lidar_path
    assert pdal_refinement["used"] is True
    assert pdal_refinement["backend"] == "cli"
    assert pdal_refinement["source"] == "explicit_path"
    assert pdal_refinement["executable_path"] == str(pdal_exe.resolve(strict=False))
