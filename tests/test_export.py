from __future__ import annotations

from pathlib import Path
import uuid

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon

import treemapper.export as export_module
from treemapper.export import combine_batch_algorithm_outputs, export_algorithm_outputs


def _make_test_dir(name: str) -> Path:
    root = Path(__file__).resolve().parents[1] / ".test-runs" / f"{name}_{uuid.uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _tree_gdf(source: str, tree_id: int, x: float, y: float) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        [
            {
                "algorithm": "variable_window",
                "source": source,
                "tree_id": tree_id,
                "tree_h": 15.0 + tree_id,
                "h_p95": 14.5 + tree_id,
                "pt_count": 20 + tree_id,
                "geometry": Point(x, y),
            }
        ],
        geometry="geometry",
        crs="EPSG:32629",
    )


def _crown_gdf(source: str, tree_id: int, x: float, y: float) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        [
            {
                "algorithm": "variable_window",
                "source": source,
                "tree_id": tree_id,
                "crown_area": 12.0 + tree_id,
                "geometry": Polygon(
                    [
                        (x - 1.0, y - 1.0),
                        (x + 1.0, y - 1.0),
                        (x + 1.0, y + 1.0),
                        (x - 1.0, y + 1.0),
                    ]
                ),
            }
        ],
        geometry="geometry",
        crs="EPSG:32629",
    )


def test_combine_batch_algorithm_outputs_writes_merged_shapefiles() -> None:
    tmp_path = _make_test_dir("export_combine_batch")
    source_dir = tmp_path / "source_outputs"
    combined_dir = tmp_path / "combined_outputs"
    source_dir.mkdir(parents=True, exist_ok=True)

    first = export_algorithm_outputs(
        source_path=Path("tile_a.las"),
        algorithm_name="variable_window",
        output_dir=source_dir,
        output_format="shapefile",
        trees_gdf=_tree_gdf("tile_a.las", 1, 10.0, 10.0),
        crowns_gdf=_crown_gdf("tile_a.las", 1, 10.0, 10.0),
    )
    second = export_algorithm_outputs(
        source_path=Path("tile_b.las"),
        algorithm_name="variable_window",
        output_dir=source_dir,
        output_format="shapefile",
        trees_gdf=_tree_gdf("tile_b.las", 2, 20.0, 20.0),
        crowns_gdf=_crown_gdf("tile_b.las", 2, 20.0, 20.0),
    )

    results = [
        {
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(first.trees_path),
                    "crowns_path": str(first.crowns_path),
                }
            ]
        },
        {
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(second.trees_path),
                    "crowns_path": str(second.crowns_path),
                }
            ]
        },
    ]

    combined = combine_batch_algorithm_outputs(results, combined_dir, "shapefile")

    trees_path = combined["variable_window"]["trees"]
    crowns_path = combined["variable_window"]["crowns"]
    assert trees_path.exists()
    assert crowns_path.exists()

    trees = gpd.read_file(trees_path)
    crowns = gpd.read_file(crowns_path)
    assert len(trees) == 2
    assert len(crowns) == 2
    assert set(trees["source"]) == {"tile_a.las", "tile_b.las"}


def test_combine_batch_algorithm_outputs_preserves_numeric_columns_with_mixed_partial_dtypes(monkeypatch) -> None:
    tmp_path = _make_test_dir("export_combine_batch_dtypes")
    source_dir = tmp_path / "source_outputs"
    combined_dir = tmp_path / "combined_outputs"
    source_dir.mkdir(parents=True, exist_ok=True)

    first = export_algorithm_outputs(
        source_path=Path("tile_a.las"),
        algorithm_name="variable_window",
        output_dir=source_dir,
        output_format="shapefile",
        trees_gdf=_tree_gdf("tile_a.las", 1, 10.0, 10.0),
        crowns_gdf=_crown_gdf("tile_a.las", 1, 10.0, 10.0),
    )
    second = export_algorithm_outputs(
        source_path=Path("tile_b.las"),
        algorithm_name="variable_window",
        output_dir=source_dir,
        output_format="shapefile",
        trees_gdf=_tree_gdf("tile_b.las", 2, 20.0, 20.0),
        crowns_gdf=_crown_gdf("tile_b.las", 2, 20.0, 20.0),
    )

    partial = gpd.read_file(first.trees_path)
    assert pd.api.types.is_integer_dtype(partial["tree_id"])
    assert pd.api.types.is_float_dtype(partial["tree_h"])
    assert pd.api.types.is_float_dtype(partial["h_p95"])
    assert pd.api.types.is_integer_dtype(partial["pt_count"])

    real_read = export_module._read_dataframe

    def _stringy_read(path: Path, layer: str | None = None) -> gpd.GeoDataFrame:
        frame = real_read(path, layer=layer)
        path = Path(path)
        if path == second.trees_path:
            for column in ("tree_id", "tree_h", "h_p95", "pt_count"):
                frame[column] = frame[column].map(lambda value: None if pd.isna(value) else str(value)).astype(object)
        return frame

    monkeypatch.setattr(export_module, "_read_dataframe", _stringy_read)

    results = [
        {
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(first.trees_path),
                    "crowns_path": str(first.crowns_path),
                }
            ]
        },
        {
            "outputs": [
                {
                    "name": "variable_window",
                    "trees_path": str(second.trees_path),
                    "crowns_path": str(second.crowns_path),
                }
            ]
        },
    ]

    combined = combine_batch_algorithm_outputs(results, combined_dir, "shapefile")
    trees = gpd.read_file(combined["variable_window"]["trees"])

    assert pd.api.types.is_integer_dtype(trees["tree_id"])
    assert pd.api.types.is_float_dtype(trees["tree_h"])
    assert pd.api.types.is_float_dtype(trees["h_p95"])
    assert pd.api.types.is_integer_dtype(trees["pt_count"])
    assert trees["tree_h"].tolist() == [16.0, 17.0]
    assert trees["h_p95"].tolist() == [15.5, 16.5]
    assert trees["pt_count"].tolist() == [21, 22]
