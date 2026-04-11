from __future__ import annotations

from pathlib import Path

import numpy as np

import treemapper.postprocessing as postprocessing
from treemapper.models import PointCloudTile, RasterGrid, SeedSet, SegmentationResult
from treemapper.preprocessing import PreparedTile


MINIMAL_TREE_COLUMNS = [
    "algorithm",
    "source",
    "tree_id",
    "tree_h",
    "pt_count",
    "seed_h",
    "seed_x",
    "seed_y",
    "wave_scale",
    "geometry",
]

HEIGHT_STATS_TREE_COLUMNS = [
    "algorithm",
    "source",
    "tree_id",
    "tree_h",
    "h_mean",
    "h_p95",
    "h_std",
    "base_h",
    "pt_count",
    "seed_h",
    "seed_x",
    "seed_y",
    "wave_scale",
    "geometry",
]


def _prepared_tile(class_aware_mode: bool = False) -> PreparedTile:
    x = np.array([0.5, 1.5, 0.5, 1.5])
    y = np.array([0.5, 0.5, 1.5, 1.5])
    normalized = np.array([5.0, 7.0, 2.0, 6.0])
    grid = RasterGrid(
        data=np.array([[5.0, 7.0], [2.0, 6.0]]),
        xmin=0.0,
        ymin=0.0,
        resolution=1.0,
    )
    tile = PointCloudTile(
        path=Path("tile.las"),
        x=x,
        y=y,
        z=normalized,
        classification=None,
        return_number=None,
        number_of_returns=None,
        height_above_ground=None,
        crs="EPSG:32629",
        bounds=(0.0, 0.0, 2.0, 2.0),
    )
    return PreparedTile(
        tile=tile,
        normalized_heights=normalized,
        ground=grid,
        dem=grid,
        dsm=grid,
        chm=grid,
        exclusion_mask=np.zeros(grid.shape, dtype=bool),
        support_mask=np.ones(grid.shape, dtype=bool),
        canopy_candidate_mask=np.ones(x.shape, dtype=bool),
        analysis_point_mask=np.ones(x.shape, dtype=bool),
        analysis_rows=np.array([0, 0, 1, 1]),
        analysis_cols=np.array([0, 1, 0, 1]),
        class_aware_mode=class_aware_mode,
        classification_audit={},
    )


def _segmentation_result() -> SegmentationResult:
    seeds = SeedSet(
        label_ids=np.array([1, 2]),
        rows=np.array([0, 1]),
        cols=np.array([1, 1]),
        xs=np.array([1.5, 1.5]),
        ys=np.array([0.5, 1.5]),
        heights=np.array([7.0, 6.0]),
        scales=np.array([4.0, 5.0]),
    )
    return SegmentationResult(
        name="variable_window",
        seeds=seeds,
        labels=np.array([[1, 1], [0, 2]], dtype=np.int32),
    )


def test_fast_minimal_point_mode_does_not_materialize_polygons(monkeypatch) -> None:
    prepared = _prepared_tile()
    result = _segmentation_result()

    def _boom(*args, **kwargs):
        raise AssertionError("minimal point mode must not convert labels to polygons")

    monkeypatch.setattr(postprocessing, "labels_to_polygons", _boom)

    trees, crowns, metadata = postprocessing.build_geodataframes(
        prepared,
        result,
        min_tree_height=3.0,
        include_crown_geometries=False,
        point_attribute_mode="minimal",
    )

    assert list(trees.columns) == MINIMAL_TREE_COLUMNS
    assert len(trees) == 2
    assert crowns.empty
    assert "crown_area" not in trees.columns
    assert "h_p95" not in trees.columns
    assert trees.loc[trees["tree_id"] == 1, "tree_h"].iloc[0] == 7.0
    assert trees.loc[trees["tree_id"] == 1, "pt_count"].iloc[0] == 2
    assert metadata["point_attribute_mode"] == "minimal"
    assert metadata["timing_seconds"]["crown_polygon_metrics"] == 0.0


def test_fast_height_stats_point_mode_keeps_height_stats_without_polygons(monkeypatch) -> None:
    prepared = _prepared_tile()
    result = _segmentation_result()

    def _boom(*args, **kwargs):
        raise AssertionError("height-stats fast point mode must not convert labels to polygons")

    monkeypatch.setattr(postprocessing, "labels_to_polygons", _boom)

    trees, crowns, metadata = postprocessing.build_geodataframes(
        prepared,
        result,
        min_tree_height=3.0,
        include_crown_geometries=False,
        point_attribute_mode="height_stats",
    )

    assert list(trees.columns) == HEIGHT_STATS_TREE_COLUMNS
    assert len(trees) == 2
    assert crowns.empty
    assert "crown_area" not in trees.columns
    assert "crown_dpth" not in trees.columns
    first = trees.loc[trees["tree_id"] == 1].iloc[0]
    assert first["tree_h"] == 7.0
    assert first["pt_count"] == 2
    assert np.isclose(first["h_mean"], 6.0)
    assert np.isclose(first["h_p95"], 6.9)
    assert np.isclose(first["h_std"], 1.0)
    assert np.isclose(first["base_h"], 5.3)
    assert metadata["point_attribute_mode"] == "height_stats"
    assert metadata["point_assignment_source"] == "labels"
    assert metadata["timing_seconds"]["crown_polygon_metrics"] == 0.0


def test_fast_height_stats_point_mode_uses_nearest_seed_assignment_without_labels() -> None:
    prepared = _prepared_tile()
    result = _segmentation_result()
    result.labels = None

    trees, crowns, metadata = postprocessing.build_geodataframes(
        prepared,
        result,
        min_tree_height=3.0,
        include_crown_geometries=False,
        point_attribute_mode="height_stats",
    )

    assert not trees.empty
    assert crowns.empty
    assert "h_mean" in trees.columns
    assert "crown_area" not in trees.columns
    assert trees["pt_count"].sum() == 4
    assert metadata["point_assignment_source"] == "nearest_seed"
    assert metadata["timing_seconds"]["crown_polygon_metrics"] == 0.0


def test_full_point_mode_keeps_crown_derived_point_attributes() -> None:
    prepared = _prepared_tile()
    result = _segmentation_result()

    trees, crowns, metadata = postprocessing.build_geodataframes(
        prepared,
        result,
        min_tree_height=3.0,
        include_crown_geometries=False,
        point_attribute_mode="full",
    )

    assert not trees.empty
    assert crowns.empty
    assert "crown_area" in trees.columns
    assert "h_p95" in trees.columns
    assert trees["crown_area"].notna().all()
    assert metadata["point_attribute_mode"] == "full"
    for key in (
        "spatial_outputs",
        "point_metric_assignment",
        "crown_polygon_metrics",
        "geodataframe_build",
    ):
        assert key in metadata["timing_seconds"]
        assert metadata["timing_seconds"][key] >= 0.0
