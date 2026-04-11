from __future__ import annotations

from math import pi
import time
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import Point, box
from shapely.ops import unary_union

from .models import RasterGrid, SeedSet, SegmentationResult
from .preprocessing import PreparedTile

PointAttributeMode = Literal["full", "minimal", "height_stats"]

_TREE_OUTPUT_COLUMNS = [
    "algorithm",
    "source",
    "tree_id",
    "tree_h",
    "h_mean",
    "h_p95",
    "h_std",
    "base_h",
    "crown_dpth",
    "crown_area",
    "crown_peri",
    "eq_diam",
    "diam_max",
    "diam_min",
    "elong",
    "compact",
    "solidity",
    "relief",
    "pt_count",
    "seed_h",
    "seed_x",
    "seed_y",
    "wave_scale",
    "geometry",
]

_FAST_TREE_OUTPUT_COLUMNS = [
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

_FAST_HEIGHT_STATS_TREE_OUTPUT_COLUMNS = [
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

_POSTPROCESS_TIMING_KEYS = (
    "spatial_outputs",
    "point_metric_assignment",
    "crown_polygon_metrics",
    "geodataframe_build",
)


def _new_postprocess_timing() -> dict[str, float]:
    return {key: 0.0 for key in _POSTPROCESS_TIMING_KEYS}


def _add_elapsed(timings: dict[str, float], key: str, started_at: float) -> None:
    timings[key] = timings.get(key, 0.0) + (time.perf_counter() - started_at)


def _round_timings(timings: dict[str, float]) -> dict[str, float]:
    return {key: round(float(timings.get(key, 0.0)), 6) for key in _POSTPROCESS_TIMING_KEYS}


def polygons_to_labels(
    polygons: dict[int, object],
    grid: RasterGrid,
    min_tree_height: float,
    canopy: np.ndarray,
) -> np.ndarray:
    labels = np.zeros_like(grid.data, dtype=np.int32)
    if not polygons:
        return labels
    for label_id, polygon in polygons.items():
        minx, miny, maxx, maxy = polygon.bounds
        col0 = max(int(np.floor((minx - grid.xmin) / grid.resolution)), 0)
        col1 = min(int(np.ceil((maxx - grid.xmin) / grid.resolution)), grid.data.shape[1] - 1)
        row0 = max(int(np.floor((miny - grid.ymin) / grid.resolution)), 0)
        row1 = min(int(np.ceil((maxy - grid.ymin) / grid.resolution)), grid.data.shape[0] - 1)
        if row1 < row0 or col1 < col0:
            continue
        rows, cols = np.meshgrid(
            np.arange(row0, row1 + 1, dtype=int),
            np.arange(col0, col1 + 1, dtype=int),
            indexing="ij",
        )
        xs, ys = grid.centers_from_indices(rows.ravel(), cols.ravel())
        inside = contains_xy(polygon, xs, ys)
        if inside.any():
            inside_rows = rows.ravel()[inside]
            inside_cols = cols.ravel()[inside]
            keep = (labels[inside_rows, inside_cols] == 0) & (canopy[inside_rows, inside_cols] >= min_tree_height)
            labels[inside_rows[keep], inside_cols[keep]] = int(label_id)
    return labels


def labels_to_polygons(labels: np.ndarray, grid: RasterGrid) -> dict[int, object]:
    polygons: dict[int, object] = {}
    unique_labels = np.unique(labels)
    for label_id in unique_labels:
        if label_id <= 0:
            continue
        rows, cols = np.where(labels == label_id)
        if rows.size == 0:
            continue
        cells = [
            box(
                grid.xmin + col * grid.resolution,
                grid.ymin + row * grid.resolution,
                grid.xmin + (col + 1) * grid.resolution,
                grid.ymin + (row + 1) * grid.resolution,
            )
            for row, col in zip(rows.tolist(), cols.tolist(), strict=False)
        ]
        polygons[int(label_id)] = unary_union(cells).buffer(0)
    return polygons


def ensure_spatial_outputs(
    result: SegmentationResult,
    grid: RasterGrid,
    min_tree_height: float,
) -> tuple[np.ndarray, dict[int, object]]:
    labels = result.labels
    polygons = result.polygons
    if labels is None and polygons is None:
        raise ValueError("Segmentation result does not contain labels or polygons.")
    if labels is None and polygons is not None:
        labels = polygons_to_labels(polygons, grid, min_tree_height, grid.data)
    if polygons is None and labels is not None:
        polygons = labels_to_polygons(labels, grid)
    assert labels is not None
    assert polygons is not None
    return labels, polygons


def _seed_lookup(seeds: SeedSet) -> dict[int, dict[str, float]]:
    lookup: dict[int, dict[str, float]] = {}
    for label_id, x, y, height in zip(seeds.label_ids, seeds.xs, seeds.ys, seeds.heights, strict=False):
        lookup[int(label_id)] = {"x": float(x), "y": float(y), "height": float(height)}
    return lookup


def _scale_lookup(seeds: SeedSet) -> dict[int, float]:
    if seeds.scales is None or seeds.scales.size != seeds.label_ids.size:
        return {}
    return {
        int(label_id): float(scale)
        for label_id, scale in zip(seeds.label_ids, seeds.scales, strict=False)
    }


def _polygon_axis_lengths(polygon: object) -> tuple[float, float]:
    rect = polygon.minimum_rotated_rectangle
    coords = list(rect.exterior.coords)
    if len(coords) < 5:
        return 0.0, 0.0
    lengths = []
    for idx in range(4):
        x1, y1 = coords[idx]
        x2, y2 = coords[idx + 1]
        lengths.append(float(np.hypot(x2 - x1, y2 - y1)))
    lengths = sorted(lengths)
    return lengths[-1], lengths[0]


def _empty_geodataframe(
    crs: object | None,
    columns: list[str] | None = None,
) -> gpd.GeoDataFrame:
    frame = pd.DataFrame(columns=columns or _TREE_OUTPUT_COLUMNS)
    frame["geometry"] = pd.Series(dtype=object)
    return gpd.GeoDataFrame(frame, geometry="geometry", crs=crs)


def _build_full_geodataframes(
    prepared: PreparedTile,
    result: SegmentationResult,
    min_tree_height: float,
    include_crown_geometries: bool,
    timings: dict[str, float],
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, dict[str, int]]:
    spatial_started_at = time.perf_counter()
    labels, polygons = ensure_spatial_outputs(result, prepared.chm, min_tree_height)
    _add_elapsed(timings, "spatial_outputs", spatial_started_at)

    point_started_at = time.perf_counter()
    point_mask = prepared.analysis_point_mask
    point_x = prepared.tile.x[point_mask]
    point_y = prepared.tile.y[point_mask]
    point_h = prepared.normalized_heights[point_mask]
    if result.point_labels is not None:
        if result.point_labels.shape[0] != prepared.tile.x.shape[0]:
            raise ValueError("Point-label output does not match the input point-cloud length.")
        point_labels = result.point_labels[point_mask]
    else:
        point_labels = labels[prepared.analysis_rows, prepared.analysis_cols]
    seed_lookup = _seed_lookup(result.seeds)
    scale_lookup = _scale_lookup(result.seeds)
    _add_elapsed(timings, "point_metric_assignment", point_started_at)

    point_records: list[dict[str, object]] = []
    crown_records: list[dict[str, object]] | None = [] if include_crown_geometries else None
    rejected_for_low_candidate_points = 0

    for label_id, polygon in polygons.items():
        point_started_at = time.perf_counter()
        label_mask = labels == label_id
        if not label_mask.any():
            _add_elapsed(timings, "point_metric_assignment", point_started_at)
            continue
        crown_heights = prepared.chm.data[label_mask]
        label_points = point_labels == label_id
        tree_point_x = seed_lookup[label_id]["x"]
        tree_point_y = seed_lookup[label_id]["y"]
        tree_height = float(seed_lookup[label_id]["height"])
        point_count = int(label_points.sum())
        if prepared.class_aware_mode and point_count < 3:
            rejected_for_low_candidate_points += 1
            _add_elapsed(timings, "point_metric_assignment", point_started_at)
            continue
        if point_count > 0:
            local_heights = point_h[label_points]
            local_x = point_x[label_points]
            local_y = point_y[label_points]
            max_idx = int(np.argmax(local_heights))
            tree_height = float(local_heights[max_idx])
            tree_point_x = float(local_x[max_idx])
            tree_point_y = float(local_y[max_idx])
            base_height = float(np.percentile(local_heights, 15))
            mean_height = float(local_heights.mean())
            p95_height = float(np.percentile(local_heights, 95))
            std_height = float(local_heights.std())
        else:
            base_height = float(np.nanmin(crown_heights))
            mean_height = float(np.nanmean(crown_heights))
            p95_height = float(np.nanpercentile(crown_heights, 95))
            std_height = float(np.nanstd(crown_heights))
        _add_elapsed(timings, "point_metric_assignment", point_started_at)

        crown_started_at = time.perf_counter()
        crown_area = float(polygon.area)
        crown_perimeter = float(polygon.length)
        max_diameter, min_diameter = _polygon_axis_lengths(polygon)
        convex_area = float(polygon.convex_hull.area)
        crown_depth = max(tree_height - base_height, 0.0)
        compactness = 0.0 if crown_perimeter == 0 else 4.0 * pi * crown_area / (crown_perimeter**2)
        elongation = 0.0 if min_diameter == 0 else max_diameter / min_diameter
        solidity = 0.0 if convex_area == 0 else crown_area / convex_area
        equivalent_diameter = 0.0 if crown_area <= 0 else 2.0 * np.sqrt(crown_area / pi)
        relief_ratio = 0.0 if crown_depth == 0 else (mean_height - base_height) / crown_depth
        _add_elapsed(timings, "crown_polygon_metrics", crown_started_at)

        attrs = {
            "algorithm": result.name,
            "source": prepared.tile.path.name,
            "tree_id": int(label_id),
            "tree_h": tree_height,
            "h_mean": mean_height,
            "h_p95": p95_height,
            "h_std": std_height,
            "base_h": base_height,
            "crown_dpth": crown_depth,
            "crown_area": crown_area,
            "crown_peri": crown_perimeter,
            "eq_diam": equivalent_diameter,
            "diam_max": max_diameter,
            "diam_min": min_diameter,
            "elong": elongation,
            "compact": compactness,
            "solidity": solidity,
            "relief": relief_ratio,
            "pt_count": point_count,
            "seed_h": seed_lookup[label_id]["height"],
            "seed_x": seed_lookup[label_id]["x"],
            "seed_y": seed_lookup[label_id]["y"],
            "wave_scale": scale_lookup.get(label_id),
        }
        point_records.append(attrs | {"geometry": Point(tree_point_x, tree_point_y)})
        if crown_records is not None:
            crown_records.append(attrs | {"geometry": polygon})

    gdf_started_at = time.perf_counter()
    if point_records:
        tree_gdf = gpd.GeoDataFrame(point_records, geometry="geometry", crs=prepared.tile.crs)
    else:
        tree_gdf = _empty_geodataframe(prepared.tile.crs)
    if crown_records:
        crown_gdf = gpd.GeoDataFrame(crown_records, geometry="geometry", crs=prepared.tile.crs)
    else:
        crown_gdf = _empty_geodataframe(prepared.tile.crs)
    if not tree_gdf.empty:
        tree_gdf.sort_values(["source", "tree_id"], inplace=True)
        tree_gdf.reset_index(drop=True, inplace=True)
    if not crown_gdf.empty:
        crown_gdf.sort_values(["source", "tree_id"], inplace=True)
        crown_gdf.reset_index(drop=True, inplace=True)
    _add_elapsed(timings, "geodataframe_build", gdf_started_at)
    return tree_gdf, crown_gdf, {"rejected_for_low_candidate_points": rejected_for_low_candidate_points}


def _minimal_label_ids(
    result: SegmentationResult,
    labels: np.ndarray | None,
    point_labels: np.ndarray | None,
) -> list[int]:
    if labels is not None:
        return [int(label_id) for label_id in np.unique(labels) if int(label_id) > 0]
    if point_labels is not None:
        return [int(label_id) for label_id in np.unique(point_labels) if int(label_id) > 0]
    return [int(label_id) for label_id in result.seeds.label_ids]


def _nearest_seed_point_labels(
    point_x: np.ndarray,
    point_y: np.ndarray,
    seeds: SeedSet,
) -> np.ndarray | None:
    if point_x.size == 0 or seeds.label_ids.size == 0:
        return None
    tree = cKDTree(np.column_stack([seeds.xs, seeds.ys]))
    _, indices = tree.query(np.column_stack([point_x, point_y]), k=1)
    return seeds.label_ids[np.asarray(indices, dtype=np.int64)].astype(np.int32, copy=False)


def _build_fast_tree_geodataframes(
    prepared: PreparedTile,
    result: SegmentationResult,
    timings: dict[str, float],
    include_height_stats: bool,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, dict[str, int | str]]:
    spatial_started_at = time.perf_counter()
    labels = result.labels
    _add_elapsed(timings, "spatial_outputs", spatial_started_at)

    point_started_at = time.perf_counter()
    point_mask = prepared.analysis_point_mask
    point_x = prepared.tile.x[point_mask]
    point_y = prepared.tile.y[point_mask]
    point_h = prepared.normalized_heights[point_mask]
    if result.point_labels is not None:
        if result.point_labels.shape[0] != prepared.tile.x.shape[0]:
            raise ValueError("Point-label output does not match the input point-cloud length.")
        point_labels = result.point_labels[point_mask]
        point_assignment_source = "point_labels"
    elif labels is not None:
        point_labels = labels[prepared.analysis_rows, prepared.analysis_cols]
        point_assignment_source = "labels"
    elif include_height_stats:
        point_labels = _nearest_seed_point_labels(point_x, point_y, result.seeds)
        point_assignment_source = "nearest_seed" if point_labels is not None else "none"
    else:
        point_labels = None
        point_assignment_source = "none"
    label_ids = _minimal_label_ids(result, labels, point_labels)
    seed_lookup = _seed_lookup(result.seeds)
    scale_lookup = _scale_lookup(result.seeds)

    point_records: list[dict[str, object]] = []
    rejected_for_low_candidate_points = 0
    fast_minimal_seed_fallbacks = 0
    fast_height_stats_seed_fallbacks = 0
    missing_seed_records = 0
    for label_id in label_ids:
        seed = seed_lookup.get(label_id)
        if seed is None:
            missing_seed_records += 1
            continue
        tree_point_x = seed["x"]
        tree_point_y = seed["y"]
        tree_height = seed["height"]
        point_count = 0
        local_heights: np.ndarray | None = None
        if point_labels is not None:
            label_points = point_labels == label_id
            point_count = int(label_points.sum())
            if prepared.class_aware_mode and point_count < 3:
                rejected_for_low_candidate_points += 1
                continue
            if point_count > 0:
                local_heights = point_h[label_points]
                local_x = point_x[label_points]
                local_y = point_y[label_points]
                max_idx = int(np.argmax(local_heights))
                tree_height = float(local_heights[max_idx])
                tree_point_x = float(local_x[max_idx])
                tree_point_y = float(local_y[max_idx])
            else:
                fast_minimal_seed_fallbacks += 1
        else:
            fast_minimal_seed_fallbacks += 1
        attrs = {
            "algorithm": result.name,
            "source": prepared.tile.path.name,
            "tree_id": int(label_id),
            "tree_h": float(tree_height),
        }
        if include_height_stats:
            label_mask = labels == label_id if labels is not None else None
            if local_heights is not None and local_heights.size > 0:
                base_height = float(np.percentile(local_heights, 15))
                mean_height = float(local_heights.mean())
                p95_height = float(np.percentile(local_heights, 95))
                std_height = float(local_heights.std())
            elif label_mask is not None and label_mask.any():
                crown_heights = prepared.chm.data[label_mask]
                base_height = float(np.nanmin(crown_heights))
                mean_height = float(np.nanmean(crown_heights))
                p95_height = float(np.nanpercentile(crown_heights, 95))
                std_height = float(np.nanstd(crown_heights))
                fast_height_stats_seed_fallbacks += 1
            else:
                base_height = float(tree_height)
                mean_height = float(tree_height)
                p95_height = float(tree_height)
                std_height = 0.0
                fast_height_stats_seed_fallbacks += 1
            attrs.update(
                {
                    "h_mean": mean_height,
                    "h_p95": p95_height,
                    "h_std": std_height,
                    "base_h": base_height,
                }
            )
        attrs.update(
            {
                "pt_count": point_count,
                "seed_h": seed["height"],
                "seed_x": seed["x"],
                "seed_y": seed["y"],
                "wave_scale": scale_lookup.get(label_id),
            }
        )
        point_records.append(attrs | {"geometry": Point(tree_point_x, tree_point_y)})
    _add_elapsed(timings, "point_metric_assignment", point_started_at)

    gdf_started_at = time.perf_counter()
    output_columns = _FAST_HEIGHT_STATS_TREE_OUTPUT_COLUMNS if include_height_stats else _FAST_TREE_OUTPUT_COLUMNS
    if point_records:
        tree_gdf = gpd.GeoDataFrame(point_records, geometry="geometry", crs=prepared.tile.crs)
    else:
        tree_gdf = _empty_geodataframe(prepared.tile.crs, columns=output_columns)
    crown_gdf = _empty_geodataframe(prepared.tile.crs)
    if not tree_gdf.empty:
        tree_gdf.sort_values(["source", "tree_id"], inplace=True)
        tree_gdf.reset_index(drop=True, inplace=True)
    _add_elapsed(timings, "geodataframe_build", gdf_started_at)
    return (
        tree_gdf,
        crown_gdf,
        {
            "rejected_for_low_candidate_points": rejected_for_low_candidate_points,
            "fast_minimal_seed_fallbacks": fast_minimal_seed_fallbacks,
            "fast_height_stats_seed_fallbacks": fast_height_stats_seed_fallbacks,
            "missing_seed_records": missing_seed_records,
            "point_assignment_source": point_assignment_source,
        },
    )


def build_geodataframes(
    prepared: PreparedTile,
    result: SegmentationResult,
    min_tree_height: float,
    include_crown_geometries: bool = True,
    point_attribute_mode: PointAttributeMode = "full",
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, dict[str, object]]:
    if point_attribute_mode not in {"full", "minimal", "height_stats"}:
        raise ValueError(f"Unsupported point attribute mode: {point_attribute_mode}")
    timings = _new_postprocess_timing()
    if point_attribute_mode in {"minimal", "height_stats"}:
        tree_gdf, crown_gdf, metadata = _build_fast_tree_geodataframes(
            prepared,
            result,
            timings,
            include_height_stats=point_attribute_mode == "height_stats",
        )
    else:
        tree_gdf, crown_gdf, metadata = _build_full_geodataframes(
            prepared,
            result,
            min_tree_height,
            include_crown_geometries=include_crown_geometries,
            timings=timings,
        )
    metadata["point_attribute_mode"] = point_attribute_mode
    metadata["timing_seconds"] = _round_timings(timings)
    return tree_gdf, crown_gdf, metadata
