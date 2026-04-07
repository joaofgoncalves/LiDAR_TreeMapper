from __future__ import annotations

from math import pi

import numpy as np
from scipy.ndimage import maximum_filter
from shapely.geometry import Polygon

from ..models import RasterGrid, SeedSet


def _window_radius_from_height(
    heights: np.ndarray,
    slope: float,
    intercept: float,
    resolution: float,
    max_window_size: float,
) -> np.ndarray:
    size_m = np.clip(intercept + slope * heights, intercept, max_window_size)
    radius_px = np.maximum(1, np.ceil(0.5 * size_m / resolution).astype(int))
    return radius_px


def _non_maximum_suppression(
    rows: np.ndarray,
    cols: np.ndarray,
    scores: np.ndarray,
    resolution: float,
    min_separation: float,
) -> np.ndarray:
    if rows.size == 0:
        return np.array([], dtype=int)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    min_dist_px = min_separation / resolution
    for idx in order:
        if not keep:
            keep.append(int(idx))
            continue
        dr = rows[keep] - rows[idx]
        dc = cols[keep] - cols[idx]
        if np.hypot(dr, dc).min() >= min_dist_px:
            keep.append(int(idx))
    return np.array(keep, dtype=int)


def detect_variable_window_seeds(
    chm: RasterGrid,
    min_tree_height: float,
    slope: float,
    intercept: float,
    max_window_size: float,
    min_separation: float,
) -> SeedSet:
    canopy = chm.data
    mask = canopy >= min_tree_height
    candidate_rows, candidate_cols = np.where(mask)
    if candidate_rows.size == 0:
        return SeedSet(
            label_ids=np.array([], dtype=int),
            rows=np.array([], dtype=int),
            cols=np.array([], dtype=int),
            xs=np.array([], dtype=float),
            ys=np.array([], dtype=float),
            heights=np.array([], dtype=float),
        )
    heights = canopy[candidate_rows, candidate_cols]
    radii = _window_radius_from_height(heights, slope, intercept, chm.resolution, max_window_size)
    peak_mask = np.zeros(candidate_rows.size, dtype=bool)
    for radius in np.unique(radii):
        group = np.where(radii == radius)[0]
        window = 2 * int(radius) + 1
        local_max = maximum_filter(canopy, size=window, mode="nearest")
        group_rows = candidate_rows[group]
        group_cols = candidate_cols[group]
        peak_mask[group] = canopy[group_rows, group_cols] >= local_max[group_rows, group_cols] - 1e-9
    peak_rows = candidate_rows[peak_mask]
    peak_cols = candidate_cols[peak_mask]
    peak_heights = canopy[peak_rows, peak_cols]
    keep = _non_maximum_suppression(peak_rows, peak_cols, peak_heights, chm.resolution, min_separation)
    peak_rows = peak_rows[keep]
    peak_cols = peak_cols[keep]
    peak_heights = peak_heights[keep]
    xs, ys = chm.centers_from_indices(peak_rows, peak_cols)
    label_ids = np.arange(1, peak_rows.size + 1, dtype=int)
    return SeedSet(
        label_ids=label_ids,
        rows=peak_rows.astype(int),
        cols=peak_cols.astype(int),
        xs=xs,
        ys=ys,
        heights=peak_heights,
    )


def build_markers(chm: RasterGrid, seeds: SeedSet) -> np.ndarray:
    markers = np.zeros_like(chm.data, dtype=np.int32)
    markers[seeds.rows, seeds.cols] = seeds.label_ids
    return markers


def radial_crown_polygon(
    chm: RasterGrid,
    seed_row: int,
    seed_col: int,
    seed_height: float,
    radial_step: float,
    radial_drop_fraction: float,
    max_crown_factor: float,
    num_directions: int = 24,
) -> Polygon:
    max_radius = max(2.0, seed_height * max_crown_factor)
    boundary: list[tuple[float, float]] = []
    seed_x, seed_y = chm.centers_from_indices(np.array([seed_row]), np.array([seed_col]))
    origin_x = float(seed_x[0])
    origin_y = float(seed_y[0])
    threshold = max(seed_height * radial_drop_fraction, 0.7)
    directions = np.linspace(0.0, 2.0 * pi, num=num_directions, endpoint=False)
    for angle in directions:
        chosen_x = origin_x
        chosen_y = origin_y
        for dist in np.arange(radial_step, max_radius + radial_step, radial_step):
            x = origin_x + np.cos(angle) * dist
            y = origin_y + np.sin(angle) * dist
            row, col = chm.indices_from_xy(np.array([x]), np.array([y]), clip=True)
            height = float(chm.data[row[0], col[0]])
            chosen_x = x
            chosen_y = y
            if height <= threshold or height <= seed_height * 0.25:
                break
        boundary.append((chosen_x, chosen_y))
    polygon = Polygon(boundary)
    if polygon.area <= 0.0:
        radius = max(radial_step * 2.0, min(max_radius, 2.0))
        return Polygon(
            [
                (origin_x + np.cos(angle) * radius, origin_y + np.sin(angle) * radius)
                for angle in directions
            ]
        )
    return polygon.buffer(0)
