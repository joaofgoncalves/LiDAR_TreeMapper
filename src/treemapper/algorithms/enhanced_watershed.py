from __future__ import annotations

from math import pi

import numpy as np
from skimage.feature import peak_local_max
from skimage.filters import gaussian
from skimage.measure import regionprops
from skimage.segmentation import watershed

from ..models import EnhancedWatershedConfig, SeedSet, SegmentationResult
from ..preprocessing import PreparedTile


def _empty_seeds() -> SeedSet:
    return SeedSet(
        label_ids=np.array([], dtype=int),
        rows=np.array([], dtype=int),
        cols=np.array([], dtype=int),
        xs=np.array([], dtype=float),
        ys=np.array([], dtype=float),
        heights=np.array([], dtype=float),
    )


def adaptive_lmf(
    chm_smoothed: np.ndarray,
    resolution: float,
    min_tree_height: float,
    slope: float,
    intercept: float,
) -> np.ndarray:
    vegetation = (chm_smoothed >= min_tree_height).astype(np.uint8)
    if not vegetation.any():
        return np.empty((0, 2), dtype=np.int64)
    min_px = max(2, int(min_tree_height / (2.0 * resolution)))
    candidates = peak_local_max(
        chm_smoothed,
        min_distance=min_px,
        threshold_abs=min_tree_height,
        labels=vegetation,
    )
    if len(candidates) == 0:
        return np.empty((0, 2), dtype=np.int64)

    rows, cols = chm_smoothed.shape
    kept: list[tuple[int, int]] = []
    for row, col in candidates.tolist():
        height = float(chm_smoothed[row, col])
        radius_px = max(1, int(np.ceil((intercept + slope * height) / resolution)))
        row0 = max(0, row - radius_px)
        row1 = min(rows, row + radius_px + 1)
        col0 = max(0, col - radius_px)
        col1 = min(cols, col + radius_px + 1)
        y_range, x_range = np.ogrid[row0 - row : row1 - row, col0 - col : col1 - col]
        circle = (y_range**2 + x_range**2) <= radius_px**2
        if height >= float(chm_smoothed[row0:row1, col0:col1][circle].max()):
            kept.append((int(row), int(col)))
    if not kept:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(kept, dtype=np.int64)


def _build_seed_set(prepared: PreparedTile, seed_rc: np.ndarray, chm_smoothed: np.ndarray) -> SeedSet:
    if seed_rc.size == 0:
        return _empty_seeds()
    rows = seed_rc[:, 0].astype(int, copy=False)
    cols = seed_rc[:, 1].astype(int, copy=False)
    xs, ys = prepared.chm.centers_from_indices(rows, cols)
    return SeedSet(
        label_ids=np.arange(1, seed_rc.shape[0] + 1, dtype=int),
        rows=rows,
        cols=cols,
        xs=xs,
        ys=ys,
        heights=chm_smoothed[rows, cols].astype(float, copy=False),
    )


def _renumber_pair(point_labels: np.ndarray, label_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique = np.unique(label_grid)
    unique = unique[unique > 0]
    if unique.size == 0:
        return (
            np.zeros_like(point_labels, dtype=np.int32),
            np.zeros_like(label_grid, dtype=np.int32),
            np.array([], dtype=np.int32),
        )
    lookup = np.zeros(int(unique.max()) + 1, dtype=np.int32)
    lookup[unique] = np.arange(1, unique.size + 1, dtype=np.int32)
    return lookup[point_labels], lookup[label_grid], unique.astype(np.int32, copy=False)


def _smart_filter(
    point_labels: np.ndarray,
    labels_2d: np.ndarray,
    chm_smoothed: np.ndarray,
    prepared: PreparedTile,
    normalized_heights: np.ndarray,
    min_tree_height: float,
    config: EnhancedWatershedConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    props = regionprops(labels_2d, intensity_image=chm_smoothed)
    valid_ids: set[int] = set()
    reject_counts = {f"F{i}": 0 for i in range(1, 11)}

    for prop in props:
        tree_id = int(prop.label)
        if tree_id <= 0:
            continue

        apex_height = float(prop.intensity_max)
        if apex_height < min_tree_height or apex_height > config.max_tree_height:
            reject_counts["F1"] += 1
            continue

        perimeter_px = float(prop.perimeter)
        circularity = 4.0 * pi * float(prop.area) / max(perimeter_px**2, 1e-9)
        if circularity < config.th_circ:
            reject_counts["F2"] += 1
            continue

        if float(prop.solidity) < config.th_solid:
            reject_counts["F3"] += 1
            continue

        if float(prop.eccentricity) > config.th_ecc:
            reject_counts["F4"] += 1
            continue

        crown_area = float(prop.area) * (prepared.chm.resolution**2)
        crown_radius = float(np.sqrt(crown_area / pi))
        allometric_ratio = crown_radius / max(apex_height, 0.01)
        if allometric_ratio < config.th_allom_lo or allometric_ratio > config.th_allom_hi:
            reject_counts["F5"] += 1
            continue

        mean_chm = float(prop.intensity_mean)
        roughness = (apex_height - mean_chm) / max(apex_height, 0.01)
        if roughness < config.th_rough:
            reject_counts["F6"] += 1
            continue

        if mean_chm > 0.0 and (apex_height / mean_chm) < config.th_apex_mean:
            reject_counts["F7"] += 1
            continue

        if crown_radius > config.max_crown_radius:
            reject_counts["F10"] += 1
            continue

        valid_ids.add(tree_id)

    if prepared.tile.return_number is not None and prepared.tile.number_of_returns is not None:
        is_single = (prepared.tile.return_number == 1) & (prepared.tile.number_of_returns == 1)
    else:
        is_single = np.zeros_like(point_labels, dtype=bool)

    final_valid: set[int] = set()
    sorted_order = np.argsort(point_labels)
    sorted_labels = point_labels[sorted_order]
    sorted_heights = normalized_heights[sorted_order]
    sorted_single = is_single[sorted_order]
    unique_labels, first = np.unique(sorted_labels, return_index=True)
    last = np.append(first[1:], len(sorted_labels))
    runs = {
        int(label): (int(start), int(end))
        for label, start, end in zip(unique_labels, first, last, strict=False)
        if label > 0
    }

    for tree_id in sorted(valid_ids):
        run = runs.get(tree_id)
        if run is None:
            continue
        start, end = run
        crown_heights = sorted_heights[start:end]
        single_mask = sorted_single[start:end]
        if crown_heights.size < 3:
            continue
        height = float(crown_heights.max())
        q75, q25 = np.percentile(crown_heights, [75, 25])
        vertical_spread = (q75 - q25) / max(height, 0.01)
        if vertical_spread < config.th_vspread:
            reject_counts["F8"] += 1
            continue
        single_fraction = float(single_mask.mean())
        if single_fraction > config.th_single_ret:
            reject_counts["F9"] += 1
            continue
        final_valid.add(tree_id)

    keep_ids = np.array(sorted(final_valid), dtype=np.int32)
    filtered_points = np.where(np.isin(point_labels, keep_ids), point_labels, 0).astype(np.int32)
    filtered_grid = np.where(np.isin(labels_2d, keep_ids), labels_2d, 0).astype(np.int32)
    return filtered_points, filtered_grid, reject_counts


def run(prepared: PreparedTile, min_tree_height: float, config: EnhancedWatershedConfig) -> SegmentationResult:
    if config.sigma < 0.0:
        raise ValueError("Enhanced watershed sigma must be non-negative.")
    if config.max_tree_height <= min_tree_height:
        raise ValueError("Enhanced watershed max tree height must exceed the minimum tree height.")
    if config.max_crown_radius <= 0.0:
        raise ValueError("Enhanced watershed max crown radius must be greater than zero.")

    base_chm = np.maximum(prepared.chm.data.astype(np.float32, copy=False), 0.0)
    if prepared.chm.mask is not None:
        base_chm = np.where(prepared.chm.mask, base_chm, 0.0)

    sigma_px = max(config.sigma / prepared.chm.resolution, 0.5) if config.sigma > 0.0 else 0.0
    if sigma_px > 0.0:
        chm_smoothed = gaussian(base_chm, sigma=sigma_px, preserve_range=True).astype(np.float32)
    else:
        chm_smoothed = base_chm.astype(np.float32, copy=False)
    chm_smoothed = np.where(prepared.exclusion_mask, 0.0, chm_smoothed)

    seed_rc = adaptive_lmf(
        chm_smoothed=chm_smoothed,
        resolution=prepared.chm.resolution,
        min_tree_height=min_tree_height,
        slope=config.window_slope,
        intercept=config.window_intercept,
    )
    seeds = _build_seed_set(prepared, seed_rc, chm_smoothed)
    markers = np.zeros_like(chm_smoothed, dtype=np.int32)
    if seeds.label_ids.size > 0:
        markers[seeds.rows, seeds.cols] = seeds.label_ids
    canopy_mask = chm_smoothed >= min_tree_height
    labels_2d = watershed(-chm_smoothed, markers=markers, mask=canopy_mask, compactness=config.compactness).astype(
        np.int32
    )

    point_rows, point_cols = prepared.chm.indices_from_xy(prepared.tile.x, prepared.tile.y, clip=True)
    point_labels = labels_2d[point_rows, point_cols].astype(np.int32, copy=False)
    if prepared.class_aware_mode:
        point_labels = np.where(prepared.canopy_candidate_mask, point_labels, 0).astype(np.int32, copy=False)
    filtered_points, filtered_grid, reject_counts = _smart_filter(
        point_labels=point_labels,
        labels_2d=labels_2d,
        chm_smoothed=chm_smoothed,
        prepared=prepared,
        normalized_heights=prepared.normalized_heights,
        min_tree_height=min_tree_height,
        config=config,
    )

    renumbered_points, renumbered_grid, original_ids = _renumber_pair(filtered_points, filtered_grid)
    if original_ids.size == 0:
        return SegmentationResult(
            name="enhanced_watershed",
            seeds=_empty_seeds(),
            labels=np.zeros_like(prepared.chm.data, dtype=np.int32),
            point_labels=np.zeros_like(point_labels, dtype=np.int32),
            metadata={"reject_counts": reject_counts},
        )

    seed_lookup = np.zeros(int(original_ids.max()) + 1, dtype=np.int32)
    seed_lookup[original_ids] = np.arange(1, original_ids.size + 1, dtype=np.int32)
    keep_seed_mask = np.isin(seeds.label_ids, original_ids)
    renumbered_seeds = SeedSet(
        label_ids=seed_lookup[seeds.label_ids[keep_seed_mask]],
        rows=seeds.rows[keep_seed_mask],
        cols=seeds.cols[keep_seed_mask],
        xs=seeds.xs[keep_seed_mask],
        ys=seeds.ys[keep_seed_mask],
        heights=seeds.heights[keep_seed_mask],
    )

    return SegmentationResult(
        name="enhanced_watershed",
        seeds=renumbered_seeds,
        labels=renumbered_grid,
        point_labels=renumbered_points,
        metadata={"reject_counts": reject_counts},
    )
