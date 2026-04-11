from __future__ import annotations

import numpy as np

from ..models import DalponteConfig, RasterGrid, SegmentationResult
from .common import detect_variable_window_seeds


def run(
    chm: RasterGrid,
    min_tree_height: float,
    config: DalponteConfig,
    build_labels: bool = True,
) -> SegmentationResult:
    seeds = detect_variable_window_seeds(
        chm=chm,
        min_tree_height=min_tree_height,
        slope=config.window_slope,
        intercept=config.window_intercept,
        max_window_size=config.max_window_size,
        min_separation=config.min_separation,
    )
    if not build_labels:
        return SegmentationResult(
            name="dalponte",
            seeds=seeds,
            metadata={"crown_segmentation_built": False},
        )
    labels = np.zeros_like(chm.data, dtype=np.int32)
    if seeds.label_ids.size == 0:
        return SegmentationResult(name="dalponte", seeds=seeds, labels=labels)

    labels[seeds.rows, seeds.cols] = seeds.label_ids
    seed_rows = np.zeros(seeds.label_ids.max() + 1, dtype=int)
    seed_cols = np.zeros(seeds.label_ids.max() + 1, dtype=int)
    seed_heights = np.zeros(seeds.label_ids.max() + 1, dtype=float)
    seed_rows[seeds.label_ids] = seeds.rows
    seed_cols[seeds.label_ids] = seeds.cols
    seed_heights[seeds.label_ids] = seeds.heights
    region_sums = np.zeros_like(seed_heights)
    region_counts = np.zeros_like(seed_heights, dtype=np.int32)
    region_sums[seeds.label_ids] = seeds.heights
    region_counts[seeds.label_ids] = 1
    max_radius = 0.5 * config.max_crown_factor * seed_heights

    flat_order = np.argsort(chm.data.ravel())[::-1]
    rows, cols = np.unravel_index(flat_order, chm.data.shape)
    for row, col in zip(rows, cols, strict=False):
        if labels[row, col] > 0:
            continue
        height = float(chm.data[row, col])
        if height < config.threshold_tree or height < min_tree_height:
            break
        r0 = max(row - 1, 0)
        r1 = min(row + 2, labels.shape[0])
        c0 = max(col - 1, 0)
        c1 = min(col + 2, labels.shape[1])
        neighbors = np.unique(labels[r0:r1, c0:c1])
        neighbors = neighbors[neighbors > 0]
        if neighbors.size == 0:
            continue
        best_label = 0
        best_distance = np.inf
        for label_id in neighbors:
            if height < config.threshold_seed * seed_heights[label_id]:
                continue
            region_mean = region_sums[label_id] / max(region_counts[label_id], 1)
            if height < config.threshold_crown * region_mean:
                continue
            distance = np.hypot(
                (row - seed_rows[label_id]) * chm.resolution,
                (col - seed_cols[label_id]) * chm.resolution,
            )
            if distance > max_radius[label_id]:
                continue
            if distance < best_distance:
                best_distance = distance
                best_label = int(label_id)
        if best_label > 0:
            labels[row, col] = best_label
            region_sums[best_label] += height
            region_counts[best_label] += 1

    return SegmentationResult(name="dalponte", seeds=seeds, labels=labels)
