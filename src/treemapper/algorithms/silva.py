from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..models import RasterGrid, SegmentationResult, SilvaConfig
from .common import detect_variable_window_seeds


def run(
    chm: RasterGrid,
    min_tree_height: float,
    config: SilvaConfig,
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
            name="silva",
            seeds=seeds,
            metadata={"crown_segmentation_built": False},
        )
    labels = np.zeros_like(chm.data, dtype=np.int32)
    if seeds.label_ids.size == 0:
        return SegmentationResult(name="silva", seeds=seeds, labels=labels)

    mask = chm.data >= min_tree_height
    rows, cols = np.where(mask)
    xs, ys = chm.centers_from_indices(rows, cols)
    tree = cKDTree(np.column_stack([seeds.xs, seeds.ys]))
    distances, seed_index = tree.query(np.column_stack([xs, ys]), k=1)
    closest_ids = seeds.label_ids[seed_index]
    closest_heights = seeds.heights[seed_index]
    max_radius = 0.5 * config.max_crown_factor * closest_heights
    keep = (distances <= max_radius) & (chm.data[rows, cols] >= config.exclusion_ratio * closest_heights)
    labels[rows[keep], cols[keep]] = closest_ids[keep]
    return SegmentationResult(name="silva", seeds=seeds, labels=labels)
