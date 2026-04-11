from __future__ import annotations

import numpy as np
from skimage.segmentation import watershed

from ..models import RasterGrid, SeedSet, SegmentationResult, WatershedConfig
from .common import build_markers, detect_variable_window_seeds


def watershed_labels(
    chm: RasterGrid,
    seeds: SeedSet,
    min_tree_height: float,
    compactness: float,
    max_crown_factor: float,
) -> np.ndarray:
    mask = chm.data >= min_tree_height
    markers = build_markers(chm, seeds)
    labels = watershed(-chm.data, markers=markers, mask=mask, compactness=compactness)
    if seeds.label_ids.size == 0:
        return labels.astype(np.int32)
    label_to_row = np.zeros(seeds.label_ids.max() + 1, dtype=int)
    label_to_col = np.zeros(seeds.label_ids.max() + 1, dtype=int)
    label_to_radius = np.zeros(seeds.label_ids.max() + 1, dtype=float)
    label_to_row[seeds.label_ids] = seeds.rows
    label_to_col[seeds.label_ids] = seeds.cols
    label_to_radius[seeds.label_ids] = 0.5 * max_crown_factor * seeds.heights
    rows, cols = np.where(labels > 0)
    if rows.size == 0:
        return labels.astype(np.int32)
    assigned = labels[rows, cols]
    distances = np.hypot(
        (rows - label_to_row[assigned]) * chm.resolution,
        (cols - label_to_col[assigned]) * chm.resolution,
    )
    keep = distances <= label_to_radius[assigned]
    labels[rows[~keep], cols[~keep]] = 0
    return labels.astype(np.int32)


def run(
    chm: RasterGrid,
    min_tree_height: float,
    config: WatershedConfig,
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
            name="watershed",
            seeds=seeds,
            metadata={"crown_segmentation_built": False},
        )
    labels = watershed_labels(
        chm=chm,
        seeds=seeds,
        min_tree_height=min_tree_height,
        compactness=config.compactness,
        max_crown_factor=config.max_crown_factor,
    )
    return SegmentationResult(name="watershed", seeds=seeds, labels=labels)
