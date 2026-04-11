from __future__ import annotations

from math import sqrt

import numpy as np
from skimage.feature import blob_log

from ..models import RasterGrid, SeedSet, SegmentationResult, WaveletConfig
from .common import radial_crown_polygon
from .watershed import watershed_labels


def _scale_aware_suppression(
    rows: np.ndarray,
    cols: np.ndarray,
    scores: np.ndarray,
    diameters: np.ndarray,
    resolution: float,
    min_separation: float,
) -> np.ndarray:
    if rows.size == 0:
        return np.array([], dtype=int)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    for idx in order:
        if not keep:
            keep.append(int(idx))
            continue
        dr = (rows[keep] - rows[idx]) * resolution
        dc = (cols[keep] - cols[idx]) * resolution
        distance = np.hypot(dr, dc)
        # Wavelet blobs also estimate crown diameter; use that to collapse multiple
        # detections arising from the same broad crown while preserving nearby small trees.
        exclusion_radius = np.maximum(min_separation, 0.75 * np.maximum(diameters[keep], diameters[idx]))
        if np.all(distance >= exclusion_radius):
            keep.append(int(idx))
    return np.array(keep, dtype=int)


def _wavelet_seeds(chm: RasterGrid, min_tree_height: float, config: WaveletConfig) -> SeedSet:
    canopy = chm.data
    canopy_mask = canopy >= min_tree_height
    if not canopy_mask.any():
        return SeedSet(
            label_ids=np.array([], dtype=int),
            rows=np.array([], dtype=int),
            cols=np.array([], dtype=int),
            xs=np.array([], dtype=float),
            ys=np.array([], dtype=float),
            heights=np.array([], dtype=float),
            scales=np.array([], dtype=float),
        )

    if config.min_scale <= 0.0 or config.max_scale < config.min_scale or config.scale_step <= 0.0:
        raise ValueError("Wavelet scale settings must define a positive increasing diameter range.")

    # Falkowski et al. parameterize the Mexican-hat dilation by crown diameter.
    # For LoG/blob detection, the 2D blob radius is approximately sqrt(2) * sigma,
    # so sigma is derived from diameter / (2 * sqrt(2)).
    min_sigma = max(config.min_scale / (2.0 * sqrt(2.0) * chm.resolution), 0.5)
    max_sigma = max(config.max_scale / (2.0 * sqrt(2.0) * chm.resolution), min_sigma)
    num_sigma = max(2, int(round((config.max_scale - config.min_scale) / config.scale_step)) + 1)

    working = np.where(canopy_mask, canopy, 0.0).astype(np.float32, copy=False)
    height_scale = max(float(np.percentile(working[canopy_mask], 99)), min_tree_height, 1e-6)
    normalized = working / height_scale

    blobs = blob_log(
        normalized,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold=0.0,
        threshold_rel=config.response_threshold,
        overlap=0.5,
        log_scale=False,
        exclude_border=False,
    )
    if blobs.size == 0:
        return SeedSet(
            label_ids=np.array([], dtype=int),
            rows=np.array([], dtype=int),
            cols=np.array([], dtype=int),
            xs=np.array([], dtype=float),
            ys=np.array([], dtype=float),
            heights=np.array([], dtype=float),
            scales=np.array([], dtype=float),
        )

    rows = np.clip(np.rint(blobs[:, 0]).astype(int), 0, canopy.shape[0] - 1)
    cols = np.clip(np.rint(blobs[:, 1]).astype(int), 0, canopy.shape[1] - 1)
    keep_canopy = canopy_mask[rows, cols]
    rows = rows[keep_canopy]
    cols = cols[keep_canopy]
    sigmas = blobs[keep_canopy, 2]
    if rows.size == 0:
        return SeedSet(
            label_ids=np.array([], dtype=int),
            rows=np.array([], dtype=int),
            cols=np.array([], dtype=int),
            xs=np.array([], dtype=float),
            ys=np.array([], dtype=float),
            heights=np.array([], dtype=float),
            scales=np.array([], dtype=float),
        )

    diameters = 2.0 * sqrt(2.0) * sigmas * chm.resolution
    scores = canopy[rows, cols]
    keep = _scale_aware_suppression(
        rows=rows,
        cols=cols,
        scores=scores,
        diameters=diameters,
        resolution=chm.resolution,
        min_separation=config.min_separation,
    )
    rows = rows[keep]
    cols = cols[keep]
    diameters = diameters[keep]
    xs, ys = chm.centers_from_indices(rows, cols)
    heights = canopy[rows, cols]
    label_ids = np.arange(1, rows.size + 1, dtype=int)
    return SeedSet(
        label_ids=label_ids,
        rows=rows,
        cols=cols,
        xs=xs,
        ys=ys,
        heights=heights,
        scales=diameters.astype(float, copy=False),
    )


def run(
    chm: RasterGrid,
    min_tree_height: float,
    config: WaveletConfig,
    build_crowns: bool = True,
) -> SegmentationResult:
    seeds = _wavelet_seeds(chm, min_tree_height, config)
    if not build_crowns:
        return SegmentationResult(
            name="wavelet",
            seeds=seeds,
            metadata={
                "scales": seeds.scales,
                "crown_segmentation_built": False,
            },
        )
    if config.crown_method == "watershed":
        labels = watershed_labels(
            chm=chm,
            seeds=seeds,
            min_tree_height=min_tree_height,
            compactness=0.001,
            max_crown_factor=config.max_crown_factor,
        )
        return SegmentationResult(
            name="wavelet",
            seeds=seeds,
            labels=labels,
            metadata={"scales": seeds.scales},
        )
    polygons = {}
    for label_id, row, col, height in zip(
        seeds.label_ids,
        seeds.rows,
        seeds.cols,
        seeds.heights,
        strict=False,
    ):
        polygons[int(label_id)] = radial_crown_polygon(
            chm=chm,
            seed_row=int(row),
            seed_col=int(col),
            seed_height=float(height),
            radial_step=max(chm.resolution, config.scale_step),
            radial_drop_fraction=0.45,
            max_crown_factor=config.max_crown_factor,
        )
    return SegmentationResult(
        name="wavelet",
        seeds=seeds,
        polygons=polygons,
        metadata={"scales": seeds.scales},
    )
