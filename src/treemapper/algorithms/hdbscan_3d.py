from __future__ import annotations

import importlib

import numpy as np
from scipy.spatial import cKDTree

from ..models import HDBSCANConfig, SeedSet, SegmentationResult
from ..preprocessing import EXCLUDED_SURFACE_CLASSES, PreparedTile


def _empty_seeds() -> SeedSet:
    return SeedSet(
        label_ids=np.array([], dtype=int),
        rows=np.array([], dtype=int),
        cols=np.array([], dtype=int),
        xs=np.array([], dtype=float),
        ys=np.array([], dtype=float),
        heights=np.array([], dtype=float),
    )


def _get_hdbscan_class():
    try:
        from sklearn.cluster import HDBSCAN

        return HDBSCAN
    except Exception:
        pass
    try:
        module = importlib.import_module("hdbscan")
        return module.HDBSCAN
    except Exception as exc:
        raise ImportError(
            "HDBSCAN requires scikit-learn with sklearn.cluster.HDBSCAN or the standalone "
            "'hdbscan' package."
        ) from exc


def voxel_thin(
    x: np.ndarray,
    y: np.ndarray,
    z_norm: np.ndarray,
    res_xy: float,
    res_z: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xmin = float(x.min())
    ymax = float(y.max())
    zmin = float(z_norm.min())
    col_idx = ((x - xmin) / res_xy).astype(np.int32)
    row_idx = ((ymax - y) / res_xy).astype(np.int32)
    layer_idx = ((z_norm - zmin) / res_z).astype(np.int32)

    cols_v = int(col_idx.max()) + 1
    layers_v = int(layer_idx.max()) + 1
    flat = row_idx * (cols_v * layers_v) + col_idx * layers_v + layer_idx
    order = np.argsort(flat)
    sorted_flat = flat[order]
    sorted_z = z_norm[order]
    _, first = np.unique(sorted_flat, return_index=True)
    last = np.append(first[1:], len(sorted_flat))
    keep = np.array(
        [order[start + int(sorted_z[start:end].argmax())] for start, end in zip(first, last, strict=False)],
        dtype=np.int64,
    )
    return x[keep], y[keep], z_norm[keep], keep


def _cluster_tile(
    x_tile: np.ndarray,
    y_tile: np.ndarray,
    z_tile: np.ndarray,
    config: HDBSCANConfig,
    hdbscan_class,
) -> np.ndarray:
    if x_tile.size < config.min_cluster_size:
        return np.full(x_tile.size, -1, dtype=np.int32)
    xyz_scaled = np.column_stack([x_tile, y_tile, z_tile * config.z_scale])
    clusterer = hdbscan_class(
        min_cluster_size=int(config.min_cluster_size),
        min_samples=int(config.min_samples),
        cluster_selection_method="eom",
        copy=False,
    )
    labels = clusterer.fit_predict(xyz_scaled)
    return labels.astype(np.int32, copy=False)


def _query_nearest(tree: cKDTree, coords: np.ndarray) -> np.ndarray:
    try:
        _, nn_idx = tree.query(coords, k=1, workers=-1)
    except TypeError:
        _, nn_idx = tree.query(coords, k=1)
    return np.asarray(nn_idx, dtype=np.int64)


def _reassign_noise(
    raw_labels: np.ndarray,
    x_tile: np.ndarray,
    y_tile: np.ndarray,
    reach_distance: float,
) -> np.ndarray:
    cluster_ids = np.unique(raw_labels[raw_labels >= 0])
    if cluster_ids.size == 0:
        return raw_labels
    noise_mask = raw_labels == -1
    if not noise_mask.any():
        return raw_labels
    centroids = np.array(
        [[float(x_tile[raw_labels == cluster_id].mean()), float(y_tile[raw_labels == cluster_id].mean())] for cluster_id in cluster_ids]
    )
    centroid_tree = cKDTree(centroids)
    noise_xy = np.column_stack([x_tile[noise_mask], y_tile[noise_mask]])
    try:
        distances, nearest = centroid_tree.query(noise_xy, k=1, workers=-1)
    except TypeError:
        distances, nearest = centroid_tree.query(noise_xy, k=1)
    reassigned = raw_labels.copy()
    valid = distances <= max(float(reach_distance), 0.0)
    if np.any(valid):
        noise_indices = np.flatnonzero(noise_mask)
        reassigned[noise_indices[valid]] = cluster_ids[np.asarray(nearest[valid], dtype=np.int64)]
    return reassigned


def _renumber_labels(labels: np.ndarray) -> np.ndarray:
    unique = np.unique(labels)
    unique = unique[unique > 0]
    if unique.size == 0:
        return np.zeros_like(labels, dtype=np.int32)
    lookup = np.zeros(int(unique.max()) + 1, dtype=np.int32)
    lookup[unique] = np.arange(1, unique.size + 1, dtype=np.int32)
    return lookup[labels]


def _rasterize_point_labels(prepared: PreparedTile, point_labels: np.ndarray) -> np.ndarray:
    positive = point_labels > 0
    if not positive.any():
        return np.zeros_like(prepared.chm.data, dtype=np.int32)
    rows, cols = prepared.chm.indices_from_xy(prepared.tile.x[positive], prepared.tile.y[positive], clip=True)
    flat = rows * prepared.chm.data.shape[1] + cols
    heights = prepared.normalized_heights[positive]
    labels = point_labels[positive].astype(np.int32, copy=False)
    order = np.lexsort((heights, flat))
    sorted_flat = flat[order]
    sorted_labels = labels[order]
    _, first = np.unique(sorted_flat, return_index=True)
    last = np.append(first[1:], len(sorted_flat)) - 1
    raster = np.zeros(prepared.chm.data.size, dtype=np.int32)
    raster[sorted_flat[last]] = sorted_labels[last]
    return raster.reshape(prepared.chm.data.shape)


def _seeds_from_point_labels(prepared: PreparedTile, point_labels: np.ndarray) -> SeedSet:
    cluster_ids = np.unique(point_labels)
    cluster_ids = cluster_ids[cluster_ids > 0]
    if cluster_ids.size == 0:
        return _empty_seeds()
    rows: list[int] = []
    cols: list[int] = []
    xs: list[float] = []
    ys: list[float] = []
    heights: list[float] = []
    for cluster_id in cluster_ids.tolist():
        indices = np.flatnonzero(point_labels == cluster_id)
        apex_idx = int(indices[np.argmax(prepared.normalized_heights[indices])])
        apex_row, apex_col = prepared.chm.indices_from_xy(
            np.array([prepared.tile.x[apex_idx]]),
            np.array([prepared.tile.y[apex_idx]]),
            clip=True,
        )
        rows.append(int(apex_row[0]))
        cols.append(int(apex_col[0]))
        xs.append(float(prepared.tile.x[apex_idx]))
        ys.append(float(prepared.tile.y[apex_idx]))
        heights.append(float(prepared.normalized_heights[apex_idx]))
    return SeedSet(
        label_ids=cluster_ids.astype(int, copy=False),
        rows=np.asarray(rows, dtype=int),
        cols=np.asarray(cols, dtype=int),
        xs=np.asarray(xs, dtype=float),
        ys=np.asarray(ys, dtype=float),
        heights=np.asarray(heights, dtype=float),
    )


def run(prepared: PreparedTile, min_tree_height: float, config: HDBSCANConfig) -> SegmentationResult:
    if config.tile_size <= 0.0:
        raise ValueError("HDBSCAN tile size must be greater than zero.")
    if config.voxel_z <= 0.0:
        raise ValueError("HDBSCAN voxel Z size must be greater than zero.")
    if config.overlap < 0.0 or config.overlap >= config.tile_size:
        raise ValueError("HDBSCAN overlap must be non-negative and smaller than the tile size.")
    if config.min_cluster_size < 2:
        raise ValueError("HDBSCAN minimum cluster size must be at least 2.")
    if config.min_samples < 1:
        raise ValueError("HDBSCAN minimum samples must be at least 1.")

    if prepared.class_aware_mode:
        vegetation_mask = prepared.canopy_candidate_mask & (prepared.normalized_heights >= min_tree_height)
    else:
        vegetation_mask = prepared.normalized_heights >= min_tree_height
        if prepared.tile.classification is not None:
            excluded_classes = set(EXCLUDED_SURFACE_CLASSES) | {2}
            vegetation_mask &= ~np.isin(prepared.tile.classification, tuple(excluded_classes))
        point_rows, point_cols = prepared.chm.indices_from_xy(prepared.tile.x, prepared.tile.y, clip=True)
        vegetation_mask &= ~prepared.exclusion_mask[point_rows, point_cols]

    if not vegetation_mask.any():
        return SegmentationResult(
            name="hdbscan_3d",
            seeds=_empty_seeds(),
            labels=np.zeros_like(prepared.chm.data, dtype=np.int32),
            point_labels=np.zeros(prepared.tile.x.shape[0], dtype=np.int32),
        )

    veg_indices = np.flatnonzero(vegetation_mask)
    veg_x = prepared.tile.x[vegetation_mask]
    veg_y = prepared.tile.y[vegetation_mask]
    veg_h = prepared.normalized_heights[vegetation_mask]
    thin_x, thin_y, thin_h, _ = voxel_thin(
        veg_x,
        veg_y,
        veg_h,
        res_xy=prepared.chm.resolution,
        res_z=config.voxel_z,
    )

    if thin_x.size == 0:
        return SegmentationResult(
            name="hdbscan_3d",
            seeds=_empty_seeds(),
            labels=np.zeros_like(prepared.chm.data, dtype=np.int32),
            point_labels=np.zeros(prepared.tile.x.shape[0], dtype=np.int32),
        )

    hdbscan_class = _get_hdbscan_class()
    xmin, ymin, xmax, ymax = prepared.tile.bounds
    stride = config.tile_size - config.overlap
    half_overlap = 0.5 * config.overlap
    x_starts = np.arange(xmin, xmax, stride)
    y_starts = np.arange(ymin, ymax, stride)

    voxel_labels = np.zeros(thin_x.size, dtype=np.int32)
    next_cluster_id = 0

    for x_start in x_starts:
        x_end = x_start + config.tile_size
        for y_start in y_starts:
            y_end = y_start + config.tile_size
            in_tile = (thin_x >= x_start) & (thin_x < x_end) & (thin_y >= y_start) & (thin_y < y_end)
            if int(in_tile.sum()) < config.min_cluster_size:
                continue

            valid_x0 = x_start + half_overlap if x_start > xmin else x_start
            valid_x1 = x_end - half_overlap if x_end < xmax else x_end
            valid_y0 = y_start + half_overlap if y_start > ymin else y_start
            valid_y1 = y_end - half_overlap if y_end < ymax else y_end
            in_valid = (thin_x >= valid_x0) & (thin_x < valid_x1) & (thin_y >= valid_y0) & (thin_y < valid_y1)
            commit_mask = in_tile & in_valid
            if int(commit_mask.sum()) < config.min_cluster_size:
                continue

            tile_x = thin_x[in_tile]
            tile_y = thin_y[in_tile]
            tile_h = thin_h[in_tile]
            raw_labels = _cluster_tile(tile_x, tile_y, tile_h, config, hdbscan_class)
            raw_labels = _reassign_noise(raw_labels, tile_x, tile_y, config.reach_distance)

            tile_cluster_ids = np.unique(raw_labels[raw_labels >= 0])
            if tile_cluster_ids.size == 0:
                continue

            commit_local = commit_mask[in_tile]
            raw_commit = raw_labels[commit_local]
            positive_commit = raw_commit >= 0
            if not positive_commit.any():
                continue

            commit_indices = np.flatnonzero(commit_mask)
            commit_labels = np.zeros(raw_commit.shape[0], dtype=np.int32)
            remapped = next_cluster_id + np.searchsorted(tile_cluster_ids, raw_commit[positive_commit]) + 1
            commit_labels[positive_commit] = remapped.astype(np.int32, copy=False)
            voxel_labels[commit_indices] = commit_labels
            next_cluster_id += int(tile_cluster_ids.size)

    full_labels = np.zeros(prepared.tile.x.shape[0], dtype=np.int32)
    positive_voxels = voxel_labels > 0
    if positive_voxels.any():
        voxel_tree = cKDTree(np.column_stack([thin_x[positive_voxels], thin_y[positive_voxels]]))
        nearest = _query_nearest(voxel_tree, np.column_stack([veg_x, veg_y]))
        full_labels[veg_indices] = voxel_labels[positive_voxels][nearest]
    full_labels = _renumber_labels(full_labels.astype(np.int32, copy=False))
    seed_set = _seeds_from_point_labels(prepared, full_labels)
    raster_labels = _rasterize_point_labels(prepared, full_labels)

    return SegmentationResult(
        name="hdbscan_3d",
        seeds=seed_set,
        labels=raster_labels.astype(np.int32, copy=False),
        point_labels=full_labels,
        metadata={
            "veg_points": int(veg_indices.size),
            "thinned_points": int(thin_x.size),
            "raw_clusters": int(next_cluster_id),
        },
    )
