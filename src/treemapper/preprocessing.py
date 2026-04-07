from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from .models import PointCloudTile, ProcessingSettings, RasterGrid


GROUND_CLASSES = {2, 8}
EXCLUDED_SURFACE_CLASSES = {6, 7, 9, 10, 11, 12, 17, 18}


@dataclass(slots=True)
class PreparedTile:
    tile: PointCloudTile
    normalized_heights: np.ndarray
    ground: RasterGrid
    dem: RasterGrid
    dsm: RasterGrid
    chm: RasterGrid
    exclusion_mask: np.ndarray
    point_rows: np.ndarray
    point_cols: np.ndarray
    point_cell_heights: np.ndarray


def read_lidar_file(path: Path) -> PointCloudTile:
    las = laspy.read(path)
    classification = None
    if hasattr(las, "classification"):
        classification = np.asarray(las.classification)
    return_number = None
    if hasattr(las, "return_number"):
        return_number = np.asarray(las.return_number)
    number_of_returns = None
    if hasattr(las, "number_of_returns"):
        number_of_returns = np.asarray(las.number_of_returns)
    crs = None
    try:
        crs = las.header.parse_crs()
    except Exception:
        crs = None
    x = np.asarray(las.x, dtype=float)
    y = np.asarray(las.y, dtype=float)
    z = np.asarray(las.z, dtype=float)
    bounds = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    return PointCloudTile(
        path=path,
        x=x,
        y=y,
        z=z,
        classification=classification,
        return_number=return_number,
        number_of_returns=number_of_returns,
        crs=crs,
        bounds=bounds,
    )


def fill_nan_nearest(data: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    if not np.isnan(data).any():
        return data
    valid = ~np.isnan(data)
    if not valid.any():
        return np.full_like(data, fallback, dtype=float)
    indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = data[tuple(indices)]
    return filled


def fill_nan_linear_then_nearest(data: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    if not np.isnan(data).any():
        return data
    valid = ~np.isnan(data)
    if not valid.any():
        return np.full_like(data, fallback, dtype=float)
    rows, cols = data.shape
    row_grid, col_grid = np.mgrid[0:rows, 0:cols]
    filled = data.copy()
    if int(valid.sum()) >= 3:
        try:
            linear = griddata(
                np.column_stack((row_grid[valid], col_grid[valid])),
                data[valid],
                np.column_stack((row_grid[~valid], col_grid[~valid])),
                method="linear",
            )
            if linear is not None:
                filled[~valid] = linear
        except Exception:
            pass
    return fill_nan_nearest(filled, fallback=fallback)


def _grid_shape(bounds: tuple[float, float, float, float], resolution: float) -> tuple[int, int]:
    xmin, ymin, xmax, ymax = bounds
    cols = int(np.ceil((xmax - xmin) / resolution)) + 1
    rows = int(np.ceil((ymax - ymin) / resolution)) + 1
    return rows, cols


def _grid_minimum(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bounds: tuple[float, float, float, float],
    resolution: float,
) -> RasterGrid:
    xmin, ymin, _, _ = bounds
    rows, cols = _grid_shape(bounds, resolution)
    row_idx = np.floor((y - ymin) / resolution).astype(int)
    col_idx = np.floor((x - xmin) / resolution).astype(int)
    row_idx = np.clip(row_idx, 0, rows - 1)
    col_idx = np.clip(col_idx, 0, cols - 1)
    grid = np.full((rows, cols), np.inf, dtype=float)
    np.minimum.at(grid, (row_idx, col_idx), z)
    grid[~np.isfinite(grid)] = np.nan
    fallback = float(np.nanmin(grid)) if np.isfinite(grid).any() else 0.0
    filled = fill_nan_linear_then_nearest(grid, fallback=fallback)
    return RasterGrid(
        data=filled.astype(np.float32, copy=False),
        xmin=xmin,
        ymin=ymin,
        resolution=resolution,
        mask=np.ones((rows, cols), dtype=bool),
    )


def _grid_maximum(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bounds: tuple[float, float, float, float],
    resolution: float,
    smooth_sigma: float,
) -> tuple[RasterGrid, np.ndarray, np.ndarray]:
    xmin, ymin, _, _ = bounds
    rows, cols = _grid_shape(bounds, resolution)
    row_idx = np.floor((y - ymin) / resolution).astype(int)
    col_idx = np.floor((x - xmin) / resolution).astype(int)
    row_idx = np.clip(row_idx, 0, rows - 1)
    col_idx = np.clip(col_idx, 0, cols - 1)
    grid = np.full((rows, cols), -np.inf, dtype=float)
    np.maximum.at(grid, (row_idx, col_idx), z)
    valid_mask = np.isfinite(grid)
    grid[~valid_mask] = np.nan
    fallback = float(np.nanmax(grid)) if np.isfinite(grid).any() else 0.0
    filled = fill_nan_nearest(grid, fallback=fallback)
    if smooth_sigma > 0.0:
        output = gaussian_filter(filled, sigma=smooth_sigma, mode="nearest")
    else:
        output = filled
    return (
        RasterGrid(
            data=output.astype(np.float32, copy=False),
            xmin=xmin,
            ymin=ymin,
            resolution=resolution,
            mask=np.ones((rows, cols), dtype=bool),
        ),
        row_idx,
        col_idx,
    )


def _sample_raster(raster: RasterGrid, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    rows = (y - raster.ymin) / raster.resolution
    cols = (x - raster.xmin) / raster.resolution
    coords = np.vstack([rows, cols])
    return map_coordinates(raster.data, coords, order=1, mode="nearest")


def _resample_raster_to_grid(
    raster: RasterGrid,
    bounds: tuple[float, float, float, float],
    resolution: float,
    mask: np.ndarray | None = None,
) -> RasterGrid:
    xmin, ymin, _, _ = bounds
    rows, cols = _grid_shape(bounds, resolution)
    row_idx, col_idx = np.indices((rows, cols))
    xs = xmin + (col_idx + 0.5) * resolution
    ys = ymin + (row_idx + 0.5) * resolution
    data = _sample_raster(raster, xs.ravel(), ys.ravel()).reshape(rows, cols)
    output_mask = mask if mask is not None else np.ones((rows, cols), dtype=bool)
    return RasterGrid(data=data, xmin=xmin, ymin=ymin, resolution=resolution, mask=output_mask)


def estimate_ground_surface(tile: PointCloudTile, settings: ProcessingSettings) -> RasterGrid:
    x = tile.x
    y = tile.y
    z = tile.z
    if settings.use_ground_classification and tile.classification is not None:
        ground_mask = np.isin(tile.classification, tuple(GROUND_CLASSES))
    else:
        ground_mask = np.zeros_like(z, dtype=bool)
    if ground_mask.sum() < max(200, int(0.01 * z.size)):
        z_threshold = float(np.percentile(z, 5))
        ground_mask = z <= z_threshold
    return _grid_minimum(
        x=x[ground_mask],
        y=y[ground_mask],
        z=z[ground_mask],
        bounds=tile.bounds,
        resolution=settings.ground_resolution,
    )


def normalize_heights(tile: PointCloudTile, ground: RasterGrid) -> np.ndarray:
    sampled_ground = _sample_raster(ground, tile.x, tile.y)
    normalized = tile.z - sampled_ground
    return np.clip(normalized, 0.0, None)


def build_dsm(tile: PointCloudTile, settings: ProcessingSettings) -> RasterGrid:
    dsm, _, _ = _grid_maximum(
        x=tile.x,
        y=tile.y,
        z=tile.z,
        bounds=tile.bounds,
        resolution=settings.chm_resolution,
        smooth_sigma=0.0,
    )
    return dsm


def build_chm(tile: PointCloudTile, normalized_heights: np.ndarray, settings: ProcessingSettings) -> RasterGrid:
    include_mask = np.ones_like(normalized_heights, dtype=bool)
    if tile.classification is not None:
        include_mask &= ~np.isin(tile.classification, tuple(EXCLUDED_SURFACE_CLASSES))
    include_mask &= normalized_heights >= 0.0
    if not include_mask.any():
        include_mask = normalized_heights >= 0.0
    chm, _, _ = _grid_maximum(
        x=tile.x[include_mask],
        y=tile.y[include_mask],
        z=normalized_heights[include_mask],
        bounds=tile.bounds,
        resolution=settings.chm_resolution,
        smooth_sigma=settings.gaussian_sigma,
    )
    return chm


def build_exclusion_mask(tile: PointCloudTile, grid: RasterGrid) -> np.ndarray:
    if tile.classification is None:
        return np.zeros_like(grid.data, dtype=bool)
    excluded = np.isin(tile.classification, tuple(EXCLUDED_SURFACE_CLASSES))
    if not excluded.any():
        return np.zeros_like(grid.data, dtype=bool)
    rows, cols = grid.indices_from_xy(tile.x, tile.y, clip=True)
    flat = rows * grid.data.shape[1] + cols
    excluded_count = np.zeros(grid.data.size, dtype=np.int32)
    total_count = np.zeros(grid.data.size, dtype=np.int32)
    np.add.at(excluded_count, flat, excluded.astype(np.int32))
    np.add.at(total_count, flat, 1)
    return ((excluded_count / np.maximum(total_count, 1)) > 0.5).reshape(grid.data.shape)


def prepare_tile(path: Path, settings: ProcessingSettings) -> PreparedTile:
    tile = read_lidar_file(path)
    ground = estimate_ground_surface(tile, settings)
    normalized = normalize_heights(tile, ground)
    dsm = build_dsm(tile, settings)
    dem = _resample_raster_to_grid(ground, tile.bounds, settings.chm_resolution)
    chm = build_chm(tile, normalized, settings)
    exclusion_mask = build_exclusion_mask(tile, chm)
    chm.data = np.where(exclusion_mask, 0.0, chm.data)
    canopy_mask = normalized > 0.0
    canopy_rows, canopy_cols = chm.indices_from_xy(tile.x[canopy_mask], tile.y[canopy_mask], clip=True)
    canopy_cell_heights = chm.data[canopy_rows, canopy_cols]
    return PreparedTile(
        tile=tile,
        normalized_heights=normalized,
        ground=ground,
        dem=dem,
        dsm=dsm,
        chm=chm,
        exclusion_mask=exclusion_mask,
        point_rows=canopy_rows,
        point_cols=canopy_cols,
        point_cell_heights=canopy_cell_heights,
    )
