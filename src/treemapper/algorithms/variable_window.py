from __future__ import annotations

from shapely.geometry import Polygon

from ..models import RasterGrid, SegmentationResult, VariableWindowConfig
from .common import detect_variable_window_seeds, radial_crown_polygon


def run(
    chm: RasterGrid,
    min_tree_height: float,
    config: VariableWindowConfig,
    build_polygons: bool = True,
) -> SegmentationResult:
    seeds = detect_variable_window_seeds(
        chm=chm,
        min_tree_height=min_tree_height,
        slope=config.window_slope,
        intercept=config.window_intercept,
        max_window_size=config.max_window_size,
        min_separation=config.min_separation,
    )
    if not build_polygons:
        return SegmentationResult(
            name="variable_window",
            seeds=seeds,
            metadata={"crown_segmentation_built": False},
        )
    polygons: dict[int, Polygon] = {}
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
            radial_step=config.radial_step,
            radial_drop_fraction=config.radial_drop_fraction,
            max_crown_factor=config.max_crown_factor,
        )
    return SegmentationResult(name="variable_window", seeds=seeds, polygons=polygons)
