from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np


OutputFormat = Literal["shapefile", "gpkg"]
ClassificationFilterMode = Literal["legacy", "vegetation_priority", "vegetation_only"]


@dataclass(slots=True)
class VariableWindowConfig:
    enabled: bool = True
    window_slope: float = 0.07
    window_intercept: float = 3.0
    max_window_size: float = 11.0
    min_separation: float = 2.0
    radial_step: float = 0.75
    radial_drop_fraction: float = 0.45
    max_crown_factor: float = 0.7


@dataclass(slots=True)
class WatershedConfig:
    enabled: bool = True
    window_slope: float = 0.07
    window_intercept: float = 3.0
    max_window_size: float = 11.0
    min_separation: float = 2.0
    compactness: float = 0.001
    max_crown_factor: float = 0.8


@dataclass(slots=True)
class DalponteConfig:
    enabled: bool = True
    window_slope: float = 0.07
    window_intercept: float = 3.0
    max_window_size: float = 11.0
    min_separation: float = 2.0
    threshold_seed: float = 0.45
    threshold_crown: float = 0.55
    threshold_tree: float = 2.0
    max_crown_factor: float = 0.6


@dataclass(slots=True)
class SilvaConfig:
    enabled: bool = True
    window_slope: float = 0.07
    window_intercept: float = 3.0
    max_window_size: float = 11.0
    min_separation: float = 2.0
    max_crown_factor: float = 0.6
    exclusion_ratio: float = 0.3


@dataclass(slots=True)
class WaveletConfig:
    enabled: bool = True
    min_scale: float = 2.0
    max_scale: float = 12.0
    scale_step: float = 0.5
    response_threshold: float = 0.10
    min_separation: float = 2.0
    crown_method: Literal["watershed", "radial"] = "watershed"
    max_crown_factor: float = 0.8


@dataclass(slots=True)
class HDBSCANConfig:
    enabled: bool = False
    min_cluster_size: int = 20
    min_samples: int = 3
    z_scale: float = 0.3
    voxel_z: float = 0.5
    tile_size: float = 200.0
    overlap: float = 20.0
    reach_distance: float = 5.0


@dataclass(slots=True)
class EnhancedWatershedConfig:
    enabled: bool = False
    sigma: float = 1.0
    compactness: float = 0.001
    window_slope: float = 0.08
    window_intercept: float = 1.5
    th_circ: float = 0.20
    th_solid: float = 0.35
    th_ecc: float = 0.97
    th_allom_lo: float = 0.05
    th_allom_hi: float = 3.0
    th_rough: float = 0.03
    th_apex_mean: float = 1.05
    th_vspread: float = 0.05
    th_single_ret: float = 0.90
    max_tree_height: float = 100.0
    max_crown_radius: float = 15.0


@dataclass(slots=True)
class ProcessingSettings:
    chm_resolution: float = 0.5
    ground_resolution: float = 2.0
    gaussian_sigma: float = 0.85
    min_tree_height: float = 3.0
    canopy_percentile_min: float = 0.65
    use_ground_classification: bool = True
    classification_filter_mode: ClassificationFilterMode = "legacy"
    use_pdal_refinement: bool = False
    pdal_executable_path: str = ""
    output_format: OutputFormat = "gpkg"
    export_tree_points_only: bool = False
    fast_point_only_attributes: bool = False
    fast_point_only_height_stats: bool = False
    save_dem: bool = False
    save_dsm: bool = False
    save_chm: bool = False
    parallelize_single_file_algorithms: bool = False
    combine_batch_outputs: bool = False
    continue_folder_on_error: bool = False
    skip_completed_outputs: bool = False
    verbose_processing_log: bool = True
    use_parallel: bool = True
    parallel_workers: int = 4
    recursive_search: bool = False
    variable_window: VariableWindowConfig = field(default_factory=VariableWindowConfig)
    watershed: WatershedConfig = field(default_factory=WatershedConfig)
    dalponte: DalponteConfig = field(default_factory=DalponteConfig)
    silva: SilvaConfig = field(default_factory=SilvaConfig)
    wavelet: WaveletConfig = field(default_factory=WaveletConfig)
    hdbscan_3d: HDBSCANConfig = field(default_factory=HDBSCANConfig)
    enhanced_watershed: EnhancedWatershedConfig = field(default_factory=EnhancedWatershedConfig)

    def enabled_algorithms(self) -> list[str]:
        enabled: list[str] = []
        for name in (
            "variable_window",
            "watershed",
            "enhanced_watershed",
            "dalponte",
            "silva",
            "wavelet",
            "hdbscan_3d",
        ):
            if getattr(self, name).enabled:
                enabled.append(name)
        return enabled

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProcessingSettings":
        nested = dict(data)
        if not bool(nested.get("export_tree_points_only", False)):
            nested["fast_point_only_attributes"] = False
            nested["fast_point_only_height_stats"] = False
        elif bool(nested.get("fast_point_only_attributes", False)):
            nested["fast_point_only_height_stats"] = False
        nested["variable_window"] = VariableWindowConfig(**nested.get("variable_window", {}))
        nested["watershed"] = WatershedConfig(**nested.get("watershed", {}))
        nested["dalponte"] = DalponteConfig(**nested.get("dalponte", {}))
        nested["silva"] = SilvaConfig(**nested.get("silva", {}))
        nested["wavelet"] = WaveletConfig(**nested.get("wavelet", {}))
        nested["hdbscan_3d"] = HDBSCANConfig(**nested.get("hdbscan_3d", {}))
        nested["enhanced_watershed"] = EnhancedWatershedConfig(**nested.get("enhanced_watershed", {}))
        return cls(**nested)


@dataclass(slots=True)
class RasterGrid:
    data: np.ndarray
    xmin: float
    ymin: float
    resolution: float
    mask: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape

    @property
    def ymax(self) -> float:
        return self.ymin + self.data.shape[0] * self.resolution

    @property
    def xmax(self) -> float:
        return self.xmin + self.data.shape[1] * self.resolution

    def centers_from_indices(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs = self.xmin + (cols + 0.5) * self.resolution
        ys = self.ymin + (rows + 0.5) * self.resolution
        return xs, ys

    def indices_from_xy(
        self,
        x: np.ndarray,
        y: np.ndarray,
        clip: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        cols = np.floor((x - self.xmin) / self.resolution).astype(int)
        rows = np.floor((y - self.ymin) / self.resolution).astype(int)
        if clip:
            rows = np.clip(rows, 0, self.data.shape[0] - 1)
            cols = np.clip(cols, 0, self.data.shape[1] - 1)
        return rows, cols


@dataclass(slots=True)
class PointCloudTile:
    path: Path
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    classification: np.ndarray | None
    return_number: np.ndarray | None
    number_of_returns: np.ndarray | None
    height_above_ground: np.ndarray | None
    crs: Any | None
    bounds: tuple[float, float, float, float]


@dataclass(slots=True)
class SeedSet:
    label_ids: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    heights: np.ndarray
    scales: np.ndarray | None = None

    def as_records(self) -> list[dict[str, float]]:
        records: list[dict[str, float]] = []
        for idx, row, col, x, y, height in zip(
            self.label_ids,
            self.rows,
            self.cols,
            self.xs,
            self.ys,
            self.heights,
            strict=False,
        ):
            records.append(
                {
                    "tree_id": int(idx),
                    "row": int(row),
                    "col": int(col),
                    "x": float(x),
                    "y": float(y),
                    "height": float(height),
                }
            )
        return records


@dataclass(slots=True)
class SegmentationResult:
    name: str
    seeds: SeedSet
    labels: np.ndarray | None = None
    polygons: dict[int, Any] | None = None
    point_labels: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StageEvent:
    time_offset_s: float
    file_name: str
    stage: str
    message: str
    algorithm_name: str | None = None


@dataclass(slots=True)
class AlgorithmOutputs:
    name: str
    trees_path: Path
    crowns_path: Path | None
    tree_count: int
    execution_seconds: float | None = None
    skipped: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class JobSummary:
    input_path: Path
    outputs: list[AlgorithmOutputs]
    raster_outputs: dict[str, Path] = field(default_factory=dict)
    skipped_rasters: dict[str, Path] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False
    classification_audit: dict[str, Any] = field(default_factory=dict)
    stage_events: list[StageEvent] = field(default_factory=list)
