from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from .models import AlgorithmOutputs, OutputFormat, RasterGrid
from .utils import safe_stem

_INT_OUTPUT_COLUMNS = {"tree_id", "pt_count"}
_FLOAT_OUTPUT_COLUMNS = {
    "tree_h",
    "h_mean",
    "h_p95",
    "h_std",
    "base_h",
    "crown_dpth",
    "crown_area",
    "crown_peri",
    "eq_diam",
    "diam_max",
    "diam_min",
    "elong",
    "compact",
    "solidity",
    "relief",
    "seed_h",
    "seed_x",
    "seed_y",
    "wave_scale",
}


def _next_available_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for index in range(2, 1000):
        candidate = path.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate an output path for {path}")


def _remove_vector_dataset(path: Path) -> None:
    if path.suffix.lower() == ".shp":
        for candidate in path.parent.glob(f"{path.stem}.*"):
            try:
                candidate.unlink()
            except (FileNotFoundError, PermissionError):
                continue
        return
    candidates = [path]
    if path.suffix.lower() == ".gpkg":
        candidates.extend(
            [
                path.with_name(f"{path.name}-journal"),
                path.with_name(f"{path.name}-wal"),
                path.with_name(f"{path.name}-shm"),
            ]
        )
    for candidate in candidates:
        try:
            candidate.unlink()
        except (FileNotFoundError, PermissionError):
            continue


def _write_dataframe_once(
    dataframe: gpd.GeoDataFrame,
    path: Path,
    engine: str,
    layer: str | None = None,
    mode: str = "w",
) -> None:
    driver = "GPKG" if path.suffix.lower() == ".gpkg" else "ESRI Shapefile"
    kwargs = {"engine": engine, "driver": driver, "mode": mode}
    if layer is not None:
        kwargs["layer"] = layer
    dataframe.to_file(path, **kwargs)


def _write_dataframe(
    dataframe: gpd.GeoDataFrame,
    path: Path,
    layer: str | None = None,
    mode: str = "w",
) -> None:
    engines = ["pyogrio", "fiona"]
    errors: list[Exception] = []
    for engine in engines:
        try:
            if mode == "w":
                _remove_vector_dataset(path)
            _write_dataframe_once(dataframe, path, engine=engine, layer=layer, mode=mode)
            return
        except Exception as exc:
            errors.append(exc)
            if mode == "w":
                _remove_vector_dataset(path)
    raise RuntimeError(f"Failed to write {path.name} using supported vector engines: {errors[-1]}") from errors[-1]


def _write_geopackage_layers(
    trees_gdf: gpd.GeoDataFrame,
    crowns_gdf: gpd.GeoDataFrame | None,
    path: Path,
) -> None:
    engines = ["fiona", "pyogrio"]
    errors: list[Exception] = []
    for engine in engines:
        _remove_vector_dataset(path)
        try:
            _write_dataframe_once(trees_gdf, path, engine=engine, layer="trees", mode="w")
            if crowns_gdf is not None and not crowns_gdf.empty:
                _write_dataframe_once(crowns_gdf, path, engine=engine, layer="crowns", mode="a")
            return
        except Exception as exc:
            errors.append(exc)
            _remove_vector_dataset(path)
    raise RuntimeError(f"Failed to write {path.name} using supported vector engines: {errors[-1]}") from errors[-1]


def export_algorithm_outputs(
    source_path: Path,
    algorithm_name: str,
    output_dir: Path,
    output_format: OutputFormat,
    trees_gdf: gpd.GeoDataFrame,
    crowns_gdf: gpd.GeoDataFrame,
    ) -> AlgorithmOutputs:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(source_path)
    if output_format == "gpkg":
        gpkg_path = _next_available_path(output_dir / f"{stem}__{algorithm_name}.gpkg")
        _write_geopackage_layers(trees_gdf, crowns_gdf, gpkg_path)
        crowns_path: Path | None = None
        if not crowns_gdf.empty:
            crowns_path = gpkg_path
        return AlgorithmOutputs(
            name=algorithm_name,
            trees_path=gpkg_path,
            crowns_path=crowns_path,
            tree_count=int(len(trees_gdf)),
        )

    trees_path = _next_available_path(output_dir / f"{stem}__{algorithm_name}__trees.shp")
    _write_dataframe(trees_gdf, trees_path)
    crowns_path = None
    if not crowns_gdf.empty:
        crowns_path = _next_available_path(output_dir / f"{stem}__{algorithm_name}__crowns.shp")
        _write_dataframe(crowns_gdf, crowns_path)
    return AlgorithmOutputs(
        name=algorithm_name,
        trees_path=trees_path,
        crowns_path=crowns_path,
        tree_count=int(len(trees_gdf)),
    )


def _read_dataframe(path: Path, layer: str | None = None) -> gpd.GeoDataFrame:
    engines = ["pyogrio", "fiona"]
    errors: list[Exception] = []
    for engine in engines:
        try:
            kwargs = {"engine": engine}
            if layer is not None:
                kwargs["layer"] = layer
            return gpd.read_file(path, **kwargs)
        except Exception as exc:
            errors.append(exc)
    raise RuntimeError(f"Failed to read {path.name} using supported vector engines: {errors[-1]}") from errors[-1]


def _numeric_parse_mask(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(False, index=series.index, dtype=bool)
    text = series.astype("string")
    stripped = text.str.strip()
    return series.notna() & stripped.ne("")


def _coerce_float_column(series: pd.Series, column_name: str) -> pd.Series:
    parsed = pd.to_numeric(series, errors="coerce")
    invalid = _numeric_parse_mask(series) & parsed.isna()
    if invalid.any():
        bad_value = series[invalid].iloc[0]
        raise ValueError(
            f"Batch combination found a non-numeric value in expected float column "
            f"{column_name!r}: {bad_value!r}"
        )
    return parsed.astype("float64")


def _coerce_int_column(series: pd.Series, column_name: str) -> pd.Series:
    parsed = pd.to_numeric(series, errors="coerce")
    invalid = _numeric_parse_mask(series) & parsed.isna()
    if invalid.any():
        bad_value = series[invalid].iloc[0]
        raise ValueError(
            f"Batch combination found a non-numeric value in expected integer column "
            f"{column_name!r}: {bad_value!r}"
        )
    non_null = parsed.dropna()
    if not non_null.empty and not np.allclose(non_null % 1, 0.0):
        bad_value = non_null.iloc[int(np.flatnonzero(~np.isclose(non_null % 1, 0.0))[0])]
        raise ValueError(
            f"Batch combination found a non-integer value in expected integer column "
            f"{column_name!r}: {bad_value!r}"
        )
    if parsed.isna().any():
        return parsed.astype("float64")
    return parsed.astype("int64")


def _normalize_output_schema(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    local = frame.copy()
    for column_name in _FLOAT_OUTPUT_COLUMNS.intersection(local.columns):
        local[column_name] = _coerce_float_column(local[column_name], column_name)
    for column_name in _INT_OUTPUT_COLUMNS.intersection(local.columns):
        local[column_name] = _coerce_int_column(local[column_name], column_name)
    return local


def _combine_frames(frames: list[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    if not frames:
        raise ValueError("At least one GeoDataFrame is required for batch combination.")
    target_crs = next((frame.crs for frame in frames if frame.crs is not None), None)
    normalized: list[gpd.GeoDataFrame] = []
    for frame in frames:
        local = _normalize_output_schema(frame)
        if target_crs is not None and local.crs is not None and local.crs != target_crs:
            local = local.to_crs(target_crs)
        normalized.append(local)
    combined = pd.concat(normalized, ignore_index=True, sort=False)
    return gpd.GeoDataFrame(combined, geometry="geometry", crs=target_crs)


def _combined_output_paths(
    algorithm_name: str,
    output_dir: Path,
    output_format: OutputFormat,
) -> tuple[Path, Path | None]:
    if output_format == "gpkg":
        gpkg_path = output_dir / f"batch_combined__{algorithm_name}.gpkg"
        return gpkg_path, gpkg_path
    trees_path = output_dir / f"batch_combined__{algorithm_name}__trees.shp"
    crowns_path = output_dir / f"batch_combined__{algorithm_name}__crowns.shp"
    return trees_path, crowns_path


def combine_batch_algorithm_outputs(
    results: list[dict],
    output_dir: Path,
    output_format: OutputFormat,
) -> dict[str, dict[str, Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[str, list[gpd.GeoDataFrame]]] = {}
    for result in results:
        for output in result.get("outputs") or []:
            algorithm_name = output.get("name")
            trees_path = output.get("trees_path")
            if not algorithm_name or not trees_path:
                continue
            tree_source = Path(trees_path)
            if not tree_source.exists():
                continue
            layers = grouped.setdefault(algorithm_name, {"trees": [], "crowns": []})
            tree_layer = "trees" if tree_source.suffix.lower() == ".gpkg" else None
            layers["trees"].append(_read_dataframe(tree_source, layer=tree_layer))
            crowns_path = output.get("crowns_path")
            if crowns_path:
                crown_source = Path(crowns_path)
                if not crown_source.exists():
                    continue
                crown_layer = "crowns" if crown_source.suffix.lower() == ".gpkg" else None
                layers["crowns"].append(_read_dataframe(crown_source, layer=crown_layer))

    combined_outputs: dict[str, dict[str, Path]] = {}
    for algorithm_name, layers in grouped.items():
        if not layers["trees"]:
            continue
        trees_gdf = _combine_frames(layers["trees"])
        crowns_gdf = _combine_frames(layers["crowns"]) if layers["crowns"] else None
        trees_path, crowns_path = _combined_output_paths(algorithm_name, output_dir, output_format)
        if output_format == "gpkg":
            _write_geopackage_layers(trees_gdf, crowns_gdf, trees_path)
            combined_outputs[algorithm_name] = {"trees": trees_path}
            if crowns_gdf is not None and not crowns_gdf.empty:
                combined_outputs[algorithm_name]["crowns"] = trees_path
            continue
        _write_dataframe(trees_gdf, trees_path)
        combined_outputs[algorithm_name] = {"trees": trees_path}
        if crowns_gdf is not None:
            assert crowns_path is not None
            _write_dataframe(crowns_gdf, crowns_path)
            combined_outputs[algorithm_name]["crowns"] = crowns_path
    return combined_outputs


def _write_raster_geotiff(
    raster: RasterGrid,
    path: Path,
    crs: object | None,
) -> None:
    nodata = -9999.0
    data = raster.data.astype(np.float32, copy=False)
    if raster.mask is not None:
        data = np.where(raster.mask, data, nodata)
    flipped = np.flipud(data)
    transform = from_origin(raster.xmin, raster.ymax, raster.resolution, raster.resolution)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=flipped.shape[0],
        width=flipped.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress="deflate",
        predictor=3,
    ) as dataset:
        dataset.write(flipped, 1)


def export_preprocessing_rasters(
    source_path: Path,
    output_dir: Path,
    crs: object | None,
    dem: RasterGrid | None = None,
    dsm: RasterGrid | None = None,
    chm: RasterGrid | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(source_path)
    outputs: dict[str, Path] = {}
    for name, raster in (("dem", dem), ("dsm", dsm), ("chm", chm)):
        if raster is None:
            continue
        path = _next_available_path(output_dir / f"{stem}__{name}.tif")
        _write_raster_geotiff(raster, path, crs)
        outputs[name] = path
    return outputs
