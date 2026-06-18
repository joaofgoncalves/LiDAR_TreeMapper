# LiDAR Tree Mapper

LiDAR Tree Mapper is a desktop application for detecting individual trees from airborne LAS/LAZ point clouds and exporting tree-center points, optional crown-derived attributes, and optional crown polygons to Shapefile or GeoPackage.

## First-Time Setup

The steps below create a `.venv` that is suitable to run the GUI and, if desired, the test suite.

### Prerequisites

- A supported CPython installation: `Python 3.11` or newer
- PowerShell
- Internet access for `pip` to download the dependency wheels

### Recommended Windows PowerShell Setup

1. Open PowerShell in the project root:

   ```powershell
   cd D:\MyFiles\Projects\LiDAR_TreeMapper
   ```

2. Create the virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   ```

   If `py` is not available, use:

   ```powershell
   python -m venv .venv
   ```

3. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation in the current shell, run:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\.venv\Scripts\Activate.ps1
   ```

4. Upgrade the packaging tools inside the virtual environment:

   ```powershell
   python -m pip install --upgrade pip setuptools wheel
   ```

5. Install the application and the development/test extras:

   ```powershell
   python -m pip install -e ".[dev]"
   ```

   Notes:

   - `-e` installs the project in editable mode.
   - The `"[dev]"` extra adds `pytest`.
   - LAZ support is installed through `laspy[lazrs]`, so no separate LASzip setup is expected on a normal wheel-based installation.

6. Launch the application:

   ```powershell
   python -m treemapper.app
   ```

   or:

   ```powershell
   treemapper
   ```

### Installation from conda 

```powershell
conda create -n treemapper python=3.11 -c conda-forge -y
conda activate treemapper

cd C:\Users\JG\desktop\lidar_treemapper

conda install gdal fiona geopandas rasterio pyproj shapely -c conda-forge -y

python -m pip install -U pip
python -m pip install -e ".[dev]"

python -m treemapper.app
```


### Main Runtime Components Installed Into the `.venv`

The environment created above installs the packages the app actually uses:

- `PySide6` for the desktop GUI
- `laspy[lazrs]` for LAS/LAZ reading
- `numpy`, `scipy`, `scikit-image`, and `scikit-learn` for raster and clustering operations
- `geopandas`, `shapely`, `pyproj`, `fiona`, `pyogrio`, and `rasterio` for vector and raster export

### Optional PDAL Setup

PDAL is optional. The base installation command:

```powershell
python -m pip install -e ".[dev]"
```

does **not** install PDAL. That is intentional. The app remains fully functional without PDAL and falls back to the built-in pure-Python preprocessing path whenever no valid PDAL backend is available.

When `Use PDAL refinement when available` is enabled, the app looks for PDAL in this order:

1. the explicit `PDAL executable` path set in the GUI
2. the optional Python `pdal` module importable from the active `.venv`
3. a `pdal.exe` found on the current system `PATH`

#### Recommended Windows Workflow

For most Windows users, the most reliable setup is an external `pdal.exe` selected explicitly in the GUI.

Recommended steps:

1. Install PDAL separately or locate an existing working `pdal.exe`.
2. Confirm it runs in PowerShell:

   ```powershell
   "C:\path\to\pdal.exe" --version
   ```

3. Confirm it exposes the stages the app needs:

   ```powershell
   "C:\path\to\pdal.exe" --drivers
   ```

4. Verify that the output includes these required components:
   - `filters.outlier`
   - `filters.smrf`
   - `filters.hag_nn`
   - `readers.las`
   - `writers.las`
5. Open the app, set the `PDAL executable` field to the full `pdal.exe` path, and click `Test PDAL`.
6. Enable `Use PDAL refinement when available` only after the test succeeds.

This explicit-path workflow is recommended when:

- the machine has multiple PDAL installations
- PDAL comes from another GIS product or bundle
- you want predictable backend selection instead of relying on `PATH`

#### Optional Python PDAL Module

The Python `pdal` binding is supported only as an optional advanced route. It is **not** the recommended default on Windows.

If your environment already supports it, you can try:

```powershell
python -m pip install pdal
```

Important note:

- this can fail on some machines because the Python package may require a compatible PDAL C++ SDK and build environment
- a successful base app install does **not** imply that `python -m pip install pdal` will also succeed
- if both an explicit GUI path and the Python module are available, the explicit GUI path wins

In practice, an explicitly configured external `pdal.exe` is usually the safest option for general users on Windows.

If `pip` tries to compile geospatial dependencies from source, the safest fix is usually to use an up-to-date `pip` inside a supported CPython `3.11+` environment and reinstall.

## Features

- Single-file and folder batch processing modes
- Seven implemented workflows:
  - Variable Window
  - Watershed
  - Enhanced Watershed
  - Dalponte
  - Silva
  - Wavelet
  - 3D HDBSCAN
- PySide6 desktop GUI with collapsible per-algorithm parameter panels
- Optional DEM, DSM, and CHM GeoTIFF export from shared preprocessing
- Optional PDAL-assisted preprocessing with explicit `pdal.exe` selection and validation
- Parallel execution across files in folder mode
- Optional parallel execution across enabled algorithms in single-file mode
- Run-configuration save/load via versioned JSON
- Skip-existing logic based on the input file metadata, app version, settings, and output existence
- Continue-on-error folder mode with batch error logging
- Optional folder-batch combination of per-algorithm tree and crown outputs
- Summary JSON output with per-algorithm execution and postprocessing timing breakdowns

## Run

```powershell
python -m treemapper.app
```

or:

```powershell
treemapper
```

## GUI Parameter Reference

This section documents the main controls that appear in the `Input/Output options`, `Processing`, and `Execution` cards.

### Input/Output Options Card

| GUI setting | Meaning |
| --- | --- |
| `Mode` | Chooses between `Single file` and `Folder batch`. This changes how the input selector behaves and which execution settings are relevant. |
| `Input file` / `Input folder` | Path to the LAS/LAZ file to process, or to the folder whose LAS/LAZ contents will be scanned. In folder mode, recursion depends on `Scan subfolders in batch mode`. |
| `Output folder` | Directory where vectors, GeoTIFFs, summary JSON files, and optional error logs or combined batch outputs are written. |
| `Load Config` | Opens a saved run-configuration JSON file and restores the GUI state from it. |
| `Save Config` | Writes the current GUI state to a versioned JSON file. This includes global settings and every algorithm toggle and parameter, including classification cleanup mode, PDAL refinement, the explicit `pdal.exe` path, use of LAS class `2` ground points, point-only and fast point-only export, single-file algorithm parallelism, verbose stage logging, continue-on-error, skip-existing, and batch-combine behavior. |
| `Reset Defaults` | Resets the GUI to its startup state, equivalent to reopening the app. |

### Processing Card

These settings affect shared preprocessing, output format, raster generation, and whether crown polygon layers are written.

| GUI setting | Meaning |
| --- | --- |
| `Output format` | Chooses vector output format: `GeoPackage` or `Shapefile`. |
| `Export tree points only (skip crown polygon layers)` | Writes only the tree-point layer while keeping the existing height and crown-derived attributes on those points. This skips writing crown polygon geometry and can significantly reduce vector export time. |
| `Fast point-only output (ID + height only; skip crown metrics)` | Available only when tree-points-only export is enabled. Writes a minimal tree-point layer and skips crown polygon materialization, crown-derived attribute calculations, and detachable crown segmentation steps where the selected workflow supports seed-only output. |
| `Fast point-only with height stats (skip crown metrics)` | Intermediate fast mode. Also requires tree-points-only export, skips crown polygon materialization and crown-derived metrics, but keeps point-height statistics on the tree layer: mean, 95th percentile, standard deviation, and base height. |
| `Minimum tree height (m)` | Global lower height threshold used throughout the app. Depending on the workflow, it acts as a canopy mask, a seed eligibility threshold, or a lower bound on accepted crowns. |
| `CHM resolution (m)` | Cell size used to rasterize the canopy-height model. This affects all CHM-based workflows and the resolution of any saved CHM GeoTIFF. |
| `Ground surface resolution (m)` | Cell size used to estimate the ground surface that normalizes point heights. It also affects the exported DEM resolution. |
| `Gaussian smoothing sigma` | Shared CHM smoothing control applied during preprocessing. This is an app-level preprocessing choice, not a canonical parameter of every algorithm. |
| `Classification cleanup mode` | Chooses how strongly preprocessing trusts LAS classes for canopy support. `Legacy` preserves the older permissive behavior. `Vegetation Priority` uses classes `3, 4, 5` when they are sufficiently present and otherwise falls back to the legacy class mask. `Vegetation Only` trusts only classes `3, 4, 5` and can intentionally return zero detections on tiles without reliable vegetation classes. |
| `Preprocessing rasters` -> `Save DEM GeoTIFF` | Saves the interpolated digital elevation model once per input tile as `tile__dem.tif`. |
| `Preprocessing rasters` -> `Save DSM GeoTIFF` | Saves the digital surface model once per input tile as `tile__dsm.tif`. |
| `Preprocessing rasters` -> `Save CHM GeoTIFF` | Saves the canopy-height model actually used by the app once per input tile as `tile__chm.tif`. |
| `Use PDAL refinement when available` | Optionally runs a hybrid PDAL cleanup pipeline before normal preprocessing. The current path uses outlier filtering, SMRF ground labeling, and `HeightAboveGround` support when a valid PDAL backend is available. If PDAL is missing, invalid, or fails, the app logs the reason and falls back to the pure-Python workflow. Backend resolution order is: explicit GUI `PDAL executable`, then Python `pdal` module, then `pdal.exe` on `PATH`. |
| `PDAL executable` | Optional full path to the preferred `pdal.exe`. This is the recommended Windows setup because it avoids ambiguity when multiple PDAL installs exist and does not depend on the Python `pdal` module. When set, this path is tried first. |
| `Test PDAL` | Validates the selected or auto-discovered PDAL backend by checking the version, required filters and readers/writers (`filters.outlier`, `filters.smrf`, `filters.hag_nn`, `readers.las`, `writers.las`), and a small smoke-test pipeline. Use this before enabling PDAL refinement on a new machine. |
| `Use LAS class 2 ground classifications when available` | Uses ASPRS class `2` ground points when present; otherwise the app falls back to an internal ground-surface estimator. |
| `Scan subfolders in batch mode` | In folder mode, recursively scans nested directories for `.las` and `.laz` files. |

Important note:

- DEM, DSM, and CHM are shared preprocessing products. They are not recomputed separately per algorithm.
- The run-config JSON persists the current `Classification cleanup mode`, `Use PDAL refinement when available`, `PDAL executable`, `Export tree points only (skip crown polygon layers)`, both fast point-only modes, and `Use LAS class 2 ground classifications when available` settings and restores them on load.
- Saved `PDAL executable` paths are machine-specific. If a run-config JSON is moved to another computer, that path may need to be updated and revalidated with `Test PDAL`.

### Execution Card

These settings control parallelism, run reuse, folder-batch resilience, and post-batch merging.

| GUI setting | Meaning |
| --- | --- |
| `Run algorithms in parallel for single-file mode` | In single-file mode, enabled algorithms may run concurrently when more than one workflow is active and `Worker count` is greater than `1`. Shared preprocessing is still done only once for the tile. |
| `Verbose processing log (stage-by-stage messages)` | Adds timestamped stage messages to the left-side log for file loading, PDAL refinement, DEM/DSM/CHM preprocessing, raster export, algorithm execution, and batch combination. In folder-parallel mode, per-file stage traces are replayed after each file completes rather than streamed live from child processes. |
| `Combine all processed folder outputs into merged tree layers by algorithm (and crowns when exported)` | In folder mode, concatenates all processed tile outputs by algorithm after the batch finishes. Tree points are always merged. Crown layers are merged only when crown polygon export is enabled. This is a merge of outputs, not a spatial deduplication of overlapping tiles. |
| `Continue folder batch after file or algorithm errors and write an error log` | In folder mode, algorithm- or file-level failures are logged and the batch continues with the remaining work. The log is written to `treemapper_batch_errors_YYYYMMDD_HHMMSS.log` in the output folder. |
| `Enable parallel processing for folder mode` | In folder mode, files are processed concurrently when `Worker count` is greater than `1`. |
| `Skip completed file and algorithm outputs when they already match` | Reuses prior outputs only when the app can verify that the input file metadata, app version, relevant settings, and expected outputs still match. Reuse is evaluated per algorithm and per saved raster. |
| `Worker count` | Shared worker-count control used by whichever parallel mode is active: folder-level parallelism or single-file algorithm parallelism. |

Important note:

- The run-config JSON also persists the current execution controls, including verbose processing log mode, parallel toggles, worker count, continue-on-error, skip-existing reuse, and batch-output combination.

## Output

Each enabled algorithm writes:

- a tree-point layer with tree-top coordinates and crown or height statistics
- a crown polygon layer when the workflow produces crowns and crown export is enabled
- an entry in the summary JSON manifest for that input tile

### Per-Algorithm Vector Output Naming

- Shapefile:
  - `tile__<algorithm>__trees.shp`
  - optionally `tile__<algorithm>__crowns.shp` when crown polygon export is enabled
- GeoPackage:
  - `tile__<algorithm>.gpkg` with layer `trees`, and layer `crowns` when crown polygon export is enabled

### Shared Raster Output Naming

- `tile__dem.tif`
- `tile__dsm.tif`
- `tile__chm.tif`

### Folder-Batch Combined Output Naming

- Shapefile:
  - `batch_combined__<algorithm>__trees.shp`
  - optionally `batch_combined__<algorithm>__crowns.shp` when crown polygon export is enabled
- GeoPackage:
  - `batch_combined__<algorithm>.gpkg` with layer `trees`, and layer `crowns` when crown polygon export is enabled

### Summary JSON

Each processed input tile also writes a summary JSON manifest:

- `tile__summary.json`

The summary records, among other fields:

- input file metadata
- the effective settings used for the run
- output paths for each enabled algorithm
- whether an algorithm result was newly generated or skipped
- per-algorithm `execution_seconds`
- per-algorithm `timing_seconds` for detection, postprocessing, crown metrics, export, and total workflow time
- any saved preprocessing rasters
- warnings, errors, and cancellation state

### Exported Attributes

In the default full-attribute modes, exported tree points and crown polygons include attributes such as:

- tree height
- mean, standard deviation, and 95th-percentile height
- crown depth
- crown area and perimeter
- equivalent crown diameter
- maximum and minimum crown diameter
- elongation
- compactness
- solidity
- relief ratio
- point count assigned to the tree

Fast point-only output intentionally drops the height-distribution and crown-derived attributes above and keeps only `algorithm`, `source`, `tree_id`, `tree_h`, `pt_count`, `seed_h`, `seed_x`, `seed_y`, `wave_scale`, and point geometry. The intermediate fast point-only height-stats mode keeps those fields plus `h_mean`, `h_p95`, `h_std`, and `base_h`, while still omitting crown metrics such as `crown_area`, `crown_peri`, `crown_dpth`, `diam_max`, `diam_min`, `compact`, `solidity`, and `relief`. The summary `timing_seconds` block can be used to see whether remaining runtime is in detection itself or in postprocessing/export.

## Important Scope Note

This application implements methods that are inspired by the cited papers, by widely used forestry packages such as `lidR` and `ForestTools`, and by one companion script-derived workflow imported into this app. It does not claim to be a bit-for-bit reproduction of the original source code from those papers or packages.

The tables below distinguish between:

- canonical parameters: parameters that exist in the paper or in authoritative package documentation for that method family
- app-specific parameters: parameters added in this application for robustness, crown polygon generation, clustering control, preprocessing, or backend-specific implementation details

That distinction matters. Several workflows here are faithful to the method family, but not exact reproductions of every preprocessing, backend, or post-processing step described in the original publications.

## Algorithm Parameter Guide

### 1. Variable Window

**Primary references**

- Popescu and Wynne (2004)
- `lidR::itd_lmf`

**Canonical method**

The canonical local-maximum-filter method searches a CHM with a moving window whose size is fixed or varies as a function of canopy height. The central assumption is that local maxima within appropriately sized windows correspond to tree tops. In `lidR`, the core controls are:

- `ws`: window size, numeric or a function of height
- `hmin`: minimum height below which a point or pixel cannot be a treetop
- `shape`: square or circular moving-window shape
- `ws_args`: optional arguments passed to the `ws` function

Popescu and Wynne emphasize that the window size must be calibrated from a relationship between tree height and crown diameter. It is not universal across forest types.

**How this app maps the method**

| App parameter | Canonical or app-specific | Rigorous meaning |
| --- | --- | --- |
| `Window slope` | Canonical mapping of `ws` | Slope of the linear height-to-window function used here: `window_size_m = window_intercept + window_slope * height`. |
| `Window intercept` | Canonical mapping of `ws` | Intercept of the height-to-window relationship. |
| `Maximum window size (m)` | App-specific safeguard | Upper cap applied to the derived window size to prevent unrealistic neighborhoods in very tall canopy. |
| `Minimum separation (m)` | App-specific post-filtering | Minimum spacing between accepted local maxima after seed extraction. |
| `Minimum tree height (m)` | Canonical mapping of `hmin` | Global lower canopy threshold for seed eligibility. |
| `Radial step (m)` | App-specific crown delineation | Step length used only by the app's radial crown polygon generator after treetop detection. |
| `Crown drop fraction` | App-specific crown delineation | Radial stopping rule based on the fraction of the seed height at which a spoke stops growing. |
| `Maximum crown factor` | App-specific crown delineation | Maximum allowed crown diameter as a proportion of tree height during radial crown construction. |

**Implementation fidelity note**

The original method and `lidR::itd_lmf` expose window shape explicitly. This app fixes seed detection to a raster local-maximum backend with a height-dependent neighborhood size and does not expose the window-shape choice. The crown polygons are app-specific post-processing, not part of the canonical Popescu and Wynne detector.

### 2. Watershed

**Primary references**

- Meyer and Beucher (1990) for watershed segmentation
- `ForestTools::mcws`
- historical `lidR` watershed documentation

**Canonical method**

Marker-controlled watershed segments a CHM by flooding an inverted surface from predefined markers, usually treetop points. In `ForestTools::mcws`, the central controls are:

- `treetops`: marker points
- `CHM`: canopy-height model
- `minHeight`: minimum CHM height eligible for crown segmentation

Older `lidR` documentation also distinguishes marker-controlled watershed from the older simple-watershed interface.

**How this app maps the method**

| App parameter | Canonical or app-specific | Rigorous meaning |
| --- | --- | --- |
| `Seed window slope` | App-specific marker generation | Used only to generate treetop markers before watershed segmentation. |
| `Seed window intercept` | App-specific marker generation | Same role as above. |
| `Maximum window size (m)` | App-specific marker generation | Same role as above. |
| `Minimum separation (m)` | App-specific marker generation | Same role as above. |
| `Minimum tree height (m)` | Canonical mapping of `minHeight` / `th_tree` | Lower CHM threshold for crown membership. Pixels below this threshold are masked out of the watershed. |
| `Compactness` | App-specific backend parameter | Regularization term passed to the `scikit-image` watershed implementation. |
| `Maximum crown factor` | App-specific post-segmentation cap | Maximum crown diameter, expressed as a proportion of seed height, applied after watershed assignment. |

**Implementation fidelity note**

This is a marker-controlled watershed workflow, but its backend is `scikit-image`, not the original morphology packages used by some forestry implementations. The GUI therefore exposes marker-generation controls and a backend-specific compactness term rather than the exact argument set of any one external package.

### 3. Enhanced Watershed

**Source lineage**

- Adapted from the companion `lidar_tree_detection.py` workflow supplied outside this repository

**Method family**

This is a hybrid workflow rather than a single named literature interface. The implemented sequence is:

1. rebuild a base CHM from the prepared DEM and DSM
2. smooth the CHM
3. detect seeds with an adaptive local-maximum filter
4. segment crowns with marker-controlled watershed
5. reject implausible crowns using 2D shape metrics and 3D point-structure metrics

Because there is no single canonical paper interface for this exact hybrid as implemented in the app, the parameters below should be treated as implementation controls. Several of them correspond directly to the rejection rules visible in the code.

**How this app exposes the method**

| App parameter | Canonical or app-specific | Rigorous meaning |
| --- | --- | --- |
| `CHM smoothing sigma (m)` | App-specific preprocessing | Gaussian smoothing applied to the reconstructed CHM before seed extraction and watershed. |
| `Watershed compactness` | App-specific backend parameter | Regularization term passed to watershed segmentation. |
| `Adaptive LMF slope` | App-specific adaptive seed control | Slope of the adaptive local-maximum seed window. |
| `Adaptive LMF intercept (m)` | App-specific adaptive seed control | Intercept of the adaptive local-maximum seed window. |
| `Minimum tree height (m)` | App-specific global gate | Lower bound on vegetation and accepted apex height. |
| `Minimum circularity` | App-specific filter `F2` | Rejects 2D segments whose circularity is below the threshold. |
| `Minimum solidity` | App-specific filter `F3` | Rejects 2D segments whose solidity is below the threshold. |
| `Maximum eccentricity` | App-specific filter `F4` | Rejects elongated 2D segments whose eccentricity exceeds the threshold. |
| `Allometric ratio lower bound` | App-specific filter `F5` | Lower bound on `crown_radius / apex_height`. |
| `Allometric ratio upper bound` | App-specific filter `F5` | Upper bound on `crown_radius / apex_height`. |
| `Minimum roughness ratio` | App-specific filter `F6` | Lower bound on `(apex_height - mean_chm) / apex_height`. |
| `Minimum apex / mean CHM` | App-specific filter `F7` | Lower bound on `apex_height / mean_segment_height`. |
| `Minimum vertical spread` | App-specific filter `F8` | Lower bound on the normalized interquartile spread of the assigned point heights. |
| `Maximum single-return fraction` | App-specific filter `F9` | Rejects crowns dominated by single-return points beyond the threshold. |
| `Maximum tree height (m)` | App-specific filter `F1` | Upper bound on accepted apex height. |
| `Maximum crown radius (m)` | App-specific filter `F10` | Upper bound on accepted crown radius. |

**Implementation fidelity note**

This section is documented against the implementation itself. It is intentionally not presented as a paper-exact parameterization of a single published algorithm.

### 4. Dalponte

**Primary references**

- Dalponte and Coomes (2016)
- `lidR::its_dalponte2016`

**Canonical method**

This method is a seed-plus-region-growing segmentation on a CHM. In `lidR`, the canonical parameters are:

- `th_tree`: pixels below this height cannot belong to a tree
- `th_seed`: a pixel can join a crown only if it exceeds `th_seed * seed_height`
- `th_cr`: a pixel can join a crown only if it exceeds `th_cr * current_region_mean_height`
- `max_cr`: maximum crown diameter, in pixels

**How this app maps the method**

| App parameter | Canonical or app-specific | Rigorous meaning |
| --- | --- | --- |
| `Seed window slope` | App-specific seed generation | Used only to derive treetop seeds before region growing. |
| `Seed window intercept` | App-specific seed generation | Same role as above. |
| `Maximum window size (m)` | App-specific seed generation | Same role as above. |
| `Minimum separation (m)` | App-specific seed generation | Same role as above. |
| `Seed threshold` | Canonical mapping of `th_seed` | A pixel is accepted only if `pixel_height >= threshold_seed * seed_height`. |
| `Region threshold` | Canonical mapping of `th_cr` | A pixel is accepted only if `pixel_height >= threshold_crown * current_region_mean_height`. |
| `Tree threshold (m)` | Canonical mapping of `th_tree` | Lower CHM threshold for crown-growing. In practice, the app applies the stricter of this setting and the global `Minimum tree height (m)`. |
| `Maximum crown factor` | App-specific adaptation of `max_cr` | This app constrains maximum crown diameter as a proportion of seed height rather than exposing `max_cr` directly in pixels. |

**Implementation fidelity note**

This is correctly described as "Dalponte-style". The app follows the CHM region-growing logic documented in `lidR`, but it does not reproduce the full original preprocessing and post-processing chain from the carbon-mapping workflow.

### 5. Silva

**Primary references**

- Silva et al. (2016)
- `lidR::its_silva2016`

**Canonical method**

The `lidR` documentation describes this as a seed-plus-Voronoi-tessellation method with biological constraints. Its canonical controls are:

- `max_cr_factor`: maximum crown diameter as a proportion of tree height
- `exclusion`: remove pixels lower than `exclusion * tree_height`

**How this app maps the method**

| App parameter | Canonical or app-specific | Rigorous meaning |
| --- | --- | --- |
| `Seed window slope` | App-specific seed generation | Used to derive treetop seeds before Voronoi assignment. |
| `Seed window intercept` | App-specific seed generation | Same role as above. |
| `Maximum window size (m)` | App-specific seed generation | Same role as above. |
| `Minimum separation (m)` | App-specific seed generation | Same role as above. |
| `Minimum tree height (m)` | Canonical masking control | Global lower CHM threshold applied before assignment. |
| `Maximum crown factor` | Canonical mapping of `max_cr_factor` | Maximum crown diameter as a proportion of tree height. |
| `Exclusion ratio` | Canonical mapping of `exclusion` | Discards pixels whose CHM value is below `exclusion_ratio * seed_height`. |

**Implementation fidelity note**

This app uses nearest-neighbor CHM assignment with the same two Silva-style biological constraints documented in `lidR`. It should be interpreted as a Silva-style segmentation, not as a reproduction of the broader attribute-imputation study.

### 6. Wavelet

**Primary references**

- Falkowski et al. (2006)

**Canonical method**

Falkowski et al. describe a spatial wavelet analysis workflow in which a CHM is convolved with two-dimensional Mexican hat wavelets across a range of likely crown diameters. The essential user choices are the tested scale range, the scale increment, and the rule used to retain peaks in the transformed surface.

**How this app maps the method**

| App parameter | Canonical or app-specific | Rigorous meaning |
| --- | --- | --- |
| `Minimum crown diameter (m)` | Canonical mapping of the lower tested scale | Smallest crown-diameter scale tested by the detector. |
| `Maximum crown diameter (m)` | Canonical mapping of the upper tested scale | Largest crown-diameter scale tested by the detector. |
| `Diameter step (m)` | Canonical mapping of scale increment | Increment between tested crown-diameter scales. The paper illustrates finer steps than the app defaults; the app uses a coarser default for practical runtime. |
| `Minimum tree height (m)` | Canonical canopy mask | Lower CHM threshold below which detections are ignored. |
| `Relative response threshold` | App-specific response cutoff | Minimum relative scale-space response required for a peak to be accepted. |
| `Minimum separation (m)` | App-specific peak filtering | Minimum spacing between accepted detections after scale-aware suppression. |
| `Crown method` | App-specific post-detection choice | Chooses whether crowns are derived by watershed segmentation or radial polygons after wavelet-based treetop detection. |
| `Maximum crown factor` | App-specific post-detection cap | Crown-size cap used by the downstream crown-delineation stage. |

**Implementation fidelity note**

This workflow is wavelet-inspired rather than a strict reimplementation of the original Matlab Mexican-hat code. The app uses a multi-scale Laplacian-of-Gaussian detector over the CHM, stores the best-response diameter per seed, and then passes those detections into watershed or radial crown delineation.

### 7. 3D HDBSCAN

**Method family**

This workflow applies standard HDBSCAN-style density clustering to normalized 3D vegetation points, then adapts it to airborne LiDAR tree detection through voxel thinning, anisotropic height scaling, tiled processing, and point-label propagation.

The standard HDBSCAN controls are:

- `min_cluster_size`
- `min_samples`

The remaining controls exposed here are application-specific adaptations that make the clustering usable on large airborne point clouds.

**How this app exposes the method**

| App parameter | Canonical or app-specific | Rigorous meaning |
| --- | --- | --- |
| `Minimum cluster size` | Canonical HDBSCAN parameter | Smallest dense cluster that will be retained as a tree candidate. |
| `Minimum samples` | Canonical HDBSCAN parameter | Core-density conservativeness control. Larger values make the clustering stricter and noisier points easier to reject. |
| `Minimum tree height (m)` | App-specific vegetation gate | Lower bound applied before clustering; only points above this normalized height are eligible. |
| `Z-scale factor` | App-specific anisotropy control | Multiplies normalized height before clustering so the vertical dimension contributes at a controlled weight relative to horizontal spacing. |
| `Voxel Z size (m)` | App-specific pre-thinning control | Vertical voxel size used during voxel thinning before clustering. The app keeps the highest point in each occupied voxel column. |
| `Tile size (m)` | App-specific scalability control | Size of the temporary clustering tiles used to process large point clouds in manageable chunks. |
| `Tile overlap (m)` | App-specific seam-reduction control | Overlap between clustering tiles. This reduces seam artifacts when clusters approach tile boundaries. |
| `Noise reach distance (m)` | App-specific noise reassignment control | Maximum XY distance used to reassign noise points to the nearest cluster centroid after initial clustering. |

**Implementation fidelity note**

The app fixes `cluster_selection_method="eom"` internally and does not expose that choice in the GUI. It also excludes non-canopy classes from clustering and then propagates cluster labels back from the thinned point set to the original vegetation points.

## Literature and Documentation References

- Popescu, S. C., and Wynne, R. H. (2004). *Seeing the Trees in the Forest: Using Lidar and Multispectral Data Fusion with Local Filtering and Variable Window Size for Estimating Tree Height.* [ASPRS PDF](https://www.asprs.org/wp-content/uploads/pers/2004journal/may/2004_may_589-604.pdf)
- `lidR::itd_lmf` documentation. [RDocumentation](https://www.rdocumentation.org/packages/lidR/versions/4.2.2/topics/itd_lmf)
- The app's `Enhanced Watershed` workflow is documented against its implementation in `src/treemapper/algorithms/enhanced_watershed.py` because it is a hybrid, script-derived workflow rather than a single canonical literature interface.
- Dalponte, M., and Coomes, D. A. (2016). *Tree-centric mapping of forest carbon density from airborne laser scanning and hyperspectral data.* [DOI](https://doi.org/10.1111/2041-210X.12575)
- `lidR::its_dalponte2016` documentation. [rdrr.io](https://rdrr.io/cran/lidR/man/its_dalponte2016.html)
- Silva, C. A., Hudak, A. T., Vierling, L. A., Loudermilk, E. L., O'Brien, J. J., Hiers, J. K., and Khosravipour, A. (2016). *Imputation of Individual Longleaf Pine (Pinus palustris Mill.) Tree Attributes from Field and LiDAR Data.* [DOI](https://doi.org/10.1080/07038992.2016.1196582)
- `lidR::its_silva2016` documentation. [RDocumentation](https://www.rdocumentation.org/packages/lidR/versions/4.2.2/topics/its_silva2016)
- `lidR::its_watershed` documentation. [rdrr.io](https://rdrr.io/cran/lidR/man/its_watershed.html)
- `ForestTools::mcws` documentation. [rdrr.io](https://rdrr.io/cran/ForestTools/man/mcws.html)
- Meyer, F., and Beucher, S. (1990). *Morphological segmentation.*
- Falkowski, M. J., Smith, A. M. S., Hudak, A. T., Gessler, P. E., Vierling, L. A., and Crookston, N. L. (2006). *Automated estimation of individual conifer tree height and crown diameter via two-dimensional spatial wavelet analysis of lidar data.* [US Forest Service PDF](https://www.fs.usda.gov/rm/pubs_other/rmrs_2006_falkowski_m001.pdf)
- The app's `3D HDBSCAN` workflow is documented against its implementation in `src/treemapper/algorithms/hdbscan_3d.py` and the standard HDBSCAN parameter names `min_cluster_size` and `min_samples`.

## Notes

- LAS/LAZ height normalization uses class `2` ground points when available and otherwise falls back to a minimum-surface estimator.
- The recommended target data are aerial point clouds around 10 to 30 points/m^2.
- The app now supports an opt-in class-aware cleanup path. When enabled, canopy support can prioritize vegetation classes `3, 4, 5`, and hard non-canopy exclusions include `6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18`.
- The `Legacy` cleanup mode preserves the older permissive preprocessing path. The class-aware modes additionally constrain CHM interpolation to canopy-support regions so canopy heights do not spill across roads, water, or other unsupported surfaces as easily.
- The optional PDAL refinement path is hybrid rather than mandatory. It improves outlier removal and ground labeling when available, but the app remains fully functional without PDAL installed.
- If exact reproduction of any published algorithm is required for a scientific benchmark, inspect the implementation notes above before using this app as a surrogate for the original method or the original software package.
