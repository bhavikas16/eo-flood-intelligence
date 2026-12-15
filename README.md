# EO Flood Intelligence: multimodal flood detection and 72-hour flood-likelihood prediction
**Demo video:** https://youtu.be/_Ma-RctVAmI?si=MbdQuXwcDWjDDtcc  |  **Technical report:** [technical_report.pdf](technical_report.pdf)
Open-data prototype for an Indian flood-prone study area (Brahmaputra floodplain around **Morigaon, Assam**) that

1. **detects** flooded areas from **Sentinel-1 SAR** by change detection (Sentinel-2 as a cloud-limited cross-check);
2. **predicts** location-based flood likelihood **6, 12, 24, 48 and 72 h ahead** from satellite flood state, observed
   rain (GPM IMERG), forecast rain (NOAA GFS), soil moisture (SMAP L4), terrain (Copernicus DEM, MERIT HAND,
   HydroSHEDS) and land cover (ESA WorldCover);
3. assesses **exposure** (cropland, built-up land, WorldPop population) and **evaluates** everything against
   independent references and baselines with an automated **data-leakage audit**.

> **Disclaimer.** Predictions are **experimental estimates** for research and demonstration. They are **not official
> flood warnings or operational forecasts.** Observed (Sentinel-1) and predicted (model) layers are always labelled.

![architecture](docs/architecture.png)

---

## 1. Quick start (Google Colab, recommended)

1. **Earth Engine account (once).** Go to <https://console.cloud.google.com/earth-engine> with a Google account,
   create a Google Cloud project and register it for **non-commercial use** (education / research). Note the project ID.
2. Open `notebooks/EO_Flood_Intelligence_Colab.ipynb` in Colab (upload it, or open it from your GitHub copy).
3. Set `PROJECT = "your-project-id"` in the first cell and run the cells top to bottom.

Runtime on free Colab: Phase 1 ≈ 5 min, Phase 2 ≈ 10–20 min, Phase 3 dataset ≈ 30–60 min (cached and resumable),
training ≈ 5–10 min, maps ≈ 5 min.

## 2. Local setup

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.10+
pip install -r requirements.txt
earthengine authenticate                                  # once
export EE_PROJECT=your-project-id                         # or pass --project / set it in the config
python scripts/00_check_setup.py                          # all checks should say PASS
python scripts/run_all.py                                 # or run the phases one by one (below)
```

| Step | Command | What it does |
|---|---|---|
| 0 | `python scripts/00_check_setup.py` | Earth Engine login, dataset reachability, download test |
| 1 | `python scripts/01_phase1_inventory.py` | Phase 1: AOI, Sentinel-1/2 inventory, dataset inventory, sample GeoTIFFs, data-readiness note |
| 2 | `python scripts/02_phase2_detect.py` | Phase 2: flood map, area, polygons, exposure, Sentinel-2 agreement, GFD validation, sensitivity |
| 3 | `python scripts/03_phase3_build_dataset.py` | Phase 3: SAR labels for every pass + features at issue time, leakage audit |
| 4 | `python scripts/04_phase3_train_evaluate.py` | Phase 3: baselines + gradient-boosted ensemble, skill on the unseen 2020 season |
| 5 | `python scripts/05_phase3_forecast_maps.py` | Phase 3: likelihood maps with issue/valid times, uncertainty, exposure |
| 6 | `python scripts/06_build_report.py --author "Name" --repo URL` | Phase 4: technical report (Markdown + HTML) |

All scripts accept `--config config/assam_morigaon.yaml` (default) and `--project <id>`. Every scientific parameter
(AOI, dates, thresholds, seasons, lead times, latencies) is in the YAML config.

## 3. Outputs

```
outputs/
├── phase1/  aoi.geojson, s1_acquisitions_*.csv, s1_revisit_stats.csv, s2_scenes_event.csv, gfd_events.csv,
│            gfs_cycle_check.csv, dataset_inventory.csv/.md, samples/*.tif, samples_report.json,
│            quicklook.png, data_readiness.md
├── phase2/  flood_class_<acq>.tif (20 m; 0 dry, 1 new flood, 2 permanent water, 3 excluded terrain, 255 no data),
│            flood_polygons.geojson, areas_by_class.csv, exposure.csv, flood_area_series.csv,
│            metrics_s2_agreement.json, metrics_gfd_validation.json, sensitivity.csv, figures/, phase2_summary.md
├── phase3/  dataset.parquet, leakage_audit.json, skill_table.csv/.md, regional_skill.csv, predictions_test.parquet,
│            feature_importance.csv, reliability.csv, models/*.joblib, figures/,
│            maps/*.tif (band 1 likelihood, band 2 ensemble spread; tags: issue/valid/lead time, disclaimer),
│            maps/maps_index.csv
└── report/  technical_report.md, technical_report.html (self-contained; print to PDF)
```

## 4. Method in brief

**Detection (Phase 2).** Sentinel-1 GRD (Earth Engine: thermal-noise removal, calibration, terrain correction, dB).
Slices of one pass are mosaicked; border noise and extreme incidence angles masked; focal-median speckle filter
(50 m). Reference = median of the **same relative orbit** in January–March (dry season). New flood where post-event
VV < −16 dB (Otsu threshold reported alongside) **and** post − pre ≤ −3 dB. Masks: JRC permanent water (≥ 10 months/yr),
slope > 5°, HAND > 15 m; clusters < 0.5 ha removed.
Validation: Global Flood Database event (MODIS, 250 m) → precision/recall/F1/IoU; Sentinel-2 MNDWI agreement on
cloud-free pixels; visual comparison with ISRO NRSC maps (see `docs/nrsc_comparison.md`); threshold sensitivity grid.

**Prediction (Phase 3).** Labels = Sentinel-1 flood class at ~3,000 fixed floodplain points (100 m) for every pass in
May–October 2017–2020. For lead time *h*, issue time T = V − h. Features known at T:
* static: HAND, elevation, slope, JRC water occurrence, distance to permanent water, HydroSHEDS flow accumulation,
  WorldCover classes;
* regional drivers (area averages, never treated as fine-scale): IMERG rain over 24 h/72 h/7 d/30 d (AOI) and
  72 h/7 d (upstream box); GFS forecast rain T→V (AOI, upstream); SMAP soil moisture lagged 72 h;
* state: point state in the latest SAR map before T, its age, floodplain flooded fraction and its trend.

Models per lead time: persistence, climatology, terrain-only logistic regression (baselines), logistic regression
(all features) and a bootstrap ensemble of histogram gradient-boosted trees (main model; spread = uncertainty).
Train 2017–2019, test on the unseen **2020** season; thresholds tuned out-of-fold (GroupKFold by acquisition).

**Leakage controls** (asserted by `dataset.check_leakage`, result in `outputs/phase3/leakage_audit.json`):
observed rain only from intervals ending ≤ T; forecast rain only from GFS runs initialised ≥ 6 h before T; SMAP only
≥ 72 h old; previous SAR state strictly before T; season-based split.

## 5. Data sources, licences and attribution

| Dataset | Earth Engine ID | Type | Licence / attribution |
|---|---|---|---|
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` | observation | Contains modified Copernicus Sentinel data (free, full, open) |
| Sentinel-2 L2A/L1C | `COPERNICUS/S2_SR_HARMONIZED`, `COPERNICUS/S2_HARMONIZED` | observation | Copernicus open data |
| JRC Global Surface Water v1.4 | `JRC/GSW1_4/GlobalSurfaceWater` | historical | EC JRC, attribution |
| Copernicus DEM GLO-30 | `COPERNICUS/DEM/GLO30` | static | Copernicus DEM licence |
| MERIT Hydro | `MERIT/Hydro/v1_0_1` | static | CC-BY-NC 4.0 / ODbL (non-commercial) |
| HydroSHEDS 15ACC | `WWF/HydroSHEDS/15ACC` | static | HydroSHEDS licence |
| ESA WorldCover 2021 | `ESA/WorldCover/v200` | static | CC-BY 4.0 |
| WorldPop 2020 | `WorldPop/GP/100m/pop` | static (modelled) | CC-BY 4.0 |
| GPM IMERG V07 Final | `NASA/GPM_L3/IMERG_V07` | observation (research grade) | NASA open data |
| NOAA GFS 0.25° | `NOAA/GFS0P25` | **forecast** | Public domain |
| SMAP L4 v008 | `NASA/SMAP/SPL4SMGP/008` | model-assimilated analysis | NASA open data |
| Global Flood Database v1 | `GLOBAL_FLOOD_DB/MODIS_EVENTS/V1` | reference | Tellman et al. 2021, Nature |
| GloFAS v4 historical (optional) | EWDS `cems-glofas-historical` | reanalysis | CEMS-FLOODS licence |

The full inventory (resolution, latency, time fields, role, limitations, access date) is generated in
`outputs/phase1/dataset_inventory.md`. Earth Engine is used under its non-commercial terms; Sentinel scene IDs in all
outputs are the original Copernicus product names, traceable in the Copernicus Data Space Browser.

**Optional river discharge (GloFAS).** Create a free account at the CEMS Early Warning Data Store, accept the
dataset licence, write `~/.cdsapirc` (`url: https://ewds.climate.copernicus.eu/api`, `key: <token>`),
`pip install cdsapi xarray netCDF4`, then set `glofas.enabled: true` in the config.

## 6. Tests

```bash
pytest -q
```
* `test_metrics_time.py` – metrics, Otsu, GFS window maths, rain-window leakage, slice grouping;
* `test_pipeline_local.py` – synthetic end-to-end Phase 3 (features, leakage audit, models, map writing);
* `test_ee_graph.py` – builds every Earth Engine expression offline against the bundled API signatures;
* `test_scripts_dryrun.py` – runs scripts 01–06 with Earth Engine replaced by fakes (control flow and outputs).

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `ee.Initialize` asks for a project / permission denied | Register the Cloud project for Earth Engine (non-commercial) and pass `--project` |
| `Computation timed out` / `User memory limit exceeded` | Re-run (results are cached); increase `gee.tile_scale` to 8; reduce `phase3.n_points` |
| No Sentinel-1 pass in the event window | Widen `event.search_start/search_end` (see `outputs/phase1/s1_acquisitions_event.csv`) |
| An acquisition is skipped: "no dry-season reference" | That orbit has no January–March images in the nearby years; nothing to do (logged) |
| GFS fallback counts > 0 | Some runs are missing in the archive; the previous run is used and counted in `feature_missingness.json` |
| Colab disconnects | Re-run the same cell: every Earth Engine step resumes from `outputs/phase3/cache/` |

## 8. Repository structure

```
config/        YAML configuration (all parameters)
floodintel/    package: gee (data access), catalog, inventory, sar, optical, reference, features, dataset,
               models, metrics, forecast, exposure, vector, viz, report, glofas, timeutils, cli
scripts/       00-06 phase scripts and run_all.py
notebooks/     Colab demonstration notebook (Phase 4)
tests/         unit, offline Earth Engine and dry-run tests
docs/          report template, demo-video script, NRSC comparison guide, architecture figure
```

## 9. Limitations

SAR misses water under canopy and between buildings; paddy water counts as inundation; labels are satellite-derived,
not ground truth; Sentinel-1 revisit gaps (worse after Sentinel-1B's loss in Dec 2021); rain and soil moisture are
coarse and used only as regional drivers; IMERG Final latency would require IMERG Early/Late operationally; no water
depth is estimated because no depth labels exist for the area.

## License

Code: MIT (see `LICENSE`). Data remain under their providers' licences (Section 5).
