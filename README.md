# Surface warming and runoff at new US data centers: analysis code

Code for the manuscript "Separating land conversion from waste heat in the surface warming of new US data centers: a matched-control assessment with Landsat and MODIS" (Muhaiminul Islam and Md Shahriar Ahmed).

The workflow compares data centers that began construction from 2010 to 2023 with warehouses built on similar land in the same regions and years, and estimates the change in land surface temperature (Landsat and MODIS), surface albedo and NDVI, and storm runoff.

## Data

All inputs are public and are not stored in this repository:
OpenStreetMap building footprints, Annual NLCD Collection 1.1 land cover and impervious surface (USGS), Landsat Collection 2 Level 2, MODIS MOD11A2 and MYD11A2 (Collection 6.1), gNATSGO soils (USDA NRCS) and NOAA Atlas 14 precipitation frequency estimates. Landsat and MODIS are read from Microsoft Planetary Computer, which needs no account.

## Structure

| Folder / script | Purpose |
|---|---|
| `config/config.yaml` | Paths and analysis settings |
| `code/common.py` | Shared helper functions |
| `code/01_build_inventory.py` | Data center and warehouse footprints from OpenStreetMap |
| `code/02_landcover_and_dating.py` | Annual NLCD land cover and construction year |
| `code/03_match_controls.py` | Mahalanobis matching of warehouse controls |
| `code/04_landsat_lst.py` | Landsat summer LST for footprints and 1 to 2 km rings |
| `code/05_event_study.py` | Matched event-study estimation and robustness checks |
| `code/06_runoff_wetland_carbon.py` | Curve number runoff and land replaced |
| `code/07_figures.py`, `08_descriptive.py`, `09_collect_numbers.py`, `metro_labels.py` | Figures, descriptive tables and reported numbers |
| `code/10b_build_site_table.py`, `10_ml_prediction.py`, `11_ml_figures.py` | Machine learning and double machine learning |
| `code/pc/12_modis_lst.py`, `code/pc/15a_modis_panel.py`, `code/15_night_analysis.py` | MODIS day and night dose analysis |
| `code/pc/13_atlas14_storms.py`, `code/17_runoff_atlas14.py` | NOAA Atlas 14 design storms and runoff |
| `code/pc/14_landsat_albedo.py`, `code/18_albedo_mechanism.py` | Landsat albedo and NDVI |
| `code/16_inference_upgrades.py` | Region clustering, wild bootstrap, randomization inference and equivalence tests |
| `code/19_energy_bound.py` | Heat-flux bound |
| `code/20_q1_figures.py`, `code/figures/`, `code/pc/21_lst_raster_maps.py` | Manuscript figures and maps |
| `tests/synthetic_check.py` | Synthetic test of the event-study estimator |

## Running

```
conda env create -f environment.yml
conda activate dcfoot
cd code
python 01_build_inventory.py
python 02_landcover_and_dating.py
python 03_match_controls.py
python 04_landsat_lst.py dc_sites.gpkg dc
python 04_landsat_lst.py study_sites.gpkg wh ../data/processed/controls_list.txt
python 05_event_study.py
python 06_runoff_wetland_carbon.py
python 08_descriptive.py
python 07_figures.py
python 09_collect_numbers.py
```
Then run the machine-learning, MODIS, Atlas 14, albedo, inference and heat-flux scripts in numerical order. Paths are set in `config/config.yaml` and at the top of each script and may need to be adjusted to the local folder layout.

## Contact

Muhaiminul Islam, Iowa State University (muhaiminul.urp13@gmail.com)
