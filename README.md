# Station self-balancing in docked bike-sharing system: model and benchmarks

Code for the predictive models of the study on the built environment and station
inventory stability (Station Self-Balancing Index, SSI) in docked bike-sharing.

## Contents
- `models.py`: main model (XGBoost), benchmarks, spatial block cross-validation,
  block bootstrap for differences in R².
- `run_benchmarks.py`: runs the comparison and writes the results to `results/`.

Benchmarks: OLS, a spline-based GAM-type model, random forest, LightGBM, additive
XGBoost, and kernel ridge regression on station coordinates only.

## Usage
```bash
pip install -r requirements.txt
python run_benchmarks.py --demo                        # synthetic data
python run_benchmarks.py --data stations.csv --holdout
```

## Input format
One row per station:

| Columns | Content |
|---|---|
| `station_id`, `longitude`, `latitude` | identifier and WGS84 coordinates |
| `N_edu`, `N_rec`, `N_res`, `N_emp`, `N_serv`, `LUD`, `d_bus`, `d_rail`, `d_CBD`, `D_cell`, `D_pop`, `D_inter`, `D_road`, `FAR`, `E` | built environment variables |
| `PS`, `BF`, `SF`, `SV`, `SG` | street-view pixel shares (converted to ILR coordinates) |
| `ssi_raw_weekday`, `ssi_raw_weekend` | observed SSI |
| `ssi_adj_weekday`, `ssi_adj_weekend` | jump-screened SSI (optional) |

Coordinates are projected to UTM 31N (EPSG:25831); change `project()` for other regions.
Data are not included. Exact numbers also depend on row order and package versions.

## Data
The bike-sharing dataset is available at OpenDataBCN (https://opendata-ajuntament.barcelona.cat/data/ca/dataset/estat-estacions-bicing).
