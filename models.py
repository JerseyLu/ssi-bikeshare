"""Main model and benchmarks for station inventory stability (SSI).

The module is data-agnostic: it takes a station-level table and contains no
data, file paths or access keys.
"""
import warnings

import numpy as np
import xgboost as xgb
from lightgbm import LGBMRegressor
from pyproj import Transformer
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- variables
STREET = ["PS", "BF", "SF", "SV", "SG"]
ILR_COLS = [f"ilr{i}" for i in range(1, 6)]
BE_VARS = ["N_edu", "N_rec", "N_res", "N_emp", "N_serv", "LUD", "d_bus", "d_rail",
           "d_CBD", "D_cell", "D_pop", "D_inter", "D_road", "FAR", "E"]
X_VARS = BE_VARS + ILR_COLS

# ---------------------------------------------------------------- settings
SEEDS = [42, 7]          # outer fold assignments
N_ITER = 40              # random-search draws for the boosting models
N_BLOCKS = 10

XGB_SPACE = {"n_estimators": [200, 400, 600], "learning_rate": [0.01, 0.02, 0.05],
             "max_depth": [2, 3, 4], "subsample": [0.6, 0.8, 1.0],
             "colsample_bytree": [0.7, 1.0], "reg_alpha": [0.0, 0.1, 1.0],
             "reg_lambda": [0.5, 1.0, 5.0], "min_child_weight": [1, 5, 10]}
LGB_SPACE = {"n_estimators": [200, 400, 600], "learning_rate": [0.01, 0.02, 0.05],
             "num_leaves": [4, 8, 16], "max_depth": [2, 3, 4], "subsample": [0.6, 0.8, 1.0],
             "colsample_bytree": [0.7, 1.0], "reg_alpha": [0.0, 0.1, 1.0],
             "reg_lambda": [0.5, 1.0, 5.0], "min_child_samples": [5, 10, 20]}
RF_GRID = {"max_features": [0.33, 0.6, 1.0], "min_samples_leaf": [1, 3, 5, 10]}
GAM_GRID = {"ridge__alpha": [1, 10, 100, 1000]}
KRR_GRID = {"alpha": [0.1, 1.0, 10.0], "gamma": [0.5, 2.0, 8.0]}


# ---------------------------------------------------------------- data preparation
def add_ilr(df):
    """Add the five isometric log-ratio coordinates of the street-view shares."""
    df = df.copy()
    s = df[STREET].astype(float).values
    parts = np.column_stack([s, np.clip(1 - s.sum(1), 0, None)])     # sixth part: other pixels
    parts = np.where(parts <= 0, 0.65 * parts[parts > 0].min(), parts)
    parts = parts / parts.sum(1, keepdims=True)
    sbp = [([0, 1, 2, 3, 4], [5]), ([0, 1, 2], [3, 4]), ([0], [1, 2]), ([1], [2]), ([3], [4])]
    lp = np.log(parts)
    for k, (pos, neg) in enumerate(sbp, 1):
        r, q = len(pos), len(neg)
        df[f"ilr{k}"] = np.sqrt(r * q / (r + q)) * (lp[:, pos].mean(1) - lp[:, neg].mean(1))
    return df


def project(lon, lat, epsg=25831):
    """Longitude/latitude to metres (default: UTM 31N)."""
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    return np.column_stack(t.transform(np.asarray(lon), np.asarray(lat)))


def spatial_blocks(xy, seed):
    return KMeans(N_BLOCKS, n_init=20, random_state=seed).fit_predict(xy)


def outer_splits(xy, scheme, seed):
    """Yield (train, test, training-block labels) for spatial or random 5-fold CV."""
    if scheme == "random":
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(xy):
            yield tr, te, None
    else:
        blocks = spatial_blocks(xy, seed)
        for tr, te in GroupKFold(5).split(xy, groups=blocks):
            yield tr, te, blocks[tr]


def inner_cv(X, groups, random_state=0):
    if groups is None:
        return list(KFold(5, shuffle=True, random_state=random_state).split(X))
    return list(GroupKFold(min(5, len(np.unique(groups)))).split(X, groups=groups))


# ---------------------------------------------------------------- models
def _search(estimator, space, X, y, cv):
    return RandomizedSearchCV(estimator, space, n_iter=N_ITER, scoring="neg_mean_squared_error",
                              cv=cv, random_state=42, n_jobs=-1).fit(X, y).best_estimator_


def _grid(estimator, grid, X, y, cv):
    return GridSearchCV(estimator, grid, cv=cv, scoring="neg_mean_squared_error",
                        n_jobs=-1).fit(X, y).best_estimator_


def fit_xgb(X, y, groups, additive=False):
    """Main model. With additive=True each variable forms its own interaction group."""
    extra = {"interaction_constraints": [[c] for c in X.columns]} if additive else {}
    model = xgb.XGBRegressor(random_state=42, n_jobs=1, **extra)
    return _search(model, XGB_SPACE, X, y, inner_cv(X, groups, random_state=42))


def fit_xgb_additive(X, y, groups):
    return fit_xgb(X, y, groups, additive=True)


def fit_lightgbm(X, y, groups):
    model = LGBMRegressor(random_state=42, n_jobs=1, verbose=-1, subsample_freq=1)
    return _search(model, LGB_SPACE, X, y, inner_cv(X, groups))


def fit_random_forest(X, y, groups):
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1)
    return _grid(model, RF_GRID, X, y, inner_cv(X, groups))


def fit_gam(X, y, groups):
    """GAM-type benchmark: cubic spline basis per variable with a ridge penalty."""
    pipe = make_pipeline(SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                           extrapolation="constant"), Ridge())
    return _grid(pipe, GAM_GRID, X, y, inner_cv(X, groups))


def fit_ols(X, y, groups):
    return LinearRegression().fit(X, y)


class CoordinateKRR:
    """Kernel ridge regression on station coordinates only (location benchmark)."""

    def fit(self, xy, y, groups):
        self.mu, self.sd, self.ym = xy.mean(0), xy.std(0), y.mean()
        z = (xy - self.mu) / self.sd
        self.model = _grid(KernelRidge(kernel="rbf"), KRR_GRID, z, y - self.ym, inner_cv(z, groups))
        return self

    def predict(self, xy):
        return self.ym + self.model.predict((xy - self.mu) / self.sd)


MODELS = {"OLS": fit_ols,
          "GAM-type (spline + ridge)": fit_gam,
          "Random forest": fit_random_forest,
          "LightGBM": fit_lightgbm,
          "XGBoost (additive)": fit_xgb_additive,
          "XGBoost (main model)": fit_xgb,
          "KRR (coordinates only)": None}


# ---------------------------------------------------------------- evaluation
def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cross_validate(name, X, y, xy, scheme, seed):
    """Pooled out-of-fold predictions and mean training-fold R2."""
    pred, train_r2 = np.empty(len(y)), []
    for tr, te, groups in outer_splits(xy, scheme, seed):
        if MODELS[name] is None:
            model = CoordinateKRR().fit(xy[tr], y[tr], groups)
            pred[te], fitted = model.predict(xy[te]), model.predict(xy[tr])
        else:
            model = MODELS[name](X.iloc[tr], y[tr], groups)
            pred[te], fitted = model.predict(X.iloc[te]), model.predict(X.iloc[tr])
        train_r2.append(r2(y[tr], fitted))
    return pred, float(np.mean(train_r2))


def block_bootstrap_delta_r2(y, preds_a, preds_b, blocks, n_boot=2000, seed=11):
    """R2(a) - R2(b), averaged over fold seeds, with a 95% spatial-block bootstrap interval."""
    ids = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    est = np.mean([r2(y, a) - r2(y, b) for a, b in zip(preds_a, preds_b)])
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = np.concatenate([ids[k] for k in rng.integers(0, len(ids), len(ids))])
        draws.append(np.mean([r2(y[i], a[i]) - r2(y[i], b[i]) for a, b in zip(preds_a, preds_b)]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return est, lo, hi
