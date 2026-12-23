"""Compare the main model with the benchmarks under spatial and random CV.

    python run_benchmarks.py --data stations.csv
    python run_benchmarks.py --demo          # synthetic data, checks that the code runs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import models as M

TARGETS = ["ssi_raw_weekday", "ssi_raw_weekend", "ssi_adj_weekday", "ssi_adj_weekend"]


def demo_data(n=120):
    """Random numbers with the expected column names. Not related to any real station."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"station_id": np.arange(n),
                       "longitude": rng.uniform(2.10, 2.23, n),
                       "latitude": rng.uniform(41.35, 41.45, n)})
    for v in M.BE_VARS:
        df[v] = rng.gamma(2.0, 1.0, n)
    shares = rng.dirichlet(np.ones(6), n)
    df[M.STREET] = shares[:, :5]
    for t in TARGETS:
        df[t] = np.clip(0.7 + 0.03 * (df["d_CBD"] - 2) + rng.normal(0, 0.05, n), 0, 1)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", help="station-level CSV (see README)")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--holdout", action="store_true", help="also run repeated 80/20 and 70/30 splits")
    args = ap.parse_args()
    if not args.demo and not args.data:
        ap.error("give --data FILE or --demo")
    if args.demo:
        M.SEEDS, M.N_ITER = [42], 3

    df = demo_data() if args.demo else pd.read_csv(args.data)
    if not set(M.ILR_COLS) <= set(df.columns):
        df = M.add_ilr(df)
    targets = [t for t in TARGETS if t in df.columns]
    df = df.dropna(subset=M.X_VARS + targets + ["longitude", "latitude"]).reset_index(drop=True)
    X, xy = df[M.X_VARS].astype(float), M.project(df["longitude"], df["latitude"])
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    rows, gains = [], []
    for target in targets:
        y = df[target].values.astype(float)
        schemes = ["spatial", "random"] if "raw" in target else ["spatial"]
        for scheme in schemes:
            preds = {}
            for name in M.MODELS:
                runs = [M.cross_validate(name, X, y, xy, scheme, s) for s in M.SEEDS]
                preds[name] = [p for p, _ in runs]
                scores = [M.r2(y, p) for p in preds[name]]
                rows.append({"target": target, "scheme": scheme, "model": name,
                             "R2": np.mean(scores), "R2_min": min(scores), "R2_max": max(scores),
                             "train_R2": np.mean([t for _, t in runs]),
                             "MAE": np.mean([np.abs(y - p).mean() for p in preds[name]])})
                print(f"{target:18s} {scheme:8s} {name:28s} R2 = {np.mean(scores): .3f}", flush=True)
            main_name = "XGBoost (main model)"
            blocks = M.spatial_blocks(xy, M.SEEDS[0])
            for name in preds:
                if name == main_name:
                    continue
                est, lo, hi = M.block_bootstrap_delta_r2(y, preds[main_name], preds[name], blocks)
                gains.append({"target": target, "scheme": scheme, "comparison": f"{main_name} - {name}",
                              "delta_R2": est, "CI_low": lo, "CI_high": hi})
    pd.DataFrame(rows).to_csv(out / "model_comparison.csv", index=False)
    pd.DataFrame(gains).to_csv(out / "model_differences.csv", index=False)

    if args.holdout:
        hold = []
        for target in [t for t in targets if "raw" in t]:
            y = df[target].values.astype(float)
            for size in (0.2, 0.3):
                for rep in range(2 if args.demo else 10):
                    tr, te = train_test_split(np.arange(len(y)), test_size=size, random_state=rep)
                    m = M.fit_xgb(X.iloc[tr], y[tr], None)
                    hold.append({"target": target, "test_size": size, "rep": rep,
                                 "test_R2": M.r2(y[te], m.predict(X.iloc[te])),
                                 "train_R2": M.r2(y[tr], m.predict(X.iloc[tr]))})
        pd.DataFrame(hold).to_csv(out / "holdout.csv", index=False)
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
