"""
select_features.py - leakage-safe, vehicle-grouped feature selection for the SOH estimator
==========================================================================================
Reads the combined parquet / csv(.gz) (one row = one charging window 3.90 -> 4.05 V) and decides
which scalar features deserve to enter the model.  No neural network is needed.

What it does
  0. Builds a pool of ~30 candidate features that are SOC-blind and PAST-ONLY.
  1. Holds out test vehicles (never touched here) and saves the split for the training script.
  2. Removes near-duplicate features (|Spearman| > --corr_thr), keeping one representative.
  3. Vehicle-grouped CV with a gradient-boosting model:
        - permutation importance on held-out vehicles (+ standard error over folds x repeats)
        - drop-column importance (refit without the feature)
        - group ablation (electrical / curve / thermal / cells / time ...)
  4. Nested top-k curve: smallest k whose CV error is within tolerance of the best -> SELECTED set.
  5. Pairwise permutation interactions among the top features (which interactions matter).
  6. Leakage control: same CV with soc_in / soc_out / dSOC added (shows how much the denominator leaks).

Outputs (in --out):  feature_report.csv  selected_features.json  split.json  interactions.csv  groups.csv

  python select_features.py --data C:\\dataset_300_output\\dataset_300_combined.parquet --out runs\\fs
  python select_features.py --data ... --out runs\\fs --fast          (quick look, fewer rows / no drop-column)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

PARQUET_PATH = r"C:\Users\admin\Desktop\DR2\16 Contributions\Contr05\real-dataset\dataset_300_combined_with_missing.parquet"

# columns that must NEVER become model inputs
FORBIDDEN = ["soc_in", "soc_out", "dSOC", "dQ_Ah", "capacity_Ah", "SOH_pct", "vin", "episode"]
REQUIRED = ["vin", "start_time_s", "duration_s", "mileage_km", "max_temp_c", "min_temp_c", "avg_current_a",
            "max_current_a", "seq_current_a", "seq_voltage_v", "seq_temp_c", "cell_voltages_mid",
            "soc_in", "soc_out", "dSOC", "SOH_pct"]

GROUPS = {
    "dq_proxy":   ["log_dq_proxy"],
    "electrical": ["log_i_mean", "log_i_max", "i_peak_ratio", "log_dur"],
    "curve":      ["i_taper", "i_std_rel", "v_first", "v_last", "dvdt_mv_s", "n_pts"],
    "thermal":    ["t_max", "t_min", "t_spread", "t_seq_mean", "t_rise"],
    "cells":      ["cell_spread", "cell_std", "cell_p95_p5", "cell_max_dev", "cell_min_dev", "n_cells"],
    "time_usage": ["age_days", "mileage_1e5", "log_gap_days", "log_gap_km"],
}
FEAT2GROUP = {f: g for g, fs in GROUPS.items() for f in fs}


# ----------------------------------------------------------------------------- loading / features
def load(path):
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, low_memory=False)
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise SystemExit(f"missing columns: {miss}")
    df = df.dropna(subset=["SOH_pct", "start_time_s", "vin"]).copy()
    return df.sort_values(["vin", "start_time_s"]).reset_index(drop=True)


def add_time_features(df):
    """PAST-ONLY: gaps use the previous window, mileage is forward-filled (never back-filled)."""
    g = df.groupby("vin", sort=False)
    t = df.start_time_s.astype(float)
    df["age_days"] = (t - g.start_time_s.transform("min")) / 86400.0
    df["gap_days"] = g.start_time_s.diff().clip(lower=0) / 86400.0
    mil = g.mileage_km.ffill()
    df["_mil"] = mil
    df["gap_km"] = df.groupby("vin", sort=False)["_mil"].diff().clip(lower=0)
    df["mileage_1e5"] = mil / 1e5
    df["log_gap_days"] = np.log1p(df.gap_days)
    df["log_gap_km"] = np.log1p(df.gap_km / 10.0)
    return df.drop(columns=["_mil", "gap_days", "gap_km"])


def parse_block(col, width):
    out = np.full((len(col), width), np.nan, np.float32)
    for i, s in enumerate(col.values):
        if isinstance(s, str) and s:
            try:
                a = np.asarray(s.split(","), dtype=np.float32)[:width]     # the string 'nan' parses fine
            except ValueError:
                continue
            out[i, : len(a)] = a
    return out


def first_last(a):
    fin = np.isfinite(a)
    has = fin.any(1)
    f = np.where(has, fin.argmax(1), 0)
    l = np.where(has, a.shape[1] - 1 - fin[:, ::-1].argmax(1), 0)
    r = np.arange(len(a))
    return np.where(has, a[r, f], np.nan), np.where(has, a[r, l], np.nan)


def build_features(df):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    X = pd.DataFrame(index=df.index)
    i_mean = np.maximum(np.abs(df.avg_current_a.astype(float).values), 1e-3)
    i_max = np.maximum(np.abs(df.max_current_a.astype(float).values), 1e-3)
    dur = np.maximum(df.duration_s.astype(float).values, 1.0)
    X["log_i_mean"], X["log_i_max"], X["log_dur"] = np.log(i_mean), np.log(i_max), np.log(dur)
    X["i_peak_ratio"] = i_max / i_mean
    X["log_dq_proxy"] = X.log_i_mean + X.log_dur - np.log(3600.0)          # = log(|I|*t/3600): the implicit dQ

    I = np.abs(parse_block(df.seq_current_a, 50))
    V = parse_block(df.seq_voltage_v, 50)
    T = parse_block(df.seq_temp_c, 50)
    i_first, i_last = first_last(I)
    v_first, v_last = first_last(V)
    t_first, t_last = first_last(T)
    X["i_taper"] = np.clip(i_last / np.maximum(i_first, 1e-3), 0, 5)
    X["i_std_rel"] = np.nanstd(I, 1) / np.maximum(np.nanmean(I, 1), 1e-3)
    X["v_first"], X["v_last"] = v_first, v_last
    X["dvdt_mv_s"] = (v_last - v_first) * 1000.0 / dur
    X["n_pts"] = np.isfinite(I).sum(1)
    X["t_max"], X["t_min"] = df.max_temp_c.astype(float).values, df.min_temp_c.astype(float).values
    X["t_spread"] = X.t_max - X.t_min
    X["t_seq_mean"] = np.nanmean(T, 1)
    X["t_rise"] = t_last - t_first

    C = parse_block(df.cell_voltages_mid, 96)
    n_ok = np.isfinite(C).sum(1)
    C[n_ok < 48] = np.nan                                                   # unusable snapshot -> all NaN
    dev = (C - np.nanmedian(C, 1, keepdims=True)) * 1000.0
    X["cell_spread"] = np.nanmax(dev, 1) - np.nanmin(dev, 1)
    X["cell_std"] = np.nanstd(dev, 1)
    p95, p5 = np.nanpercentile(np.where(np.isfinite(dev), dev, np.nan), [95, 5], axis=1)
    X["cell_p95_p5"] = p95 - p5
    X["cell_max_dev"], X["cell_min_dev"] = np.nanmax(dev, 1), np.nanmin(dev, 1)
    X["n_cells"] = np.where(n_ok >= 48, n_ok, np.nan)
    for c in ["age_days", "mileage_1e5", "log_gap_days", "log_gap_km"]:
        X[c] = df[c].values
    X = X.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    assert not (set(X.columns) & set(FORBIDDEN)), "a forbidden column leaked into the candidate pool"
    return X[[f for g in GROUPS.values() for f in g]]


# ----------------------------------------------------------------------------- modelling helpers
def make_model(args, seed=0):
    return HistGradientBoostingRegressor(max_iter=args.iters, learning_rate=0.08, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=seed)


def mae_pts(y, p):
    return 100.0 * float(np.mean(np.abs(y - p)))


def cv_mae(X, y, splits, cols, args):
    """MAE (SOH points) per fold for a given column subset."""
    out = []
    for tr, te in splits:
        m = make_model(args).fit(X.iloc[tr][cols], y[tr])
        out.append(mae_pts(y[te], m.predict(X.iloc[te][cols])))
    return np.array(out)


def se(a):
    a = np.asarray(a, float)
    return float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")


def redundancy(X, y, thr):
    """Greedy removal of near-duplicates. Representative = lower NaN rate, then higher |rho(y)|."""
    sub = X.sample(min(len(X), 30000), random_state=0)
    corr = sub.corr(method="spearman").abs()
    ry = X.apply(lambda c: abs(pd.Series(c).corr(pd.Series(y, index=X.index), method="spearman")))
    order = sorted(X.columns, key=lambda c: (X[c].isna().mean(), -(ry[c] if np.isfinite(ry[c]) else 0)))
    kept, dropped = [], {}
    for c in order:
        rep = next((k for k in kept if corr.loc[c, k] > thr), None)
        if rep is None:
            kept.append(c)
        else:
            dropped[c] = (rep, float(corr.loc[c, rep]))
    return kept, dropped, ry


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=PARQUET_PATH, help="default: PARQUET_PATH at the top of this file")
    ap.add_argument("--out", default="runs/fs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test_frac", type=float, default=0.15, help="vehicles held out and never used here")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max_rows", type=int, default=60000, help="rows used for selection (random, all vehicles)")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--repeats", type=int, default=3, help="permutation repeats")
    ap.add_argument("--corr_thr", type=float, default=0.95)
    ap.add_argument("--tol", type=float, default=0.03, help="top-k tolerance in SOH points (plus 1 SE)")
    ap.add_argument("--top_pairs", type=int, default=8, help="interactions among this many top features")
    ap.add_argument("--no_dq_proxy", action="store_true", help="exclude log_dq_proxy (explicit current x duration)")
    ap.add_argument("--no_drop_col", action="store_true")
    ap.add_argument("--no_leak_check", action="store_true")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    if args.fast:
        args.max_rows, args.iters, args.repeats, args.no_drop_col = min(args.max_rows, 30000), 80, 2, True
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    # ---- load, time features (full data, because gaps need the previous window), split vehicles
    df = add_time_features(load(args.data))
    vins = np.array(sorted(df.vin.unique()))
    rng.shuffle(vins)
    n_test = max(1, int(round(args.test_frac * len(vins))))
    test_v, dev_v = list(vins[:n_test]), list(vins[n_test:])
    json.dump({"test": test_v, "dev": dev_v, "seed": args.seed}, open(os.path.join(args.out, "split.json"), "w"), indent=1)
    df = df[df.vin.isin(dev_v)]
    print(f"[data] {len(df)} windows on {len(dev_v)} development vehicles ({n_test} test vehicles held out, untouched)")
    fv = df.groupby("vin").start_time_s.min()
    print(f"[data] first start_time_s per vehicle: median {fv.median():.0f} s, max {fv.max():.0f} s "
          f"(small => start_time_s is relative to the record start)")

    if len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=args.seed).sort_values(["vin", "start_time_s"])
    df = df.reset_index(drop=True)
    X = build_features(df)
    if args.no_dq_proxy:
        X = X.drop(columns=["log_dq_proxy"])
    y = (df.SOH_pct.values / 100.0).astype(np.float64)
    groups = df.vin.values
    n_fold = min(args.folds, len(dev_v))
    splits = list(GroupKFold(n_splits=n_fold).split(X, y, groups))
    print(f"[data] {len(X)} rows x {X.shape[1]} candidate features, {n_fold} vehicle-grouped folds "
          f"(features built in {time.time()-t0:.0f}s)")
    nanr = X.isna().mean()
    print("[quality] features with >5% missing:", {c: f"{100*v:.0f}%" for c, v in nanr.items() if v > 0.05} or "none")

    # ---- reference points
    med_mae = np.mean([mae_pts(y[te], np.full(len(te), np.median(y[tr]))) for tr, te in splits])
    dsoc = df.dSOC.values.astype(float)
    sigma_round = 100.0 * np.median(df.SOH_pct.values / 100.0 * np.sqrt(2 / 12) / np.maximum(dsoc, 1))
    print(f"[reference] constant predictor MAE {med_mae:.2f} pts | expected label rounding noise ~ "
          f"{sigma_round:.2f} pts (sigma) -> an oracle that knows the true SOH has MAE ~ {0.8*sigma_round:.2f}")

    # ---- step 2: redundancy
    kept, dropped, ry = redundancy(X, y, args.corr_thr)
    for c, (rep, r) in dropped.items():
        print(f"[redundant] {c:14s} dropped (|rho|={r:.3f} with {rep})")
    Xk = X[kept]
    print(f"[redundancy] {len(kept)} of {X.shape[1]} features kept")

    # ---- step 3: permutation importance on held-out vehicles + fold models
    print("[importance] permutation importance on held-out vehicles ...")
    perm = {c: [] for c in kept}
    base_mae, models = [], []
    for tr, te in splits:
        m = make_model(args).fit(Xk.iloc[tr], y[tr])
        models.append(m)
        Xte, yte = Xk.iloc[te].copy(), y[te]
        b = mae_pts(yte, m.predict(Xte))
        base_mae.append(b)
        for c in kept:
            orig = Xte[c].values.copy()
            for _ in range(args.repeats):
                Xte[c] = rng.permutation(orig)
                perm[c].append(mae_pts(yte, m.predict(Xte)) - b)
            Xte[c] = orig
    base_mae = np.array(base_mae)
    print(f"[baseline] GBM with all {len(kept)} non-redundant features: CV MAE {base_mae.mean():.3f} +- {se(base_mae):.3f} pts")

    # ---- drop-column importance
    drop = {c: [np.nan] * n_fold for c in kept}
    if not args.no_drop_col:
        print("[importance] drop-column (refit without the feature) ...")
        for c in kept:
            cols = [k for k in kept if k != c]
            drop[c] = list(cv_mae(Xk, y, splits, cols, args) - base_mae)

    # ---- group ablation
    print("[groups] removing one whole group at a time ...")
    grow = []
    for g, fs in GROUPS.items():
        present = [f for f in fs if f in kept]
        if not present:
            continue
        rest = [k for k in kept if k not in present]
        if not rest:
            continue
        d = cv_mae(Xk, y, splits, rest, args) - base_mae
        grow.append({"group": g, "n_features": len(present), "delta_mae_pts": d.mean(), "se": se(d)})
    gdf = pd.DataFrame(grow).sort_values("delta_mae_pts", ascending=False)
    gdf.to_csv(os.path.join(args.out, "groups.csv"), index=False)

    # ---- step 4: ranking and nested top-k
    rows = []
    for c in kept:
        rows.append({"feature": c, "group": FEAT2GROUP[c], "nan_rate": nanr[c],
                     "perm_delta": np.mean(perm[c]), "perm_se": se(perm[c]),
                     "drop_delta": np.nanmean(drop[c]) if not args.no_drop_col else np.nan,
                     "drop_se": se(drop[c]) if not args.no_drop_col else np.nan})
    rep = pd.DataFrame(rows).sort_values("perm_delta", ascending=False).reset_index(drop=True)
    order = list(rep.feature)
    print("[top-k] nested curve over the permutation ranking ...")
    ks = list(range(1, len(order) + 1))
    curve = []
    for k in ks:
        r = cv_mae(Xk, y, splits, order[:k], args)
        curve.append((k, r.mean(), se(r)))
    best = min(curve, key=lambda t: t[1])
    thr_mae = best[1] + max(args.tol, best[2] if np.isfinite(best[2]) else 0.0)
    k_sel = next(k for k, m, _ in curve if m <= thr_mae)
    selected = order[:k_sel]
    print("   k   CV MAE   (SE)")
    for k, m, s in curve:
        print(f"  {k:2d}  {m:7.3f}  ({s:.3f}) {' <- selected' if k == k_sel else ''}{'  (best)' if k == best[0] else ''}")

    rep["rank"] = rep.index + 1
    rep["status"] = np.where(rep.feature.isin(selected), "SELECTED", "not selected (weak/redundant given the rest)")
    for c, (r_, rho) in dropped.items():
        rep.loc[len(rep)] = {"feature": c, "group": FEAT2GROUP[c], "nan_rate": nanr[c], "perm_delta": np.nan,
                             "perm_se": np.nan, "drop_delta": np.nan, "drop_se": np.nan, "rank": np.nan,
                             "status": f"dropped: duplicate of {r_} (|rho|={rho:.2f})"}
    rep.to_csv(os.path.join(args.out, "feature_report.csv"), index=False)

    # ---- step 5: pairwise permutation interactions among top features
    top = order[: min(args.top_pairs, len(order))]
    pairs = list(itertools.combinations(top, 2))
    inter = {p: [] for p in pairs}
    if pairs:
        print(f"[interactions] pairwise permutation among the top {len(top)} features ...")
        for (tr, te), m, b in zip(splits, models, base_mae):
            Xte, yte = Xk.iloc[te].copy(), y[te]
            single = {}
            for c in top:
                orig = Xte[c].values.copy()
                ds = []
                for _ in range(args.repeats):
                    Xte[c] = rng.permutation(orig)
                    ds.append(mae_pts(yte, m.predict(Xte)) - b)
                Xte[c] = orig
                single[c] = np.mean(ds)
            for a, c in pairs:
                oa, oc = Xte[a].values.copy(), Xte[c].values.copy()
                ds = []
                for _ in range(args.repeats):
                    Xte[a], Xte[c] = rng.permutation(oa), rng.permutation(oc)
                    ds.append(mae_pts(yte, m.predict(Xte)) - b)
                Xte[a], Xte[c] = oa, oc
                inter[(a, c)].append(np.mean(ds) - single[a] - single[c])
    irows = [{"feature_a": a, "feature_b": c, "interaction_pts": np.mean(v), "se": se(v)} for (a, c), v in inter.items()]
    idf = pd.DataFrame(irows).sort_values("interaction_pts", ascending=False) if irows else pd.DataFrame()
    idf.to_csv(os.path.join(args.out, "interactions.csv"), index=False)

    # ---- step 6: leakage control
    leak = None
    if not args.no_leak_check:
        print("[leak check] same CV with soc_in / soc_out / dSOC added (these must NOT be model inputs) ...")
        Xl = Xk.copy()
        for c in ["soc_in", "soc_out", "dSOC"]:
            Xl[c] = df[c].astype(float).values
        with_soc = cv_mae(Xl, y, splits, list(Xl.columns), args)
        leak = (with_soc.mean(), base_mae.mean())

    # ---- selected-set validation
    sel_mae = cv_mae(Xk, y, splits, selected, args)

    # ---- report
    pd.set_option("display.width", 200)
    print("\n" + "=" * 92)
    print("FEATURE REPORT  (delta = increase of held-out MAE in SOH points when the feature is destroyed/removed)")
    print("=" * 92)
    show = rep[rep["rank"].notna()][["rank", "feature", "group", "perm_delta", "perm_se", "drop_delta", "status"]].copy()
    for c in ["perm_delta", "perm_se", "drop_delta"]:
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
    show["status"] = show.status.str.slice(0, 8)
    print(show.to_string(index=False))
    print("\nGROUP ABLATION (remove a whole group):")
    print(gdf.assign(delta_mae_pts=gdf.delta_mae_pts.map("{:+.3f}".format), se=gdf.se.map("{:.3f}".format)).to_string(index=False))
    if len(idf):
        print("\nTOP INTERACTIONS (positive = the pair matters more together than the sum of the two):")
        print(idf.head(8).assign(interaction_pts=lambda d: d.interaction_pts.map("{:+.3f}".format),
                                 se=lambda d: d.se.map("{:.3f}".format)).to_string(index=False))
    print(f"\nSELECTED ({len(selected)}): {selected}")
    print(f"CV MAE  all {len(kept)} features {base_mae.mean():.3f} | selected {sel_mae.mean():.3f} +- {se(sel_mae):.3f} | "
          f"constant {med_mae:.2f} | expected oracle floor ~ {0.8*sigma_round:.2f}")
    if leak:
        print(f"LEAK CHECK: adding soc_in/soc_out/dSOC changes CV MAE from {leak[1]:.3f} to {leak[0]:.3f} "
              f"({leak[1]-leak[0]:+.3f} pts on the RAW label; a large drop = the denominator carries the label)")
    json.dump({"selected": selected, "k": k_sel, "cv_mae_selected": float(sel_mae.mean()),
               "cv_mae_all": float(base_mae.mean()), "groups": GROUPS, "forbidden": FORBIDDEN,
               "dropped_redundant": {c: r[0] for c, r in dropped.items()},
               "settings": {k: v for k, v in vars(args).items()}},
              open(os.path.join(args.out, "selected_features.json"), "w"), indent=1)
    print(f"\nsaved to {args.out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()