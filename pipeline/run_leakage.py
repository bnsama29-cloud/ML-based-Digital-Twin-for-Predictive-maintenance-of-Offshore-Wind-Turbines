"""Leakage ablation (revision run J9): how much do common shortcuts change CARE on this data?

Same detectors (PCA, Mahalanobis), same raw score, same alarm rule (global threshold at the
0.99 quantile of the calibration rows, criticality counter at 72) in every protocol; only the
choice of rows changes.

time            the paper's protocol: chronological F | V | C_a | C_b inside the training year,
                every statistic fitted on F.
random_train    the eligible training-year rows are shuffled before the split, so calibration
                rows are interleaved with (and 10 min away from) fit rows. No test row is seen.
global_scaling  chronological split, but the column medians, means and standard deviations
                are computed on the whole file, prediction window included.
random_all      the usual random split: normal-status rows of the whole file (training year and
                prediction window) are shuffled and split 75 / 10 / 7.5 / 7.5, so rows from the
                days before a fault can enter training. Evaluation is on the full prediction
                window, as in every other protocol.

Writes per-dataset events (leakage_events.csv) and the CARE table (leakage_care.csv).
About 25 min on Kaggle CPU for all 95 datasets.

    python pipeline/run_leakage.py --data-dir /kaggle/input --out /kaggle/working/leakage
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtpm_lib as L  # noqa: E402

PROTOCOLS = ("time", "random_train", "global_scaling", "random_all")
Q = L.THRESHOLD_Q


def prepare_protocol(df, features, farm, protocol, seed=0, max_missing=0.30):
    """wtpm_lib.prepare with one rule changed per protocol (see module docstring)."""
    normal = df["status_type_id"].isin(L.NORMAL_STATUS).to_numpy()
    train = (df["train_test"] == "train").to_numpy()
    candidate = train & normal
    op_cols = L.OPERATING[farm]
    wind = pd.to_numeric(df.get(op_cols["wind"]), errors="coerce").to_numpy(float)
    power = pd.to_numeric(df.get(op_cols["power"]), errors="coerce").to_numpy(float)
    p99 = np.nanpercentile(power[candidate], 99)
    idle = (wind >= L.FILTER_WIND[0]) & (wind <= L.FILTER_WIND[1]) & \
           (power < L.FILTER_POWER_FRAC * p99)
    rng = np.random.default_rng(seed)
    if protocol == "random_all":
        pool = np.flatnonzero(normal & ~idle)
    else:
        pool = np.flatnonzero(candidate & ~idle)
    if protocol in ("random_train", "random_all"):
        pool = rng.permutation(pool)
    fit_idx, val_idx, cal_idx = L.split_training_rows(pool, "journal")
    cal_b = cal_idx[len(cal_idx) // 2:]

    cols = [c for c in df.columns if c not in L.META_COLS]
    skip = L._flag(features, "is_angle") | L._flag(features, "is_counter")
    cols = [c for c in cols if L.base_sensor(c) not in skip]
    raw = df[cols].apply(pd.to_numeric, errors="coerce")
    stat_rows = np.arange(len(df)) if protocol == "global_scaling" else np.sort(fit_idx)
    miss = raw.iloc[stat_rows].isna().mean()
    cols = [c for c in cols if miss[c] <= max_missing]
    raw = raw[cols].ffill(limit=6)
    raw = raw.fillna(raw.iloc[stat_rows].median())
    mu, sd = raw.iloc[stat_rows].mean(), raw.iloc[stat_rows].std()
    cols = [c for c in cols if sd[c] > 1e-8]
    X = ((raw[cols] - mu[cols]) / sd[cols]).clip(-10, 10).to_numpy(np.float32)
    eval_normal = np.ones(len(df), bool) if farm == "A" else normal
    return X, np.sort(fit_idx), cal_b, ~train, eval_normal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="leakage")
    ap.add_argument("--farms", default="ABC")
    ap.add_argument("--limit", type=int, default=0, help="datasets per farm (0 = all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, t0 = [], time.time()
    for farm in a.farms:
        info = L.load_event_info(a.data_dir, farm)
        feats = L.load_features(a.data_dir, farm)
        if a.limit:
            info = info.head(a.limit)
        for _, ev in info.iterrows():
            eid = int(ev["event_id"])
            df = L.load_dataset(eid, a.data_dir, farm)
            ids = df["id"].to_numpy()
            for protocol in PROTOCOLS:
                X, fit, cal_b, pm, ev_norm = prepare_protocol(df, feats, farm, protocol)
                in_window = (ids[pm] >= ev["event_start_id"]) & (ids[pm] <= ev["event_end_id"])
                for det, fn in (("pca", L.score_pca), ("mahal", L.score_mahalanobis)):
                    s = fn(X[fit], X)
                    thr = np.quantile(s[cal_b], Q)
                    r = L.care_event(s[pm] > thr, ev_norm[pm], in_window, ev["event_label"])
                    rows.append(dict(farm=farm, event_id=eid, protocol=protocol, det=det,
                                     threshold=thr, n_fit=len(fit),
                                     fit_rows_in_window=int(np.isin(fit, np.flatnonzero(pm)).sum()),
                                     **r))
            print(f"{farm} {eid:>3} {ev['event_label']:<7} done  {time.time() - t0:7.0f} s",
                  flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "leakage_events.csv"), index=False)
    evs = pd.DataFrame(rows)
    tab = []
    for (protocol, det), g in evs.groupby(["protocol", "det"]):
        tab.append(dict(protocol=protocol, det=det, **L.care_score(g)))
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(a.out, "leakage_care.csv"), index=False)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
