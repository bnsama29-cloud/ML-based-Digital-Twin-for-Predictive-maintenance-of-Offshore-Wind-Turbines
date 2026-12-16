"""Analyses on stored scores, no training: score fusion and leave-one-turbine-out tuning.

    python pipeline/offline_extra.py --inputs A/results_v3/benchmark B/results_v3_lstm/benchmark \
        H/results_v8/benchmark [K/results_v10/benchmark] --out results/journal

Inputs are the unzipped *_scores.zip folders of run A (AE, PCA, ...), run B (LSTM AE), run H
(Mahalanobis, turbine ids) and, if available, run K (Transformer AE).

Fixed before any of these results was seen:
- fusion: AE + PCA + LSTM AE + Mahalanobis, the mean of their ranks in the calibration slice C_b;
  threshold at the same 99th percentile as every single detector. No labels are used.
- leave-one-turbine-out: threshold quantile and alarm counter are chosen by CARE on all other
  turbines of all farms, then applied to the held-out turbine (the split of Haneef et al. 2026).
- every score is reported with both earliness weights (see efd_tables.py).
"""
import argparse
import os

import numpy as np
import pandas as pd

import merge_results as M
import wtpm_lib as L
from efd_tables import FLATS

FUSED = ("ae", "pca", "lstm", "mahal")
METHODS = ("ae", "cae", "pca", "lstm", "iforest", "mahal", "transformer", "fused")
VARIANTS = ("raw", "smooth", "cn_smooth")
PAIRS = [("fused", m) for m in FUSED] + [("mahal", "ae"), ("transformer", "ae")]


def add_fusion(raw, parts=FUSED, seeds=(0, 1, 2)):
    """Adds 'fused_s<seed>|<variant>' to every dataset that has all parts. Detectors without
    seeds (PCA, Mahalanobis) enter every seed unchanged."""
    n = 0
    for meta, data in raw:
        for var in VARIANTS:
            for seed in seeds:
                keys = [next((k for k in (f"{p}_s{seed}|{var}", f"{p}|{var}") if k in data), None)
                        for p in parts]
                if None in keys:
                    continue
                test, cal = L.fuse_scores([(data[k], data[k + "@cal"]) for k in keys])
                key = f"fused_s{seed}|{var}"
                data[key], data[key + "@cal"] = test, cal
                meta["thresholds"][key] = float(np.quantile(cal, L.THRESHOLD_Q))
                n += 1
    return n


def grid_events(raw, key, flat):
    """Per-event rows of one score for every (quantile, counter) and for the fixed setting."""
    rows = []
    for meta, data in raw:
        if key not in data:
            continue
        for q in (None, *L.TUNE_Q):
            thr = meta["thresholds"][key] if q is None else np.quantile(data[key + "@cal"], q)
            pred = data[key] > thr
            for st in ((L.ALARM_STEPS,) if q is None else L.TUNE_STEPS):
                r = L.care_event(pred, data["eval_normal"], data["in_window"], meta["label"],
                                 steps=st, flat=flat)
                rows.append(dict(event_id=meta["event_id"], farm=meta["farm"],
                                 turbine=f"{meta['farm']}-{meta.get('asset', '?')}",
                                 q=0.0 if q is None else q, steps=st, **r))
    return pd.DataFrame(rows)


def loto_select(g):
    """Rows of every turbine under the setting that is best on all other turbines."""
    tuned, out = g[g.q > 0], []
    for t in sorted(tuned.turbine.unique()):
        rest = tuned[tuned.turbine != t]
        score = {k: L.care_score(x)["care"] for k, x in rest.groupby(["q", "steps"])}
        q, st = max(score, key=score.get)
        out.append(tuned[(tuned.turbine == t) & (tuned.q == q) & (tuned.steps == st)])
    return pd.concat(out)


def tables(raw):
    care, fixed = [], {}
    have_turbines = all("asset" in m for m, _ in raw)
    for method in METHODS:
        for var in VARIANTS:
            keys = M.keys_of(raw, method, var)
            for name, flat in FLATS.items() if keys else ():
                res = {"fixed": [], "leave-one-turbine-out": []}
                for k in keys:
                    g = grid_events(raw, k, flat)
                    res["fixed"].append(g[g.q == 0])
                    if have_turbines:
                        res["leave-one-turbine-out"].append(loto_select(g))
                fixed[method, var, name] = res["fixed"]
                for tuning, evs in res.items():
                    if evs:
                        c = pd.DataFrame([L.care_score(e) for e in evs])
                        care.append(dict(method=method, variant=var, earliness_weight=name,
                                         tuning=tuning, seeds=len(c), datasets=len(evs[0]),
                                         care=c["care"].mean(), care_sd=c["care"].std(),
                                         **{x: c[x].mean() for x in c.columns if x != "care"}))
    return pd.DataFrame(care), fixed


def bootstrap(fixed, n_boot=1000, seed=0):
    """Paired bootstrap over datasets, faults and normal periods resampled separately."""
    rows, rng = [], np.random.default_rng(seed)
    for a, b in PAIRS:
        for var in VARIANTS:
            for name in FLATS:
                ra, rb = fixed.get((a, var, name)), fixed.get((b, var, name))
                if not ra or not rb:
                    continue
                ra, rb = ([x.set_index(["farm", "event_id"]) for x in r] for r in (ra, rb))
                ids = ra[0].index.intersection(rb[0].index).sort_values()
                lab = ra[0].loc[ids, "label"].to_numpy()
                an, no = ids[lab == "anomaly"], ids[lab == "normal"]

                def diff(i):
                    return (np.mean([L.care_score(r.loc[i])["care"] for r in ra])
                            - np.mean([L.care_score(r.loc[i])["care"] for r in rb]))
                d = [diff(an[rng.integers(0, len(an), len(an))].append(
                     no[rng.integers(0, len(no), len(no))])) for _ in range(n_boot)]
                rows.append(dict(a=a, b=b, variant=var, earliness_weight=name, datasets=len(ids),
                                 diff=diff(ids), ci_lo=np.percentile(d, 2.5),
                                 ci_hi=np.percentile(d, 97.5)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="results/journal")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = M.load_raw(a.inputs)
    print(f"{len(raw)} datasets, {add_fusion(raw)} fused scores")
    care, fixed = tables(raw)
    care.to_csv(os.path.join(a.out, "offline_care.csv"), index=False)
    print(care.round(3).to_string(index=False))
    b = bootstrap(fixed, a.n_boot)
    b.to_csv(os.path.join(a.out, "offline_bootstrap.csv"), index=False)
    print("\n== paired bootstrap ==\n" + b.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
