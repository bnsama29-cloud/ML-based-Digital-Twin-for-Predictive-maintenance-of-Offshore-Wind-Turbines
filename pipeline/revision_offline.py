"""Revision analyses from stored scores (no retraining), for the Renewable Energy submission.

1. LOFO validation of the regime-aware pipeline: score variant, alarm rule, threshold quantile
   q and regime boundaries are chosen on two farms and applied unchanged to the third.
2. Ablation of the three post-processing steps (condition normalisation, 6 h median,
   per-regime thresholds), at the fixed defaults and under LOFO.
3. Regime-boundary sensitivity (low 5/10/15/20 %, high 85/90/95 % of P_rated).
4. Detection / false-alarm trade-off over q, with alarm episodes per turbine-year; the authors'
   detector (EFD) by scaling its own adaptive threshold.
5. Response-delay sensitivity of lead time and energy at risk (full-load hours).
6. Conventional alarm rules on the same scores: EWMA, CUSUM, median + 3 MAD.
7. Turbine-cluster bootstrap (needs --turbines, from pipeline/turbine_map.py; without it
   only farm A turbines are known and B/C datasets are treated as their own clusters).

Every grid value below was fixed before this analysis was run.

    python pipeline/revision_offline.py --inputs J1/benchmark J2/benchmark J3/benchmark \
        J4/benchmark --efd J5a/benchmark J5b/benchmark [--turbines turbine_map.csv] \
        --out results/journal/revision
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtpm_lib as L  # noqa: E402
from merge_results import load_raw  # noqa: E402

LOWS = (0.05, 0.10, 0.15, 0.20)
HIGHS = (0.85, 0.90, 0.95)
QS = (0.95, 0.975, 0.99, 0.995, 0.999)
VARS = ("raw", "smooth", "cn", "cn_smooth")
DEFAULT = dict(q=0.99, lo=0.10, hi=0.90)
MIN_CAL = 200
DETS = {"pca": ["pca"], "mahal": ["mahal"], "ae": ["ae_s0", "ae_s1", "ae_s2"]}
BASELINE_DETS = {**DETS, "lstm": ["lstm_s0", "lstm_s1", "lstm_s2"], "thermal": ["thermal"]}
EFD_SCALES = (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)
DELAYS_H = (0, 6, 24, 48, 168)
STEPS = L.ALARM_STEPS


def regime(power, p_rated, lo, hi):
    f = np.asarray(power, float) / max(float(p_rated), 1e-9)
    return np.where(f < lo, 0, np.where(f >= hi, 2, 1))


def episodes(pred, normal):
    """Alarm episodes: upward crossings of the criticality counter through STEPS."""
    on = L.criticality(pred, normal) >= STEPS
    return int((on[1:] & ~on[:-1]).sum() + (on[0] if len(on) else 0))


def event_row(meta, d, pred, **cfg):
    r = L.care_event(pred, d["eval_normal"], d["in_window"], meta["label"])
    out = dict(event_id=meta["event_id"], farm=meta["farm"], label=meta["label"],
               detected=r["detected"], coverage=r["coverage"], accuracy=r["accuracy"],
               earliness=r["earliness"], lead_h=r["lead_h"], **cfg)
    if meta["label"] == "normal":
        out["episodes"] = episodes(pred, d["eval_normal"].astype(bool))
        out["years"] = len(pred) / 6 / 24 / 365.25
    return out


# ----------------------------------------------------------------------- 1. grid of rules

def grid_events(raw):
    rows = []
    for meta, d in raw:
        pw, cpw = d["op"][:, 1], d["op@cal"][:, 1]
        regs = {(lo, hi): (regime(pw, meta["p_rated"], lo, hi), regime(cpw, meta["p_rated"], lo, hi))
                for lo in LOWS for hi in HIGHS}
        for det, bases in DETS.items():
            for seed, base in enumerate(bases):
                for var in VARS:
                    key = f"{base}|{var}"
                    if key not in d:
                        continue
                    s, c = d[key], d[key + "@cal"]
                    for q in QS:
                        g = np.quantile(c, q)
                        rows.append(event_row(meta, d, s > g, det=det, seed=seed, variant=var,
                                              rule="global", q=q, lo=np.nan, hi=np.nan))
                        for (lo, hi), (reg, creg) in regs.items():
                            t = np.full(3, g)
                            for k in range(3):
                                if (creg == k).sum() >= MIN_CAL:
                                    t[k] = np.quantile(c[creg == k], q)
                            rows.append(event_row(meta, d, s > t[reg], det=det, seed=seed,
                                                  variant=var, rule="regime_thr", q=q, lo=lo,
                                                  hi=hi))
    return pd.DataFrame(rows)


CFG = ["variant", "rule", "q", "lo", "hi"]


def care_table(ev, by):
    """CARE per group (mean over seeds), vectorised version of wtpm_lib.care_score."""
    e = ev.assign(an=ev.label.eq("anomaly"), hit=ev.detected.astype(bool))
    e["tp"], e["fp"] = e.an & e.hit, ~e.an & e.hit
    e["cov_a"] = e.coverage.where(e.an)
    e["acc_n"] = e.accuracy.where(~e.an)
    e["ear_a"] = e.earliness.where(e.an)
    keys = [*by, "seed"]
    agg = e.groupby(keys, dropna=False).agg(tp=("tp", "sum"), fp=("fp", "sum"), n_an=("an", "sum"),
                                            cov=("cov_a", "mean"), acc=("acc_n", "mean"),
                                            ear=("ear_a", "mean")).reset_index()
    fn = agg.n_an - agg.tp
    b2 = L.BETA ** 2
    den = (1 + b2) * agg.tp + b2 * fn + agg.fp
    rel = np.where((den > 0) & (agg.tp > 0), (1 + b2) * agg.tp / den.clip(lower=1e-12), 0.0)
    care = (agg["cov"] + agg.ear + rel + 2 * agg.acc) / 5
    care = np.where(agg.tp + agg.fp == 0, 0.0, np.where(agg.acc <= 0.5, agg.acc, care))
    agg["care"], agg["reliability"] = care, rel
    out = agg.groupby(by, dropna=False).agg(care=("care", "mean"), care_sd=("care", "std"),
                                            detected=("tp", "mean"), false_alarms=("fp", "mean"),
                                            seeds=("seed", "nunique")).reset_index()
    return out


def is_default(df):
    return (df.q == DEFAULT["q"]) & ((df.rule == "global")
                                     | ((df.lo == DEFAULT["lo"]) & (df.hi == DEFAULT["hi"])))


# ---------------------------------------------------------------------- 2. LOFO selection

def lofo(ev, family):
    """For each detector and held-out farm, choose the configuration in `family` with the best
    CARE on the other two farms; return the held-out events of the chosen configurations."""
    picks, held = [], []
    for det, g in ev.groupby("det"):
        g = family(g)
        for f in sorted(g.farm.unique()):
            t = care_table(g[g.farm != f], ["det", *CFG])
            t["default"] = is_default(t)
            t = t.sort_values(["care", "default"], ascending=[False, False], kind="stable")
            best = t.iloc[0]
            sel = g[g.farm == f]
            for c in CFG:
                sel = sel[sel[c].isna()] if pd.isna(best[c]) else sel[sel[c] == best[c]]
            picks.append(dict(det=det, held_out=f, train_care=best.care,
                              **{c: best[c] for c in CFG}))
            held.append(sel)
    return pd.DataFrame(picks), pd.concat(held)


FAMILIES = {
    "lofo_full": lambda g: g,
    "lofo_global_only": lambda g: g[g.rule == "global"],
    "lofo_q_only_regime_cn_smooth": lambda g: g[(g.variant == "cn_smooth") & (g.rule == "regime_thr")
                                                & (g.lo == 0.10) & (g.hi == 0.90)],
    "lofo_q_only_global_raw": lambda g: g[(g.variant == "raw") & (g.rule == "global")],
}
FIXED = {
    "fixed_global_raw": dict(variant="raw", rule="global"),
    "fixed_global_cn_smooth": dict(variant="cn_smooth", rule="global"),
    "fixed_regime_cn_smooth": dict(variant="cn_smooth", rule="regime_thr"),
}


def fixed(ev, variant, rule):
    e = ev[(ev.variant == variant) & (ev.rule == rule) & (ev.q == DEFAULT["q"])]
    if rule == "regime_thr":
        e = e[(e.lo == DEFAULT["lo"]) & (e.hi == DEFAULT["hi"])]
    return e


# ------------------------------------------------------------------- 7. cluster bootstrap

def turbine_ids(raw, path):
    m = {}
    if path and os.path.exists(path):
        t = pd.read_csv(path)
        m = {(r.farm, int(r.event_id)): f"{r.farm}-{r.asset}" for r in t.itertuples()}
    out = {}
    for meta, _ in raw:
        k = (meta["farm"], meta["event_id"])
        if k in m:
            out[k] = m[k]
        elif "asset" in meta:
            out[k] = f"{meta['farm']}-{meta['asset']}"
        else:
            out[k] = f"{meta['farm']}-event{meta['event_id']}"
    return out


def _care_fast(an, det, cov, acc, ear):
    tp, fp = (an & det).sum(), (~an & det).sum()
    fn = an.sum() - tp
    b2 = L.BETA ** 2
    den = (1 + b2) * tp + b2 * fn + fp
    rel = (1 + b2) * tp / den if den > 0 and tp > 0 else 0.0
    a = acc[~an].mean()
    if tp + fp == 0:
        return 0.0, tp, fp
    if a <= 0.5:
        return a, tp, fp
    return (cov[an].mean() + ear[an].mean() + rel + 2 * a) / 5, tp, fp


def cluster_bootstrap(sets, clusters, n_boot, seed=0, pairs=()):
    """sets: name -> event frame (one row per dataset and seed). Turbines are resampled with
    replacement within each farm; all datasets of a drawn turbine enter together."""
    rng = np.random.default_rng(seed)
    cl = pd.Series(clusters)
    farms = {f: sorted({c for (ff, _), c in clusters.items() if ff == f}) for f in "ABC"}
    members = {}
    for (f, e), c in clusters.items():
        members.setdefault(c, []).append((f, e))
    arrays = {}
    for name, ev in sets.items():
        per_seed = {}
        for s, g in ev.groupby("seed"):
            g = g.set_index(["farm", "event_id"])
            per_seed[s] = g
        arrays[name] = per_seed
    full, draws = {}, {n: [] for n in sets}
    for b in range(n_boot + 1):
        if b == 0:
            pick = [c for f in "ABC" for c in farms[f]]
        else:
            pick = [c for f in "ABC" for c in rng.choice(farms[f], len(farms[f]))]
        idx = [k for c in pick for k in members[c]]
        for name, per_seed in arrays.items():
            vals = []
            for g in per_seed.values():
                x = g.reindex(idx).dropna(subset=["label"])
                an = x.label.eq("anomaly").to_numpy()
                v = _care_fast(an, x.detected.astype(bool).to_numpy(), x.coverage.to_numpy(),
                               x.accuracy.to_numpy(), x.earliness.to_numpy())
                lead = x.lead_h[an & x.detected.astype(bool).to_numpy()]
                vals.append((v[0], v[1], v[2], lead.median() if len(lead) else np.nan))
            v = np.nanmean(np.array(vals, float), axis=0)
            if b == 0:
                full[name] = v
            else:
                draws[name].append(v)
    out = []
    for name in sets:
        d = np.array(draws[name])
        for i, stat in enumerate(("care", "detected", "false_alarms", "median_lead_h")):
            lo, hi = np.nanpercentile(d[:, i], [2.5, 97.5])
            out.append(dict(set=name, stat=stat, value=full[name][i], ci_lo=lo, ci_hi=hi))
    for a, b in pairs:
        diff = np.array(draws[a])[:, 0] - np.array(draws[b])[:, 0]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        out.append(dict(set=f"{a} - {b}", stat="care_diff", value=full[a][0] - full[b][0],
                        ci_lo=lo, ci_hi=hi, p_le_0=float((diff <= 0).mean())))
    n_cl = {f: len(farms[f]) for f in "ABC"}
    return pd.DataFrame(out), n_cl


# ------------------------------------------------------- 4. trade-off of the authors' EFD

def efd_events(efd_raw):
    rows = []
    for meta, d in efd_raw:
        f = meta["farm"]
        for k, thr in meta["thresholds"].items():
            base = k.split("|")[0]
            if not base.startswith(f"efd{f}_"):
                continue
            seed = int(base.split("_s")[-1])
            for sc in EFD_SCALES:
                rows.append(event_row(meta, d, d[k] > sc * thr, det="efd_own", seed=seed,
                                      variant="raw", rule="efd_adaptive", q=sc, lo=np.nan,
                                      hi=np.nan))
    return pd.DataFrame(rows)


def tradeoff(ev):
    t = care_table(ev, ["det", "variant", "rule", "q"])
    n = ev[ev.label == "normal"].groupby(["det", "variant", "rule", "q", "seed"]).agg(
        ep=("episodes", "sum"), yr=("years", "sum")).reset_index()
    n = n.groupby(["det", "variant", "rule", "q"]).agg(episodes=("ep", "mean"),
                                                      turbine_years=("yr", "mean")).reset_index()
    t = t.merge(n, on=["det", "variant", "rule", "q"])
    t["episodes_per_turbine_year"] = t.episodes / t.turbine_years
    return t


# ------------------------------------------------------ 5. response delay and energy

def delay_rows(raw, efd_raw, sets):
    """For every detected fault: lead time and energy produced (full-load hours) from first
    alarm + delay to the end of the window, i.e. what an action after the delay could protect."""
    by = {(m["farm"], m["event_id"]): (m, d) for m, d in raw}
    efd = {(m["farm"], m["event_id"]): (m, d) for m, d in efd_raw}
    rows = []
    for name, (det, bases, var, rule) in sets.items():
        for key, (meta, d) in by.items():
            if meta["label"] != "anomaly":
                continue
            pw, p_r = d["op"][:, 1], meta["p_rated"]
            for seed, base in enumerate(bases):
                if det == "efd_own":
                    if key not in efd:
                        continue
                    em, ed = efd[key]
                    k = f"efd{meta['farm']}_s{seed + 1}|raw"
                    pred_e = ed[k] > em["thresholds"][k]
                    pos = np.searchsorted(d["ids"], ed["ids"])
                    ok = (pos < len(d["ids"])) & (d["ids"][np.clip(pos, 0, len(d["ids"]) - 1)] == ed["ids"])
                    pred = np.zeros(len(d["ids"]), bool)
                    pred[pos[ok]] = pred_e[ok]
                    nm, inw = d["eval_normal"].astype(bool), d["in_window"].astype(bool)
                else:
                    k = f"{base}|{var}"
                    if k not in d:
                        continue
                    s, c = d[k], d[k + "@cal"]
                    g = np.quantile(c, DEFAULT["q"])
                    if rule == "regime_thr":
                        reg = regime(pw, p_r, DEFAULT["lo"], DEFAULT["hi"])
                        creg = regime(d["op@cal"][:, 1], p_r, DEFAULT["lo"], DEFAULT["hi"])
                        t = np.full(3, g)
                        for r in range(3):
                            if (creg == r).sum() >= MIN_CAL:
                                t[r] = np.quantile(c[creg == r], DEFAULT["q"])
                        pred = s > t[reg]
                    else:
                        pred = s > g
                    nm, inw = d["eval_normal"].astype(bool), d["in_window"].astype(bool)
                win = np.flatnonzero(inw)
                stop = win[-1] + 1
                crit = L.criticality(pred[:stop], nm[:stop])
                first = np.flatnonzero(crit >= STEPS)
                cats = L.EVENT_SUBSYSTEMS.get(meta["event_id"]) or ["UNSPECIFIED"]
                row = dict(set=name, det=det, seed=seed, farm=meta["farm"],
                           event_id=meta["event_id"], category="|".join(cats),
                           detected=bool(len(first)))
                if len(first):
                    f0 = first[0]
                    row["lead_h"] = (stop - 1 - f0) / 6.0
                    for dh in DELAYS_H:
                        a = min(f0 + int(dh * 6), stop)
                        row[f"actionable_{dh}h"] = (stop - 1 - f0) / 6.0 >= dh
                        row[f"energy_flh_after_{dh}h"] = float(
                            np.clip(pw[a:stop] / p_r, 0, None).sum() / 6.0)
                rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- 6. alarm-rule baselines

def baseline_events(raw):
    rows = []
    for meta, d in raw:
        for det, bases in BASELINE_DETS.items():
            for seed, base in enumerate(bases):
                for var in ("raw", "cn", "cn_smooth"):
                    key = f"{base}|{var}"
                    if key not in d:
                        continue
                    s, c = d[key], d[key + "@cal"]
                    med = np.median(c)
                    mad = 1.4826 * np.median(np.abs(c - med))
                    rows.append(event_row(meta, d, s > med + 3 * mad, det=det, seed=seed,
                                          variant=var, rule="median_3mad", q=np.nan, lo=np.nan,
                                          hi=np.nan))
                    if var == "cn_smooth":
                        continue
                    e_s, e_c = L.ewma(s), L.ewma(c)
                    rows.append(event_row(meta, d, e_s > np.quantile(e_c, DEFAULT["q"]), det=det,
                                          seed=seed, variant=var, rule="ewma", q=np.nan,
                                          lo=np.nan, hi=np.nan))
                    m_, sd = L.robust_scale(c)
                    cu_s, cu_c = L.cusum(s, m_, sd), L.cusum(c, m_, sd)
                    rows.append(event_row(meta, d, cu_s > np.quantile(cu_c, DEFAULT["q"]),
                                          det=det, seed=seed, variant=var, rule="cusum",
                                          q=np.nan, lo=np.nan, hi=np.nan))
                for var in ("raw", "cn_smooth"):
                    key = f"{base}|{var}"
                    if key in d and key in meta["thresholds"]:
                        rows.append(event_row(meta, d, d[key] > meta["thresholds"][key], det=det,
                                              seed=seed, variant=var, rule="global", q=0.99,
                                              lo=np.nan, hi=np.nan))
        for base in ("three_sigma", "iforest_s0", "iforest_s1", "iforest_s2"):
            key = f"{base}|raw"
            if key in d:
                det, seed = L.split_key(base)
                rows.append(event_row(meta, d, d[key] > meta["thresholds"][key], det=det,
                                      seed=seed, variant="raw", rule="global", q=0.99,
                                      lo=np.nan, hi=np.nan))
    return pd.DataFrame(rows)


def label_bootstrap(a, b, n_boot=2000, seed=0):
    """Paired, label-stratified bootstrap over datasets of CARE(a) - CARE(b)."""
    rng = np.random.default_rng(seed)
    ids = {lab: a[a.label == lab][["farm", "event_id"]].drop_duplicates().to_numpy()
           for lab in ("anomaly", "normal")}
    def score(ev, pick):
        vals = []
        for _, g in ev.groupby("seed"):
            x = g.set_index(["farm", "event_id"]).reindex([tuple(p) for p in pick])
            an = x.label.eq("anomaly").to_numpy()
            vals.append(_care_fast(an, x.detected.astype(bool).to_numpy(), x.coverage.to_numpy(),
                                   x.accuracy.to_numpy(), x.earliness.to_numpy())[0])
        return np.mean(vals)
    full = np.r_[ids["anomaly"], ids["normal"]]
    diffs = []
    for _ in range(n_boot):
        pick = np.r_[ids["anomaly"][rng.integers(0, len(ids["anomaly"]), len(ids["anomaly"]))],
                     ids["normal"][rng.integers(0, len(ids["normal"]), len(ids["normal"]))]]
        diffs.append(score(a, pick) - score(b, pick))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return score(a, full) - score(b, full), lo, hi, float((np.array(diffs) <= 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--efd", nargs="+", required=True)
    ap.add_argument("--turbines")
    ap.add_argument("--out", default="results/journal/revision")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--cache", help="reuse/save the grid events here (parquet-free CSV)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = load_raw(a.inputs)
    efd_raw = load_raw(a.efd)
    W = lambda name, df: df.to_csv(os.path.join(a.out, name), index=False)

    if a.cache and os.path.exists(a.cache):
        ev = pd.read_csv(a.cache)
    else:
        ev = grid_events(raw)
        if a.cache:
            ev.to_csv(a.cache, index=False)
    print("grid events:", len(ev))

    # 1. LOFO
    summary, picks_all, held_sets = [], [], {}
    for name, fam in FAMILIES.items():
        picks, held = lofo(ev, fam)
        picks["family"] = name
        picks_all.append(picks)
        for det, h in held.groupby("det"):
            held_sets[(name, det)] = h
    for name, kw in FIXED.items():
        for det, g in ev.groupby("det"):
            held_sets[(name, det)] = fixed(g, **kw)
    for (name, det), h in held_sets.items():
        for farm in ["all", "A", "B", "C"]:
            x = h if farm == "all" else h[h.farm == farm]
            t = care_table(x.assign(k=0), ["k"]).iloc[0]
            summary.append(dict(setting=name, det=det, farm=farm, care=t.care, care_sd=t.care_sd,
                                detected=t.detected, false_alarms=t.false_alarms))
    W("lofo_picks.csv", pd.concat(picks_all))
    lofo_tab = pd.DataFrame(summary)
    W("lofo_care.csv", lofo_tab)
    print(lofo_tab[lofo_tab.farm == "all"].round(3).to_string(index=False))
    comps = []
    for det in DETS:
        for x, y in [("lofo_full", "fixed_global_raw"), ("lofo_full", "lofo_global_only"),
                     ("lofo_full", "fixed_regime_cn_smooth"),
                     ("lofo_q_only_regime_cn_smooth", "lofo_q_only_global_raw")]:
            dlt, lo, hi, p = label_bootstrap(held_sets[(x, det)], held_sets[(y, det)])
            comps.append(dict(det=det, a=x, b=y, diff=dlt, ci_lo=lo, ci_hi=hi, p_le_0=p))
    comps = pd.DataFrame(comps)
    W("lofo_bootstrap.csv", comps)
    print(comps.round(3).to_string(index=False))

    # 2. ablation at the defaults and with q / boundaries chosen by LOFO
    abl = []
    combos = {"A none": ("raw", "global"), "B smooth": ("smooth", "global"),
              "C cn": ("cn", "global"), "D cn+smooth": ("cn_smooth", "global"),
              "E regime": ("raw", "regime_thr"), "F smooth+regime": ("smooth", "regime_thr"),
              "G cn+regime": ("cn", "regime_thr"), "H all three": ("cn_smooth", "regime_thr")}
    for lab, (var, rule) in combos.items():
        for det, g in ev.groupby("det"):
            fx = fixed(g, var, rule)
            t = care_table(fx.assign(k=0), ["k"]).iloc[0]
            _, held = lofo(g, lambda gg: gg[(gg.variant == var) & (gg.rule == rule)])
            tl = care_table(held.assign(k=0), ["k"]).iloc[0]
            abl.append(dict(config=lab, det=det, variant=var, rule=rule, care_fixed=t.care,
                            detected_fixed=t.detected, fa_fixed=t.false_alarms, care_lofo=tl.care,
                            detected_lofo=tl.detected, fa_lofo=tl.false_alarms))
    abl = pd.DataFrame(abl)
    W("ablation.csv", abl)
    print(abl.round(3).to_string(index=False))

    # 3. boundaries
    b = ev[(ev.rule == "regime_thr") & (ev.q == DEFAULT["q"])]
    bt = care_table(b, ["det", "variant", "lo", "hi"])
    W("boundary_sensitivity.csv", bt)
    print(bt[bt.variant == "cn_smooth"].pivot_table(index=["det", "lo"], columns="hi",
                                                    values="care").round(3))

    # 4. trade-off
    efd_ev = efd_events(efd_raw)
    to = pd.concat([tradeoff(ev[(ev.rule == "global") | ((ev.lo == DEFAULT["lo"]) & (ev.hi == DEFAULT["hi"]))]
                             [lambda x: x.variant.isin(["raw", "cn_smooth"])]),
                    tradeoff(efd_ev)])
    W("tradeoff.csv", to)
    print(to.round(3).to_string(index=False))

    # 5. response delay and energy
    sets = {"pca regime": ("pca", ["pca"], "cn_smooth", "regime_thr"),
            "mahal regime": ("mahal", ["mahal"], "cn_smooth", "regime_thr"),
            "ae regime": ("ae", DETS["ae"], "cn_smooth", "regime_thr"),
            "pca global raw": ("pca", ["pca"], "raw", "global"),
            "efd own-farm": ("efd_own", ["s1", "s2", "s3"], "raw", "efd")}
    dr = delay_rows(raw, efd_raw, sets)
    W("delay_events.csv", dr)
    agg = []
    for (name, farm), g in [*((k, v) for k, v in dr.groupby(["set", "farm"])),
                            *(((k, "all"), v) for k, v in dr.groupby("set"))]:
        nseed = g.seed.nunique()
        det = g[g.detected.astype(bool)]
        r = dict(set=name, farm=farm, faults=g.event_id.nunique(), detected=len(det) / nseed)
        for dh in DELAYS_H:
            r[f"actionable_{dh}h"] = int((det.lead_h >= dh).sum()) / nseed
            e = det[f"energy_flh_after_{dh}h"]
            r[f"median_flh_after_{dh}h"] = e.median()
            r[f"total_flh_after_{dh}h"] = e.sum() / nseed
        e0 = det["energy_flh_after_0h"]
        r["flh_q25"], r["flh_q75"] = e0.quantile(0.25), e0.quantile(0.75)
        r["flh_min"], r["flh_max"] = e0.min(), e0.max()
        agg.append(r)
    agg = pd.DataFrame(agg)
    W("delay_summary.csv", agg)
    print(agg.round(1).to_string(index=False))
    cat = dr.assign(category=dr.category.str.split("|")).explode("category")
    ct = []
    for (name, c), g in cat.groupby(["set", "category"]):
        nseed = g.seed.nunique()
        det = g[g.detected.astype(bool)]
        ct.append(dict(set=name, category=c, faults=g.event_id.nunique(),
                       detected=len(det) / nseed, median_lead_h=det.lead_h.median(),
                       median_flh_after_0h=det.energy_flh_after_0h.median()))
    W("delay_by_category.csv", pd.DataFrame(ct))

    # 6. baselines
    be = baseline_events(raw)
    bt = care_table(be, ["det", "variant", "rule"])
    W("baselines.csv", bt)
    print(bt.round(3).to_string(index=False))

    # 7. cluster bootstrap
    clusters = turbine_ids(raw, a.turbines)
    cb_sets = {f"{det} {n}": held_sets[(n, det)] for det in DETS
               for n in ("fixed_global_cn_smooth", "fixed_regime_cn_smooth", "lofo_full",
                         "lofo_global_only", "fixed_global_raw")}
    efd_fixed = efd_ev[efd_ev.q == 1.0]
    cb_sets["efd own-farm"] = efd_fixed
    pairs = [(f"{d} fixed_regime_cn_smooth", f"{d} fixed_global_cn_smooth") for d in DETS]
    pairs += [(f"{d} lofo_full", f"{d} fixed_global_raw") for d in DETS]
    pairs += [(f"{d} lofo_full", f"{d} lofo_global_only") for d in DETS]
    pairs += [(f"{d} lofo_full", "efd own-farm") for d in DETS]
    pairs += [("pca fixed_regime_cn_smooth", "efd own-farm"),
              ("mahal fixed_regime_cn_smooth", "efd own-farm")]
    cb, n_cl = cluster_bootstrap(cb_sets, clusters, a.n_boot, pairs=pairs)
    cb["turbine_map"] = "full" if a.turbines and os.path.exists(a.turbines) else "farm A only"
    cb["clusters"] = str(n_cl)
    W("cluster_bootstrap.csv", cb)
    print(n_cl)
    print(cb.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
