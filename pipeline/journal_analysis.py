"""Journal analyses computed from stored scores, without retraining or the raw data:

1. operating regimes  - false and true flag rates, separability (AUC) and alarm onsets per
                         operating regime, for raw, smoothed, condition-normalised and both
2. lead time          - share of faults alarmed at least 24 / 72 / 168 / 336 h before the end
                         of the fault window, false alarms, energy at risk in full-load hours
3. work orders        - the health-index / time-to-threshold gate applied to every dataset
4. fault categories   - detection, lead time and attribution per plant area of the fault
5. attribution        - seed stability of the AE ranking; PCA and |z| baselines per category

    python pipeline/journal_analysis.py --inputs J1/benchmark J2/benchmark J3/benchmark \
        --out results/journal

Needs scores stored by the journal runs (they keep the operating conditions and time stamps
of every prediction row, see wtpm_lib.row_context). Regimes are defined per turbine from its
own power curve: load fraction p = P / P_rated with P_rated the 99th percentile of active power
on the fit rows; below LOW_LOAD is low load / near cut-in, above RATED_LOAD near-rated / rated
operation, partial load in between. No fixed wind-speed cut-offs, so the farms' different
turbines are treated alike.

Energy at risk is the energy the turbine actually produced between the first alarm and the
end of the fault window, in full-load hours (energy / P_rated). It is a potential exposure,
not an energy saving: the data hold no maintenance outcome or counterfactual.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtpm_lib as L  # noqa: E402
from merge_results import load_raw  # noqa: E402

LOW_LOAD, RATED_LOAD = 0.10, 0.90            # fixed before the journal runs
REGIMES = ("low load / cut-in", "partial load", "near rated / rated")
LEAD_REQUIREMENTS = (24, 72, 168, 336)         # hours
GATES = (72, 168, 336)                         # work-order gates on time to threshold (h)
VARIANTS = ("raw", "smooth", "cn", "cn_smooth")
FAULT_FREE = "UNSPECIFIED"


def regime_of(power: np.ndarray, p_rated: float) -> np.ndarray:
    """0 / 1 / 2 = low load, partial load, near rated (see module docstring)."""
    frac = np.asarray(power, float) / max(float(p_rated), 1e-9)
    return np.where(frac < LOW_LOAD, 0, np.where(frac >= RATED_LOAD, 2, 1))


def score_keys(raw, methods=None):
    keys = sorted({k for _, d in raw for k in d
                   if "|" in k and "@" not in k and ":" not in k})
    if methods:
        keys = [k for k in keys if L.split_key(k.split("|")[0])[0] in methods]
    return [k for k in keys if k.split("|")[1] in VARIANTS]


def _stop(in_window):
    win = np.flatnonzero(in_window)
    return (win[-1] + 1 if len(win) else len(in_window)), win


# --------------------------------------------------------------------- 1. regimes

def regime_rows(raw, keys):
    """One row per dataset x key x regime with counts; aggregated by regime_table()."""
    rows, pooled = [], {}
    for meta, d in raw:
        if "op" not in d or "p_rated" not in meta:
            continue
        reg = regime_of(d["op"][:, 1], meta["p_rated"])
        nm, inw = d["eval_normal"].astype(bool), d["in_window"].astype(bool)
        is_fault = meta["label"] == "anomaly"
        stop, _ = _stop(inw)
        for key in keys:
            if key not in d:
                continue
            s, thr = d[key], meta["thresholds"][key]
            flag = s > thr
            u = L.cal_rank(s, d[key + "@cal"])
            crit = L.criticality(flag[:stop], nm[:stop])
            onset = np.flatnonzero(crit >= L.ALARM_STEPS)
            onset_reg = -1
            if len(onset):
                i = onset[0]
                onset_reg = int(np.bincount(reg[max(0, i - L.ALARM_STEPS + 1):i + 1],
                                            minlength=3).argmax())
            rows_of = (nm & inw) if is_fault else nm
            for r in range(3):
                m = rows_of & (reg == r)
                rows.append(dict(key=key, event_id=meta["event_id"], farm=meta["farm"],
                                 label=meta["label"], regime=r, n=int(m.sum()),
                                 flagged=int(flag[m].sum()), onset=int(onset_reg == r)))
                pooled.setdefault((key, meta["farm"], r, is_fault), []).append(u[m])
    return pd.DataFrame(rows), pooled


def regime_table(rows, pooled):
    from sklearn.metrics import roc_auc_score
    if rows.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows = rows.copy()
    rows["method"] = rows["key"].map(lambda k: L.split_key(k.split("|")[0])[0])
    rows["seed"] = rows["key"].map(lambda k: L.split_key(k.split("|")[0])[1])
    rows["variant"] = rows["key"].map(lambda k: k.split("|")[1])
    out, dist = [], []
    for (method, var), g in rows.groupby(["method", "variant"]):
        for farm in ["all", *sorted(g["farm"].unique())]:
            gf = g if farm == "all" else g[g["farm"] == farm]
            farms = sorted(gf["farm"].unique())
            for r in range(3):
                per_seed = []
                for seed, gs in gf.groupby("seed"):
                    nrm = gs[(gs.label == "normal") & (gs.regime == r)]
                    flt = gs[(gs.label == "anomaly") & (gs.regime == r)]
                    key = gs["key"].iloc[0]
                    u0 = [x for f in farms for x in pooled.get((key, f, r, False), [])]
                    u1 = [x for f in farms for x in pooled.get((key, f, r, True), [])]
                    u0 = np.concatenate(u0) if u0 else np.zeros(0)
                    u1 = np.concatenate(u1) if u1 else np.zeros(0)
                    auc = (roc_auc_score(np.r_[np.zeros(len(u0)), np.ones(len(u1))], np.r_[u0, u1])
                           if len(u0) and len(u1) else np.nan)
                    tot_normal = gs[gs.label == "normal"]["n"].sum()
                    per_seed.append(dict(
                        share_of_normal_rows=nrm["n"].sum() / max(tot_normal, 1),
                        normal_rows=nrm["n"].sum(), fault_rows=flt["n"].sum(),
                        false_flag_rate=nrm["flagged"].sum() / max(nrm["n"].sum(), 1),
                        fault_flag_rate=flt["flagged"].sum() / max(flt["n"].sum(), 1),
                        auc=auc,
                        false_alarm_onsets=nrm.drop_duplicates("event_id")["onset"].sum(),
                        fault_alarm_onsets=flt.drop_duplicates("event_id")["onset"].sum()))
                    if seed == gf["seed"].min():
                        for lab, uu in (("normal datasets", u0), ("fault windows", u1)):
                            if len(uu):
                                q = np.quantile(uu, [0.1, 0.5, 0.9])
                                dist.append(dict(method=method, variant=var, farm=farm,
                                                 regime=REGIMES[r], rows=lab, n=len(uu),
                                                 q10=q[0], q50=q[1], q90=q[2],
                                                 above_threshold=float(np.mean(uu > L.THRESHOLD_Q))))
                ps = pd.DataFrame(per_seed)
                row = dict(method=method, variant=var, farm=farm, regime=REGIMES[r],
                           seeds=len(ps))
                for c in ps.columns:
                    row[c] = ps[c].mean()
                    if c in ("false_flag_rate", "fault_flag_rate", "auc") and len(ps) > 1:
                        row[c + "_sd"] = ps[c].std()
                out.append(row)
    return pd.DataFrame(out), pd.DataFrame(dist)


# ------------------------------------------------------- 2. lead time and energy

def event_rows(raw, keys):
    """Per dataset x key: detection, lead time, first alarm relative to the window start and
    energy at risk (full-load hours between the first alarm and the end of the window)."""
    rows = []
    for meta, d in raw:
        nm, inw = d["eval_normal"].astype(bool), d["in_window"].astype(bool)
        stop, win = _stop(inw)
        p_rated = meta.get("p_rated")
        power = d["op"][:, 1] if "op" in d else None
        for key in keys:
            if key not in d:
                continue
            flag = d[key] > meta["thresholds"][key]
            r = L.care_event(flag, nm, inw, meta["label"])
            base, var = key.split("|")
            method, seed = L.split_key(base)
            row = dict(event_id=meta["event_id"], farm=meta["farm"], label=meta["label"],
                       method=method, seed=seed, variant=var, detected=r["detected"],
                       lead_h=r["lead_h"], coverage=r["coverage"], earliness=r["earliness"],
                       accuracy=r["accuracy"])
            if meta["label"] == "anomaly" and len(win):
                row["window_h"] = (stop - win[0]) / 6.0
                if r["detected"]:
                    first = stop - 1 - int(round(r["lead_h"] * 6))
                    row["alarm_before_window"] = bool(first < win[0])
                    row["first_alarm_h_after_start"] = (first - win[0]) / 6.0
                    if power is not None and p_rated:
                        p = np.clip(power[first:stop] / p_rated, 0, None)
                        row["energy_at_risk_flh"] = float(p.sum() / 6.0)
                        row["mean_load_after_alarm"] = float(p.mean()) if len(p) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def leadtime_table(ev):
    out = []
    for (method, var), g in ev.groupby(["method", "variant"]):
        for farm in ["all", *sorted(g["farm"].unique())]:
            gf = g if farm == "all" else g[g["farm"] == farm]
            flt, nrm = gf[gf.label == "anomaly"], gf[gf.label == "normal"]
            n_f, n_n = flt["event_id"].nunique(), nrm["event_id"].nunique()
            fa = nrm.groupby("seed")["detected"].sum().mean() if len(nrm) else np.nan
            for req in (0, *LEAD_REQUIREMENTS):
                hits = flt.assign(ok=flt["detected"] & (flt["lead_h"] >= req)) \
                          .groupby("seed")["ok"].sum()
                k = float(hits.mean()) if len(hits) else 0.0
                lo, hi = L.wilson(int(round(k)), n_f)
                det = flt[flt["detected"]]
                out.append(dict(method=method, variant=var, farm=farm, lead_requirement_h=req,
                                faults=n_f, faults_meeting=k, share=k / max(n_f, 1),
                                share_ci_low=lo, share_ci_high=hi,
                                normal_periods=n_n, false_alarms=fa,
                                median_lead_h=det["lead_h"].median(),
                                median_energy_at_risk_flh=det.get("energy_at_risk_flh",
                                                                  pd.Series(dtype=float)).median(),
                                alarms_before_window=det.get("alarm_before_window",
                                                             pd.Series(dtype=float)).sum()
                                / max(gf["seed"].nunique(), 1)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 3. work orders

def workorder_rows(raw, keys):
    """The case-study maintenance rule on every dataset: a work order is proposed when an alarm
    is active and the health-index time to threshold falls below the gate G."""
    from analyze_case import time_to_threshold
    rows = []
    for meta, d in raw:
        if "time_s" not in d:
            continue
        nm, inw = d["eval_normal"].astype(bool), d["in_window"].astype(bool)
        stop, win = _stop(inw)
        hours = (d["time_s"] - d["time_s"][0]) / 3600.0
        for key in keys:
            if key not in d or not key.endswith("|cn_smooth"):
                continue
            s, cal = d[key].astype(float), d[key + "@cal"].astype(float)
            q50, q99 = np.median(cal), np.quantile(cal, L.THRESHOLD_Q)
            hi = 1.0 / (1.0 + np.maximum(0.0, s - q50) / max(q99 - q50, 1e-12))
            ttt = time_to_threshold(hi, hours)[0]
            alarm = np.zeros(len(s), bool)
            alarm[:stop] = L.criticality((s > meta["thresholds"][key])[:stop], nm[:stop]) \
                >= L.ALARM_STEPS
            method, seed = L.split_key(key.split("|")[0])
            for gate in GATES:
                wo = np.flatnonzero(alarm[:stop] & (ttt[:stop] < gate))
                rows.append(dict(event_id=meta["event_id"], farm=meta["farm"],
                                 label=meta["label"], method=method, seed=seed, gate_h=gate,
                                 work_order=bool(len(wo)),
                                 wo_lead_h=(stop - 1 - wo[0]) / 6.0 if len(wo) else np.nan))
    return pd.DataFrame(rows)


def workorder_table(wo):
    out = []
    if wo.empty:
        return pd.DataFrame()
    for (method, gate), g in wo.groupby(["method", "gate_h"]):
        for farm in ["all", *sorted(g["farm"].unique())]:
            gf = g if farm == "all" else g[g["farm"] == farm]
            flt, nrm = gf[gf.label == "anomaly"], gf[gf.label == "normal"]
            for req in (0, *LEAD_REQUIREMENTS):
                k = flt.assign(ok=flt["work_order"] & (flt["wo_lead_h"] >= req)) \
                       .groupby("seed")["ok"].sum().mean()
                out.append(dict(method=method, variant="cn_smooth", gate_h=gate, farm=farm,
                                lead_requirement_h=req, faults=flt["event_id"].nunique(),
                                faults_with_timely_work_order=k,
                                normal_periods=nrm["event_id"].nunique(),
                                false_work_orders=nrm.groupby("seed")["work_order"].sum().mean()))
    return pd.DataFrame(out)


# ------------------------------------------------------- 4. categories, 5. attribution

def category_of(event_id):
    areas = L.EVENT_SUBSYSTEMS.get(int(event_id))
    return areas if areas else [FAULT_FREE]


def attribution_hits(ch, rule):
    """Per event x seed: top-1 / top-3 hit of the ranking against the labelled areas."""
    labelled = {e: s for e, s in L.EVENT_SUBSYSTEMS.items() if s}
    ch = ch[ch["event_id"].isin(labelled)]
    rows = []
    for (eid, seed), e in ch.groupby(["event_id", "seed"]):
        ranked = L.rank_subsystems(e["ratio"].to_numpy(), e["subsystem"].to_numpy(), rule)
        truth = set(labelled[eid])
        rows.append(dict(event_id=eid, seed=seed, top1=bool(truth & set(ranked[:1])),
                         top3=bool(truth & set(ranked[:3])), first=ranked[0],
                         top3_set="|".join(sorted(ranked[:3]))))
    return pd.DataFrame(rows)


def category_table(ev, attributions):
    out = []
    flt = ev[ev.label == "anomaly"]
    for (method, var), g in flt.groupby(["method", "variant"]):
        cats = {}
        for eid in g["event_id"].unique():
            for c in category_of(eid):
                cats.setdefault(c, []).append(eid)
        for cat, eids in sorted(cats.items()):
            gc = g[g["event_id"].isin(eids)]
            k = gc.groupby("seed")["detected"].sum().mean()
            lo, hi = L.wilson(int(round(k)), len(eids))
            row = dict(method=method, variant=var, category=cat, n_events=len(eids),
                       farms="".join(sorted(gc["farm"].unique())), detected=k,
                       recall=k / len(eids), recall_ci_low=lo, recall_ci_high=hi,
                       median_lead_h=gc.loc[gc["detected"], "lead_h"].median(),
                       coverage=gc["coverage"].mean(), earliness=gc["earliness"].mean())
            for name, hits in attributions.items():
                h = hits[hits["event_id"].isin(eids)]
                if len(h):
                    row[f"{name}_top1"] = h.groupby("seed")["top1"].mean().mean()
                    row[f"{name}_top3"] = h.groupby("seed")["top3"].mean().mean()
                    row[f"{name}_n"] = h["event_id"].nunique()
            out.append(row)
    return pd.DataFrame(out)


def seed_stability(hits):
    """Share of events whose top-1 area is the same for every seed, and the mean pairwise
    Jaccard overlap of the top-3 sets."""
    rows = []
    for eid, g in hits.groupby("event_id"):
        if g["seed"].nunique() < 2:
            continue
        sets = [set(x.split("|")) for x in g["top3_set"]]
        jac = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        rows.append(dict(event_id=eid, same_top1=g["first"].nunique() == 1,
                         top3_jaccard=float(np.mean(jac)),
                         top1_hit_all_seeds=bool(g["top1"].all()),
                         top1_hit_any_seed=bool(g["top1"].any())))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    return pd.DataFrame([dict(events=len(t), same_top1_share=t["same_top1"].mean(),
                              mean_top3_jaccard=t["top3_jaccard"].mean(),
                              top1_hit_all_seeds=t["top1_hit_all_seeds"].mean(),
                              top1_hit_any_seed=t["top1_hit_any_seed"].mean())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="benchmark folders (with scores/)")
    ap.add_argument("--out", default="results/journal")
    ap.add_argument("--methods", nargs="*", help="limit to these methods (default: all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = load_raw(a.inputs)
    if not raw:
        sys.exit("no stored scores found under " + ", ".join(a.inputs))
    splits = sorted({m.get("split", "conference (before the journal runs)") for m, _ in raw})
    print(f"{len(raw)} datasets; split protocol(s): {', '.join(splits)}")
    keys = score_keys(raw, a.methods)
    save = lambda t, name: (t.to_csv(os.path.join(a.out, name), index=False),  # noqa: E731
                            print(f"wrote {name}: {len(t)} rows"))

    ev = event_rows(raw, keys)
    save(ev, "journal_events.csv")
    save(leadtime_table(ev), "leadtime.csv")

    if any("op" in d for _, d in raw):
        rows, pooled = regime_rows(raw, keys)
        reg, dist = regime_table(rows, pooled)
        save(reg, "regimes.csv")
        save(dist, "regime_score_distribution.csv")
        save(workorder_table(workorder_rows(raw, keys)), "workorders.csv")
    else:
        print("scores hold no operating conditions (pre-journal run): regimes, energy at risk "
              "and work orders skipped")

    attributions = {}
    for name, fname, rule, seed_filter in (("ae_vote", "channels.csv", "vote", "ae"),
                                           ("zscore_mean", "channels.csv", "mean", "z"),
                                           ("pca_vote", "channels_pca.csv", "vote", None)):
        files = [os.path.join(d, fname) for d in a.inputs if os.path.exists(os.path.join(d, fname))]
        if not files:
            continue
        ch = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(
            ["event_id", "seed", "column"], keep="last")
        if seed_filter == "ae":
            ch = ch[ch["seed"] >= 0]
        elif seed_filter == "z":
            ch = ch[ch["seed"] < 0]
        attributions[name] = attribution_hits(ch, rule)
    if "ae_vote" in attributions:
        save(seed_stability(attributions["ae_vote"]), "attribution_stability.csv")
    save(category_table(ev, attributions), "categories.csv")


if __name__ == "__main__":
    main()
