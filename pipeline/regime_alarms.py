"""Regime-aware alarm rules and the detectability ceiling, from stored scores (no retraining).

Rules, all fitted on calibration slice C_b only, with the regime boundaries of
journal_analysis.py (load fraction 10 % / 90 % of the turbine's own P_rated), fixed before
this analysis and not tuned:

  global      the published rule: one threshold, the 99th percentile of C_b
  regime_thr  one threshold per operating regime: the 99th percentile of C_b rows in that regime
              (a regime with fewer than MIN_CAL rows falls back to the global threshold)
  low_gate    the global threshold, but rows at low load / cut-in are never flagged
  regime_gate per-regime thresholds and the low-load gate together

Detectability ceiling: for every fault, whether ANY detector / post-processing / seed in the
inputs raises an alarm in the window (an upper bound on what these 10-minute SCADA detectors
can catch), and how many normal periods that union would alarm.

    python pipeline/regime_alarms.py --inputs J1/benchmark J2/benchmark J3/benchmark \
        J4/benchmark [--efd J5/benchmark] --out results/journal/regime_alarms
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtpm_lib as L  # noqa: E402
from journal_analysis import regime_of  # noqa: E402
from merge_results import load_raw  # noqa: E402

MIN_CAL = 200
RULES = ("global", "regime_thr", "low_gate", "regime_gate")
METHODS = ("ae", "cae", "pca", "mahal", "lstm", "iforest", "thermal", "ae_avg", "pca_avg",
           "mahal_avg")


def flags(meta, d, key, rule):
    s = d[key]
    thr = meta["thresholds"][key]
    if rule == "global" or "op" not in d:
        return s > thr
    reg = regime_of(d["op"][:, 1], meta["p_rated"])
    if rule in ("regime_thr", "regime_gate"):
        cal, creg = d[key + "@cal"], regime_of(d["op@cal"][:, 1], meta["p_rated"])
        t = np.full(3, thr)
        for r in range(3):
            if (creg == r).sum() >= MIN_CAL:
                t[r] = np.quantile(cal[creg == r], L.THRESHOLD_Q)
        f = s > t[reg]
    else:
        f = s > thr
    if rule in ("low_gate", "regime_gate"):
        f = f & (reg != 0)
    return f


def rule_events(raw, keys):
    rows = []
    for meta, d in raw:
        for key in keys:
            if key not in d:
                continue
            base, var = key.split("|")
            method, seed = L.split_key(base)
            for rule in RULES:
                r = L.care_event(flags(meta, d, key, rule), d["eval_normal"], d["in_window"],
                                 meta["label"])
                rows.append(dict(event_id=meta["event_id"], farm=meta["farm"], method=method,
                                 seed=seed, variant=var, rule=rule, **r))
    return pd.DataFrame(rows)


def rule_table(ev):
    out = []
    for (m, v, rule), g in ev.groupby(["method", "variant", "rule"]):
        for farm in ["all", *sorted(g.farm.unique())]:
            gf = g if farm == "all" else g[g.farm == farm]
            ps = pd.DataFrame([L.care_score(x) for _, x in gf.groupby("seed")])
            out.append(dict(method=m, variant=v, rule=rule, farm=farm, seeds=len(ps),
                            care=ps.care.mean(), care_sd=ps.care.std() if len(ps) > 1 else np.nan,
                            detected=ps.detected.mean(), false_alarms=ps.false_alarms.mean(),
                            coverage=ps.coverage.mean(), accuracy=ps.accuracy.mean(),
                            reliability=ps.reliability.mean(), earliness=ps.earliness.mean()))
    return pd.DataFrame(out)


def rule_bootstrap(ev, n_boot=1000, seed=0):
    """Paired bootstrap over datasets of each rule against the global rule (same detector)."""
    rng = np.random.default_rng(seed)
    out = []
    for (m, v), g in ev.groupby(["method", "variant"]):
        ids = {lab: g[g.label == lab].event_id.unique() for lab in ("anomaly", "normal")}
        by = {r: {e: x for e, x in gr.groupby("event_id")} for r, gr in g.groupby("rule")}
        for rule in RULES[1:]:
            def care(r, pick):
                x = pd.concat([by[r][e] for e in pick])
                return np.mean([L.care_score(y)["care"] for _, y in x.groupby("seed")])
            full = np.r_[ids["anomaly"], ids["normal"]]
            diffs = []
            for _ in range(n_boot):
                pick = np.r_[rng.choice(ids["anomaly"], len(ids["anomaly"])),
                             rng.choice(ids["normal"], len(ids["normal"]))]
                diffs.append(care(rule, pick) - care("global", pick))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            out.append(dict(method=m, variant=v, rule=rule, diff=care(rule, full) - care("global", full),
                            ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(out)


def ceiling(raw, efd=None):
    rows = []
    sources = [("ours", raw)] + ([("efd_own_settings", efd)] if efd else [])
    for name, rr in sources:
        for meta, d in rr:
            keys = [k for k in meta["thresholds"]]
            if name == "efd_own_settings":
                keys = [k for k in keys if k.startswith(f"efd{meta['farm']}_")]
            hit = [k for k in keys if k in d and L.care_event(
                d[k] > meta["thresholds"][k], d["eval_normal"], d["in_window"],
                meta["label"])["detected"]]
            rows.append(dict(source=name, event_id=meta["event_id"], farm=meta["farm"],
                             label=meta["label"], n_rules=len(keys), n_alarming=len(hit),
                             any_alarm=bool(hit),
                             category="|".join(L.EVENT_SUBSYSTEMS.get(meta["event_id"]) or ["UNSPECIFIED"])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--efd", help="benchmark folder of run J5 (authors' detector)")
    ap.add_argument("--out", default="results/journal/regime_alarms")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = load_raw(a.inputs)
    keys = sorted({k for _, d in raw for k in d if "|" in k and "@" not in k and ":" not in k
                   and L.split_key(k.split("|")[0])[0] in METHODS
                   and k.split("|")[1] in ("raw", "smooth", "cn", "cn_smooth")})
    ev = rule_events(raw, keys)
    t = rule_table(ev)
    t.to_csv(os.path.join(a.out, "regime_rules.csv"), index=False)
    print(t[t.farm == "all"].round(3).to_string(index=False))
    b = rule_bootstrap(ev[ev.method.isin(["ae", "cae", "pca", "mahal", "ae_avg", "pca_avg",
                                         "mahal_avg"])], a.n_boot)
    b.to_csv(os.path.join(a.out, "regime_rules_bootstrap.csv"), index=False)
    print(b.round(3).to_string(index=False))
    c = ceiling(raw, load_raw([a.efd]) if a.efd else None)
    c.to_csv(os.path.join(a.out, "detectability.csv"), index=False)
    print(c.groupby(["source", "label"])["any_alarm"].agg(["sum", "count"]))


if __name__ == "__main__":
    main()
