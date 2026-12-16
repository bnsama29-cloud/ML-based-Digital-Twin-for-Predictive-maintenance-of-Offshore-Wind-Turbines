"""Tables of run J: what the benchmark authors' detector scores once nothing is picked on the
test farm.

    python pipeline/efd_tables.py --input out_j/benchmark --out out_j/tables

own        settings of the dataset's own farm (tuned by the authors on that farm)
transfer   settings of another farm, the better of the two chosen by CARE on those two farms
transfer+  as transfer, but gamma and the alarm counter are chosen on the two other farms too
oracle     settings, gamma and counter chosen on the test farm itself (a ceiling, not a result)

Each is reported for both earliness definitions (weight 1 for the first quarter: the authors'
current code and our main tables; for the first half: the dataset paper and its 0.66) and both
row rules (status 0 and 2 count as normal: dataset README and our tables; status 0 only: the
authors' script).
"""
import argparse
import os

import numpy as np
import pandas as pd

import merge_results as M
import wtpm_lib as L

FLATS = {"first quarter": L.EARLINESS_FLAT, "first half (paper)": L.EARLINESS_FLAT_PAPER}
PUBLISHED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "efd_configs",
                         "published_runs.csv")


def rows_mask(meta, data, rule):
    """Rows that count in evaluation. Farm A: all rows, as in the authors' code."""
    if meta["farm"] == "A":
        return np.ones(len(data["ids"]), bool)
    return data["eval_normal"] if rule == "0+2" else data["status"] == 0


def event_rows(raw, flat, rule):
    """One row per dataset x settings x run x (gamma, counter)."""
    out = []
    for meta, data in raw:
        normal = rows_mask(meta, data, rule)
        for key, level in meta["thresholds"].items():
            group, run = L.split_key(key.split("|")[0])
            cfg = group[-1]
            levels = [(None, level)]
            if cfg in "AB":                       # adaptive threshold: gamma can be retuned
                levels += [(g, g) for g in L.ADAPTIVE_GAMMAS]
            for gamma, lv in levels:
                for steps in (L.TUNE_STEPS if gamma is not None else (L.ALARM_STEPS,)):
                    r = L.care_event(data[key] > lv, normal, data["in_window"], meta["label"],
                                     steps=steps, flat=flat)
                    out.append(dict(event_id=meta["event_id"], farm=meta["farm"], cfg=cfg, run=run,
                                    gamma=-1.0 if gamma is None else gamma, steps=steps, **r))
    return pd.DataFrame(out)


def mean_care(g):
    return float(np.mean([L.care_score(x)["care"] for _, x in g.groupby("run")]))


def choose(ev, farm, protocol):
    """Settings (cfg, gamma, steps) for one held-out farm; gamma -1 = as published."""
    if protocol == "own":
        return farm, -1.0, L.ALARM_STEPS
    if protocol == "oracle":
        pool = ev[ev.farm == farm]
    else:
        pool = ev[(ev.farm != farm) & (ev.cfg != farm)]
        if protocol == "transfer":
            pool = pool[pool.gamma < 0]
    score = {k: mean_care(g) for k, g in pool.groupby(["cfg", "gamma", "steps"])}
    return max(score, key=score.get)


def complete_only(ev):
    """Drop settings that were not trained on every dataset and run of a farm (time budget
    reached), so no protocol compares scores over different datasets."""
    need = ev[ev.cfg == ev.farm].groupby("farm")[["event_id", "run"]].apply(
        lambda g: len(g.drop_duplicates()))
    have = ev.drop_duplicates(["farm", "cfg", "event_id", "run"]).groupby(["farm", "cfg"]).size()
    ok = {k for k, n in have.items() if n == need.get(k[0], -1)}
    return ev[[k in ok for k in zip(ev.farm, ev.cfg)]]


def protocol_table(ev):
    rows = []
    ev = complete_only(ev)
    crossed = len(ev[["farm", "cfg"]].drop_duplicates()) == ev.farm.nunique() ** 2
    for protocol in (("own", "transfer", "transfer+", "oracle") if crossed else ("own",)):
        picks, sel = {}, []
        for farm in sorted(ev.farm.unique()):
            picks[farm] = c, g, s = choose(ev, farm, protocol)
            sel.append(ev[(ev.farm == farm) & (ev.cfg == c) & (ev.gamma == g) & (ev.steps == s)])
        sel = pd.concat(sel)
        for farm in ("all", *sorted(ev.farm.unique())):
            x = sel if farm == "all" else sel[sel.farm == farm]
            if x.empty or x.label.nunique() < 2:
                continue
            runs = pd.DataFrame([L.care_score(y) for _, y in x.groupby("run")])
            rows.append(dict(protocol=protocol, farm=farm, runs=len(runs),
                             care=runs["care"].mean(), care_sd=runs["care"].std(),
                             **{c: runs[c].mean() for c in runs.columns if c != "care"},
                             settings="; ".join(
                                 f"{f}: {c}" + ("" if g < 0 else f", gamma={g}, k={s}")
                                 for f, (c, g, s) in picks.items() if farm in ("all", f))))
    return pd.DataFrame(rows)


def reproduction_table(ev_paper, published):
    """Own-farm runs against the authors' published results of the same seeds (their rules)."""
    own = ev_paper[(ev_paper.cfg == ev_paper.farm) & (ev_paper.gamma < 0)]
    m = own.merge(published, on=["event_id", "run"], suffixes=("", "_pub"))
    m["detected_pub"] = m["max_criticality"] >= L.ALARM_STEPS
    an = m["label"] == "anomaly"
    rows = []
    for farm in ("all", *sorted(m.farm.unique())):
        x = m if farm == "all" else m[m.farm == farm]
        a, n = x[an.loc[x.index]], x[~an.loc[x.index]]
        rows.append(dict(farm=farm, models=len(x), rows_equal=float(
            ((x.tp + x.fp + x.fn + x.tn) == (x.tp_pub + x.fp_pub + x.fn_pub + x.tn_pub)).mean()),
            same_decision=float((x.detected == x.detected_pub).mean()),
            coverage=a.coverage.mean(), coverage_pub=a.f_beta_score.mean(),
            earliness=a.earliness.mean(), earliness_pub=a.weighted_score.mean(),
            accuracy=n.accuracy.mean(), accuracy_pub=n.accuracy_pub.mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = M.load_raw([a.input])
    tabs = []
    for rule in ("0+2", "0"):
        for name, flat in FLATS.items():
            ev = event_rows(raw, flat, rule)
            tabs.append(protocol_table(ev).assign(earliness_weight=name, normal_status=rule))
            if rule == "0" and flat == L.EARLINESS_FLAT_PAPER:
                rep = reproduction_table(ev, pd.read_csv(PUBLISHED))
            if rule == "0+2" and flat == L.EARLINESS_FLAT:
                ev[ev.gamma < 0].to_csv(os.path.join(a.out, "efd_per_event.csv"), index=False)
    t = pd.concat(tabs, ignore_index=True)
    t.to_csv(os.path.join(a.out, "efd_care.csv"), index=False)
    rep.to_csv(os.path.join(a.out, "efd_reproduction.csv"), index=False)
    if t.empty:          # e.g. a quick check on one dataset: no fault + normal pair to score
        print("no CARE table yet: the input holds no fault and normal datasets of one farm")
        return
    print(t[t.farm == "all"][["normal_status", "earliness_weight", "protocol", "care", "care_sd",
                              "coverage", "accuracy", "reliability", "earliness", "detected",
                              "false_alarms", "settings"]].round(3).to_string(index=False))
    print("\n== same seeds as the authors' published runs ==\n" + rep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
