"""Pool the short-history transfer runs (J6b) over all 95 datasets.

own_dN / fleet_same_dN pool the three target farms; transfer_dN, transfer_cal and
transfer_cold use the leave-one-farm-out sources (A+B->C, A+C->B, B+C->A), so every
setting covers the same 45 faults and 50 normal periods.

    python pipeline/history_summary.py results/journal/transfer_v2/tables
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import wtpm_lib as L  # noqa: E402

LOFO = {("A+B", "C"), ("A+C", "B"), ("B+C", "A")}


def pooled(ev):
    rows = []
    ev = ev.copy()
    ev["family"] = ev.setting.str.replace(r"_d\d+$", "", regex=True)
    ev["days"] = ev.setting.str.extract(r"_d(\d+)$")[0].fillna("full")
    keep = (ev.source == ev.target) | ev[["source", "target"]].apply(tuple, axis=1).isin(LOFO)
    ev = ev[keep]
    for (fam, days, var), g in ev.groupby(["family", "days", "variant"]):
        if g.event_id.nunique() < 95:
            continue
        per_seed = pd.DataFrame([L.care_score(s) for _, s in g.groupby("seed")])
        row = dict(family=fam, days=days, variant=var, seeds=len(per_seed))
        for c in ("care", "coverage", "accuracy", "reliability", "earliness",
                  "detected", "false_alarms"):
            row[c] = per_seed[c].mean()
            row[c + "_sd"] = per_seed[c].std()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    tables = sys.argv[1]
    out = pooled(pd.read_csv(os.path.join(tables, "transfer_events.csv")))
    order = {"full": 999}
    out["d"] = out.days.map(lambda d: order.get(d, None) or int(d))
    out = out.sort_values(["family", "variant", "d"]).drop(columns="d")
    out.to_csv(os.path.join(tables, "history_pooled.csv"), index=False)
    print(out[out.variant == "cn_smooth"].round(3).to_string(index=False))
    print(out[out.variant == "raw"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
