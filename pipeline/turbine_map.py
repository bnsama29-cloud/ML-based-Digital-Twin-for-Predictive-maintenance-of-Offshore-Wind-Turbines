"""Turbine id of every CARE-to-Compare dataset, for the turbine-cluster bootstrap.

Farm A lists the turbine in event_info ('asset'); farms B and C do not, so the id is read
from the dataset's own asset_id column (first rows only). Writes farm, event_id, label,
asset, n_rows_read. Takes about a minute on Kaggle CPU.

    python pipeline/turbine_map.py --data-dir /kaggle/input --out /kaggle/working/turbine_map.csv
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtpm_lib as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="turbine_map.csv")
    a = ap.parse_args()
    rows = []
    for farm in "ABC":
        ev = L.load_event_info(a.data_dir, farm)
        for _, e in ev.iterrows():
            eid = int(e["event_id"])
            asset = int(e["asset"]) if "asset" in e.index and pd.notna(e["asset"]) else None
            ids = set()
            path = L.farm_file(f"datasets/{eid}.csv", a.data_dir, farm)
            head = pd.read_csv(path, sep=";", usecols=lambda c: c in ("asset_id", "id"), nrows=5000)
            if "asset_id" in head:
                ids = set(pd.to_numeric(head["asset_id"], errors="coerce").dropna().astype(int))
            if asset is None and ids:
                asset = min(ids)
            rows.append(dict(farm=farm, event_id=eid, label=e["event_label"], asset=asset,
                             asset_ids_in_file="|".join(map(str, sorted(ids)))))
            print(farm, eid, asset, sorted(ids))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.groupby("farm").asset.nunique())


if __name__ == "__main__":
    main()
