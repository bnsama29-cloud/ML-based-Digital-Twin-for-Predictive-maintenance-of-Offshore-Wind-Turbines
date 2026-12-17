"""Journal run T: does a normal-behaviour model, or its calibration, transfer between farms?

Farm A is onshore (86 columns), farms B and C are offshore (257 and 957 columns), so their
channels cannot be matched one to one. The shared space is the plant area: every average-value
channel is standardised and the channels of each plant area (the same keyword rules as the
attribution) are averaged into one feature per area. Areas present in every dataset of all
three farms are kept, plus the four operating conditions (wind, power, rotor speed, ambient).
A small dense AE on this vector is the detector; its score is the mean squared error over the
area features.

Settings for each target dataset (all leakage-safe, no fault label is used anywhere):

  own            in-domain reference: AE trained on the target turbine's own fit rows,
                 condition model on its C_a, threshold on its C_b
  fleet_same     AE trained on the other turbines of the same farm (the target turbine is
                 left out), target calibration as in `own`
  transfer_cal   AE trained on another farm (or on both other farms), target turbine used
                 only for standardisation (fit rows), condition model (C_a) and threshold (C_b):
                 normal-only data, no model fitting on the target
  own_dN         own-turbine model trained on only the first N days of normal operation
                 (fit 60 % | V 10 % | C_a 15 % | C_b 15 % of those days)
  fleet_same_dN  same-farm fleet model, target calibrated on its first N days only
  transfer_dN    cross-farm model, target calibrated on its first N days only
                 (C_a first half, C_b second half); N in HISTORY_DAYS = 7, 14, 30, 60
  transfer_cold  AE trained on another farm (or both), the target turbine is standardised
                 with its first COLD_DAYS days of normal operation only, and the condition
                 model and threshold come from the source farm's calibration slices: the
                 situation of a new farm with two weeks of history

    python pipeline/run_transfer.py --data-dir /kaggle/input --out /tmp/results_t \
        --zip /kaggle/working/results_t.zip

Outputs (tables/): transfer_care.csv (CARE and its parts per setting x source x target farm x
variant, mean and s.d. over seeds), transfer_events.csv (per dataset), transfer_attribution.csv
(area attribution top-1 / top-3), transfer_areas.csv (areas used and their channel counts).
"""
import argparse
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtpm_lib as L  # noqa: E402

COLD_DAYS = 14                  # cold start: two weeks of normal operation
HISTORY_DAYS = (7, 14, 30, 60)  # short target histories (days of eligible normal operation)
SEEDS = (0, 1, 2)
WIDTHS = (32, 16, 6)
ROWS_PER_SOURCE = 5000          # fit rows drawn per source dataset for a fleet model
BATCH = 512
SKIP_AREAS = {"OTHER"}


# ------------------------------------------------------------------ pass 1: features

def area_matrix(Z: np.ndarray, subs: np.ndarray, areas: list[str]) -> np.ndarray:
    out = np.full((len(Z), len(areas)), np.nan, np.float32)
    for k, a in enumerate(areas):
        m = subs == a
        if m.any():
            out[:, k] = Z[:, m].mean(axis=1)
    return out


def cold_rows(prep, days: int = COLD_DAYS) -> np.ndarray:
    """The first `days` days of eligible (normal, non-idle) training rows."""
    ts = prep.df["time_stamp"].to_numpy()
    first = ts[prep.fit_idx[0]]
    return prep.fit_idx[ts[prep.fit_idx] < first + np.timedelta64(days, "D")]


def short_split(rows: np.ndarray):
    """Chronological split of a short history for a model trained on it:
    fit 60 % | V 10 % | C_a 15 % | C_b 15 %."""
    n = len(rows)
    a, b, c = int(0.6 * n), int(0.7 * n), int(0.85 * n)
    return rows[:a], rows[a:b], rows[b:c], rows[c:]


def standardise(raw: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    med = raw.iloc[rows].median()
    filled = raw.fillna(med).fillna(0.0)
    mu, sd = filled.iloc[rows].mean(), filled.iloc[rows].std().fillna(0.0)
    return ((filled - mu) / sd.clip(lower=1e-3)).clip(-10, 10).to_numpy(np.float32)


def turbine_of(ev, df):
    """Turbine id: event_info's 'asset' where the farm lists it (farm A), otherwise the
    dataset's own asset_id column (farms B and C have no 'asset' in event_info)."""
    if "asset" in ev.index and pd.notna(ev["asset"]):
        return int(ev["asset"])
    if "asset_id" in df.columns and df["asset_id"].notna().any():
        return int(pd.to_numeric(df["asset_id"], errors="coerce").dropna().iloc[0])
    return None


def features_of(eid, farm, ev, feats, data_dir):
    df = L.load_dataset(eid, data_dir, farm)
    prep = L.prepare(df, feats, farm=farm, train_filter=True, avg_only=True)
    col_sub = L.column_subsystems(prep.columns, feats)
    subs = np.array([col_sub[c] for c in prep.columns])
    areas = sorted(set(subs) - SKIP_AREAS)
    raw = df[prep.columns].apply(pd.to_numeric, errors="coerce").ffill(limit=6)
    cold = cold_rows(prep)
    ids = df["id"].to_numpy()
    U_full = L.scaled_conditions(prep)
    mu, sd = prep.op[cold].mean(axis=0), prep.op[cold].std(axis=0) + 1e-8
    U_cold = np.clip((prep.op - mu) / sd, -10, 10).astype(np.float32)
    hist = {}
    for days in HISTORY_DAYS:
        r = cold_rows(prep, days)
        m_, s_ = prep.op[r].mean(axis=0), prep.op[r].std(axis=0) + 1e-8
        hist[f"F_d{days}"] = area_matrix(standardise(raw, r), subs, areas)
        hist[f"U_d{days}"] = np.clip((prep.op - m_) / s_, -10, 10).astype(np.float32)
        hist[f"rows_d{days}"] = r
    store = dict(**hist,
        F_full=area_matrix(prep.X, subs, areas), F_cold=area_matrix(standardise(raw, cold), subs,
                                                                     areas),
        U_full=U_full, U_cold=U_cold, fit=prep.fit_idx, val=prep.val_idx, cal_a=prep.cal_a,
        cal_b=prep.cal_b, cold=cold, pred=np.flatnonzero(prep.pred_mask),
        eval_normal=prep.eval_normal,
        in_window=(ids >= ev["event_start_id"]) & (ids <= ev["event_end_id"]))
    meta = dict(event_id=int(eid), farm=farm, label=ev["event_label"], areas=areas,
                channels={a: int((subs == a).sum()) for a in areas}, split=prep.split,
                asset=turbine_of(ev, df))
    return store, meta


def build_features(a):
    fdir = os.path.join(a.out, "features")
    os.makedirs(fdir, exist_ok=True)
    t0 = time.time()
    for farm in a.farms:
        events = L.load_event_info(a.data_dir, farm).set_index("event_id")
        feats = L.load_features(a.data_dir, farm)
        for eid in events.index:
            if a.events and eid not in a.events:
                continue
            path = os.path.join(fdir, f"{farm}_{eid}")
            if os.path.exists(path + ".npz"):
                continue
            ev = events.loc[eid].copy()
            ev["event_id"] = eid
            for attempt in (1, 2):
                try:
                    store, meta = features_of(eid, farm, ev, feats, a.data_dir)
                    break
                except Exception as err:  # noqa: BLE001
                    print(f"farm {farm} event {eid} failed ({err!r})", flush=True)
                    if attempt == 2:
                        store = None
            if store is None:
                continue
            with open(path + ".json", "w") as f:
                json.dump(meta, f)
            np.savez_compressed(path + ".npz", **store)
            print(f"features farm {farm} event {eid}: areas {','.join(meta['areas'])} "
                  f"({time.time() - t0:.0f}s)", flush=True)


def load_features_dir(out):
    fdir = os.path.join(out, "features")
    sets = []
    for js in sorted(f for f in os.listdir(fdir) if f.endswith(".json")):
        meta = json.load(open(os.path.join(fdir, js)))
        sets.append((meta, dict(np.load(os.path.join(fdir, js[:-5] + ".npz")))))
    return sets


def common_areas(sets):
    areas = None
    for meta, _ in sets:
        areas = set(meta["areas"]) if areas is None else areas & set(meta["areas"])
    return sorted(areas or [])


def design(meta, d, areas, kind):
    """Model input: common area features + the four scaled operating conditions."""
    cols = [meta["areas"].index(x) for x in areas]
    return np.concatenate([d[f"F_{kind}"][:, cols], d[f"U_{kind}"]], axis=1).astype(np.float32)


# ------------------------------------------------------------------ pass 2: models

def train(Xf, Xv, seed, epochs):
    errfn, _ = L.train_autoencoder(Xf, Xv, seed=seed, epochs=epochs, batch=BATCH, widths=WIDTHS)
    return errfn


def fleet(sets, areas, members, seed, epochs, kind="full"):
    """AE trained on fit rows (at most ROWS_PER_SOURCE each) of the given datasets, early
    stopping on their V rows."""
    rng = np.random.default_rng(seed)
    Xf, Xv = [], []
    for meta, d in members:
        X = design(meta, d, areas, kind)
        fit = d["fit"]
        if len(fit) > ROWS_PER_SOURCE:
            fit = np.sort(rng.choice(fit, ROWS_PER_SOURCE, replace=False))
        Xf.append(X[fit])
        Xv.append(X[d["val"][:ROWS_PER_SOURCE // 5]])
    return train(np.concatenate(Xf), np.concatenate(Xv), seed, epochs)


def score_of(errfn, X, n_area):
    return errfn(X)[:, :n_area].mean(axis=1)


def condition_model(U, score, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    y = np.log(np.maximum(score, 0) + 1e-6)
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=50,
                                         random_state=seed).fit(U, y)


def variants_with(score, U, g):
    cn = np.log(np.maximum(score, 0) + 1e-6) - g.predict(U)
    return {"raw": score, "smooth": L.smooth(score), "cn": cn, "cn_smooth": L.smooth(cn)}


def evaluate(meta, d, var_scores, thresholds, err_ch, ref_rows, areas):
    """CARE rows per variant, and area attribution of the event window."""
    pred, nm, inw = d["pred"], d["eval_normal"].astype(bool), d["in_window"].astype(bool)
    rows = []
    for var, s in var_scores.items():
        r = L.care_event(s[pred] > thresholds[var], nm[pred], inw[pred], meta["label"])
        rows.append(dict(variant=var, **r))
    att = None
    win = inw & nm
    if meta["label"] == "anomaly" and win.any():
        truth = set(L.EVENT_SUBSYSTEMS.get(meta["event_id"]) or []) & set(areas)
        if truth:
            ratio = err_ch[win][:, :len(areas)].mean(axis=0) / \
                (err_ch[ref_rows][:, :len(areas)].mean(axis=0) + 1e-8)
            ranked = [areas[i] for i in np.argsort(ratio)[::-1]]
            att = dict(top1=bool(truth & set(ranked[:1])), top3=bool(truth & set(ranked[:3])),
                       first=ranked[0])
    return rows, att


def own_calibration(meta, d, score, U, cal_a=None, cal_b=None):
    cal_a = d["cal_a"] if cal_a is None else cal_a
    cal_b = d["cal_b"] if cal_b is None else cal_b
    g = condition_model(U[cal_a], score[cal_a])
    vs = variants_with(score, U, g)
    return vs, {v: float(np.quantile(s[cal_b], L.THRESHOLD_Q)) for v, s in vs.items()}


def short_calibration(d, days, score):
    """Target calibration from the first `days` days only: C_a first half, C_b second half."""
    r = d[f"rows_d{days}"]
    h = len(r) // 2
    return own_calibration(None, d, score, d[f"U_d{days}"], r[:h], r[h:])


def source_calibration(errfn, members, areas, n_area):
    """Condition model on the pooled C_a scores of the source datasets, thresholds from their
    pooled C_b scores (each source series post-processed on its own)."""
    Ua, ya, parts = [], [], []
    for meta, d in members:
        X = design(meta, d, areas, "full")
        s = score_of(errfn, X, n_area)
        Ua.append(d["U_full"][d["cal_a"]])
        ya.append(s[d["cal_a"]])
        parts.append((d, s))
    g = condition_model(np.concatenate(Ua), np.concatenate(ya))
    cal = {}
    for d, s in parts:
        for v, x in variants_with(s, d["U_full"], g).items():
            cal.setdefault(v, []).append(x[d["cal_b"]])
    return g, {v: float(np.quantile(np.concatenate(x), L.THRESHOLD_Q)) for v, x in cal.items()}


def run_models(sets, areas, a):
    n_area = len(areas)
    by_farm = {f: [s for s in sets if s[0]["farm"] == f] for f in L.FARMS}
    farms = [f for f in L.FARMS if by_farm[f]]
    sources = [(f,) for f in farms] + [tuple(x for x in farms if x != f) for f in farms
                                        if len(farms) > 2]
    ev_rows, att_rows = [], []

    def record(setting, source, meta, seed, rows, att):
        for r in rows:
            ev_rows.append(dict(setting=setting, source="+".join(source), target=meta["farm"],
                                event_id=meta["event_id"], seed=seed, **r))
        if att:
            att_rows.append(dict(setting=setting, source="+".join(source), target=meta["farm"],
                                 event_id=meta["event_id"], seed=seed, **att))

    t0 = time.time()
    for seed in (a.seed_list if a.seed_list else SEEDS[:a.seeds]):
        # own (in-domain reference)
        for meta, d in sets:
            X = design(meta, d, areas, "full")
            errfn = train(X[d["fit"]], X[d["val"]], seed, a.epochs)
            err = errfn(X)
            vs, thr = own_calibration(meta, d, err[:, :n_area].mean(axis=1), d["U_full"])
            record("own", (meta["farm"],), meta, seed,
                   *evaluate(meta, d, vs, thr, err, d["val"], areas))
        print(f"seed {seed}: own models done ({time.time() - t0:.0f}s)", flush=True)
        # own turbine with only a short history (the small-data reference)
        for days in a.history_days:
            for meta, d in sets:
                fit, val, ca, cb = short_split(d[f"rows_d{days}"])
                if min(len(fit), len(val), len(ca), len(cb)) < 20:
                    continue
                X = design(meta, d, areas, f"d{days}")
                errfn = train(X[fit], X[val], seed, a.epochs)
                err = errfn(X)
                vs, thr = own_calibration(meta, d, err[:, :n_area].mean(axis=1),
                                          d[f"U_d{days}"], ca, cb)
                record(f"own_d{days}", (meta["farm"],), meta, seed,
                       *evaluate(meta, d, vs, thr, err, cb, areas))
            print(f"seed {seed}: own {days}-day models done ({time.time() - t0:.0f}s)",
                  flush=True)
        # same farm, target turbine left out
        if not a.skip_same_farm:
            for f in farms:
                for asset in sorted({m["asset"] for m, _ in by_farm[f]}, key=str):
                    members = [s for s in by_farm[f] if s[0]["asset"] != asset]
                    targets = [s for s in by_farm[f] if s[0]["asset"] == asset]
                    if not members:
                        continue
                    errfn = fleet(sets, areas, members, seed, a.epochs)
                    for meta, d in targets:
                        err = errfn(design(meta, d, areas, "full"))
                        vs, thr = own_calibration(meta, d, err[:, :n_area].mean(axis=1),
                                                  d["U_full"])
                        record("fleet_same", (f,), meta, seed,
                               *evaluate(meta, d, vs, thr, err, d["val"], areas))
                        for days in a.history_days:
                            err = errfn(design(meta, d, areas, f"d{days}"))
                            vs, thr = short_calibration(d, days, err[:, :n_area].mean(axis=1))
                            record(f"fleet_same_d{days}", (f,), meta, seed,
                                   *evaluate(meta, d, vs, thr, err, d[f"rows_d{days}"], areas))
            print(f"seed {seed}: same-farm fleet models done ({time.time() - t0:.0f}s)",
                  flush=True)
        # cross-farm
        for src in sources:
            members = [s for f in src for s in by_farm[f]]
            errfn = fleet(sets, areas, members, seed, a.epochs)
            g, thr_src = source_calibration(errfn, members, areas, n_area)
            for f in farms:
                if f in src:
                    continue
                for meta, d in by_farm[f]:
                    err = errfn(design(meta, d, areas, "full"))
                    vs, thr = own_calibration(meta, d, err[:, :n_area].mean(axis=1),
                                              d["U_full"])
                    record("transfer_cal", src, meta, seed,
                           *evaluate(meta, d, vs, thr, err, d["val"], areas))
                    err = errfn(design(meta, d, areas, "cold"))
                    vs = variants_with(err[:, :n_area].mean(axis=1), d["U_cold"], g)
                    record("transfer_cold", src, meta, seed,
                           *evaluate(meta, d, vs, thr_src, err, d["cold"], areas))
                    for days in a.history_days:
                        err = errfn(design(meta, d, areas, f"d{days}"))
                        vs, thr = short_calibration(d, days, err[:, :n_area].mean(axis=1))
                        record(f"transfer_d{days}", src, meta, seed,
                               *evaluate(meta, d, vs, thr, err, d[f"rows_d{days}"], areas))
            print(f"seed {seed}: source {'+'.join(src)} done ({time.time() - t0:.0f}s)",
                  flush=True)
    return pd.DataFrame(ev_rows), pd.DataFrame(att_rows)


def care_table(ev):
    rows = []
    for (setting, source, target, var), g in ev.groupby(["setting", "source", "target",
                                                         "variant"]):
        per_seed = pd.DataFrame([L.care_score(s) for _, s in g.groupby("seed")])
        row = dict(setting=setting, source=source, target=target, variant=var,
                   seeds=len(per_seed))
        for c in per_seed.columns:
            row[c] = per_seed[c].mean()
            if c in ("care", "detected", "false_alarms"):
                row[c + "_sd"] = per_seed[c].std() if len(per_seed) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def attribution_table(att):
    if att.empty:
        return att
    return (att.groupby(["setting", "source", "target", "seed"])[["top1", "top3"]].mean()
            .groupby(["setting", "source", "target"]).mean().reset_index()
            .merge(att.groupby(["setting", "source", "target"])["event_id"].nunique()
                   .rename("n_events").reset_index()))


def write_tables(tables, ev, att):
    ev.to_csv(os.path.join(tables, "transfer_events.csv"), index=False)
    att.to_csv(os.path.join(tables, "transfer_attribution_rows.csv"), index=False)
    care = care_table(ev)
    care.to_csv(os.path.join(tables, "transfer_care.csv"), index=False)
    attribution_table(att).to_csv(os.path.join(tables, "transfer_attribution.csv"), index=False)
    show = care[care.variant == "cn_smooth"][["setting", "source", "target", "care",
                                              "detected", "n_anomaly", "false_alarms",
                                              "n_normal"]]
    print("\n== transfer, cond. norm. + smoothing ==\n" + show.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="out_t")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--farms", nargs="+", default=list(L.FARMS))
    ap.add_argument("--events", type=int, nargs="*")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--skip-same-farm", action="store_true")
    ap.add_argument("--seed-list", type=int, nargs="*",
                    help="run only these seeds (split the run over accounts; merge with --merge)")
    ap.add_argument("--merge", nargs="*",
                    help="only merge the tables/ of earlier runs given as folders, then exit")
    ap.add_argument("--history-days", type=int, nargs="*", default=list(HISTORY_DAYS),
                    help="short target histories to test (empty: none)")
    a = ap.parse_args()
    t0, failed = time.time(), []
    tables = os.path.join(a.out, "tables")
    os.makedirs(tables, exist_ok=True)
    if a.merge:
        write_tables(tables,
                     pd.concat([pd.read_csv(os.path.join(m, "tables", "transfer_events.csv"))
                                for m in a.merge]),
                     pd.concat([pd.read_csv(os.path.join(m, "tables",
                                                         "transfer_attribution_rows.csv"))
                                for m in a.merge]))
        return
    try:
        build_features(a)
        sets = load_features_dir(a.out)
        areas = common_areas(sets)
        print(f"{len(sets)} datasets; areas shared by all: {', '.join(areas)}", flush=True)
        pd.DataFrame([dict(farm=m["farm"], event_id=m["event_id"], **{x: m["channels"].get(x, 0)
                                                                     for x in areas})
                      for m, _ in sets]).to_csv(os.path.join(tables, "transfer_areas.csv"),
                                               index=False)
        ev, att = run_models(sets, areas, a)
        write_tables(tables, ev, att)
    except Exception:
        import traceback
        traceback.print_exc()
        failed.append("transfer")
    finally:
        with open(os.path.join(a.out, "RUN_INFO.txt"), "w") as f:
            f.write(f"total time: {(time.time() - t0) / 3600:.2f} h\n")
            f.write(f"failed steps: {', '.join(failed) or 'none'}\n")
            f.write(f"split protocol: {L.SPLIT}\n")
        if a.zip:
            os.makedirs(os.path.dirname(os.path.abspath(a.zip)), exist_ok=True)
            with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
                for root, _, files in os.walk(a.out):
                    if os.sep + "features" in root:
                        continue
                    for fn in files:
                        p = os.path.join(root, fn)
                        z.write(p, os.path.join("results_t", os.path.relpath(p, a.out)))
            print(f"{a.zip}: {os.path.getsize(a.zip) / 1e6:.1f} MB")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
