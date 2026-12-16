"""Run J: the benchmark authors' own detector with their published per-farm settings.

Needs its own environment, because energy-fault-detector 0.8.1 wants Python < 3.13:
    uv venv --python 3.11 /tmp/efd
    uv pip install --python /tmp/efd/bin/python energy-fault-detector==0.8.1 remotezip
    /tmp/efd/bin/python pipeline/run_efd.py --data-dir /tmp/care --out /tmp/results_j \
        --zip /kaggle/working/results_v9.zip

Settings: efd_configs/windfarm_{A,B,C}.yaml, copied unchanged from the authors' repository
(github.com/AEFDI/EnergyFaultDetector, MIT licence), and their seeds 42 + 1000 * event + run, so
runs 1-3 can be checked against the authors' published per-event results (published_runs.csv).

Stage 1 trains every dataset with the settings of its own farm. Stage 2 trains it with the
settings of the two other farms, which is what a farm without labelled faults could have used.
Only the alarm margin of every prediction row is stored, so thresholds can be changed later:
margin = score - expected score (adaptive threshold, alarm above gamma) or score (fixed one).
CPU only, one process per core, resumable.
"""
import os

for _k, _v in {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "NUMEXPR_NUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1",
               "TF_NUM_INTEROP_THREADS": "1", "CUDA_VISIBLE_DEVICES": "-1",
               "TF_CPP_MIN_LOG_LEVEL": "3"}.items():
    os.environ.setdefault(_k, _v)       # before tensorflow is imported, here and in the workers
# The Kaggle image sets Keras / Python variables for its own Python (3.13); the separate
# Python 3.11 environment of this run must not see them. PYTHONPATH is read at interpreter start
# and spawned workers inherit the parent's sys.path, so restart once with a clean environment.
os.environ["KERAS_BACKEND"] = "tensorflow"
# Jupyter sets MPLBACKEND=module://matplotlib_inline.backend_inline; this environment has no
# matplotlib_inline, and Keras imports matplotlib while TensorFlow loads, so every worker failed.
os.environ["MPLBACKEND"] = "Agg"
os.environ.pop("TF_USE_LEGACY_KERAS", None)
if __name__ == "__main__" and (os.environ.get("PYTHONPATH") or os.environ.get("PYTHONHOME")):
    import sys as _sys
    _env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    os.execve(_sys.executable, [_sys.executable, *_sys.argv], _env)

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wtpm_lib as L  # noqa: E402

CONFIG_DIR = os.path.join(HERE, "efd_configs")
BASE_SEED, SEED_STRIDE = 42, 1000
WIND_C, POWER_C = "Wind speed 1+2 (avg)", "Active power HV grid (avg)"   # farm C training filter
MARK = ".downloaded_by_run_efd"
META = ["id", "asset_id", "status_type_id"]
_S = {}


def seed_for(event_id: int, run: int) -> int:
    """The authors' seed of one (event, run) pair (run_c2c_parallel.py)."""
    return BASE_SEED + SEED_STRIDE * event_id + run


def other_farms(farm: str) -> list[str]:
    return [f for f in L.FARMS if f != farm]


def make_tasks(events: list[tuple[str, int]], runs: int) -> list[tuple]:
    """(farm, event, configs, runs): first all datasets with their own farm's settings, then
    all with the other farms' settings, so a run cut short still has a complete stage 1."""
    r = tuple(range(1, runs + 1))
    return ([(f, e, (f,), r) for f, e in events]
            + [(f, e, tuple(other_farms(f)), r) for f, e in events])


def training_rows(x: pd.DataFrame, farm: str) -> pd.Series:
    """Normal-behaviour rows as in the authors' script."""
    y = x["status_type_id"] == 0
    if farm == "C":
        y = y & x[WIND_C].between(3, 25) & (x[POWER_C] >= 0.01)
    return y


def data_root(data_dir: str) -> str:
    """Folder that holds 'Wind Farm A' ... 'Wind Farm C': the download folder, or an attached
    Kaggle dataset one or two levels down."""
    return os.path.dirname(os.path.dirname(L.farm_file("event_info.csv", data_dir, "A")))


def has_local_copy(data_dir: str) -> bool:
    """True when the data were attached or unzipped there, so nothing in it may be deleted.
    A download folder is marked by main() before its first file arrives."""
    return not os.path.exists(os.path.join(data_dir, MARK))


def init_worker(data_dir, out):
    """Never raises: a failing initializer would make the pool respawn workers forever (the run
    hangs). The error is kept and every task of this worker reports it instead."""
    try:
        _init_worker(data_dir, out)
    except Exception:
        _S["init_error"] = traceback.format_exc()


def _init_worker(data_dir, out):
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from energy_fault_detector.evaluation import Care2CompareDataset
    downloads = not has_local_copy(data_dir)
    logging.getLogger("energy_fault_detector").setLevel(logging.ERROR)
    _S.update(data_dir=data_dir, out=out, c2c=Care2CompareDataset(path=data_root(data_dir)),
              configs={}, downloads=downloads)


def config_for(cfg: str, farm: str):
    """Settings of farm `cfg`, with the angle and counter columns of the farm they run on."""
    from energy_fault_detector.config import Config
    if (cfg, farm) not in _S["configs"]:
        c = Config(os.path.join(CONFIG_DIR, f"windfarm_{cfg}.yaml"))
        _S["c2c"].update_c2c_config(c, farm)
        _S["configs"][cfg, farm] = c
    return _S["configs"][cfg, farm]


def load_event(farm, eid):
    """Average-value columns of one dataset; kept as a small pickle, the large csv is deleted."""
    cache = os.path.join(_S["out"], "cache", f"{farm}_{eid}.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    path = L.farm_file(f"datasets/{eid}.csv", _S["data_dir"], farm)
    x_train, x_test = _S["c2c"].load_event_dataset(event_id=eid, index_column="time_stamp")
    ids = pd.read_csv(path, sep=";", usecols=["id", "time_stamp", "train_test", "status_type_id"],
                      parse_dates=["time_stamp"])
    ids = ids[ids["train_test"] == "prediction"].sort_values("id")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = f"{cache}.{os.getpid()}.tmp"
    pd.to_pickle((x_train, x_test, ids), tmp)
    os.replace(tmp, cache)
    if _S["downloads"]:                  # only files this run fetched, never an attached copy
        os.remove(path)
    return x_train, x_test, ids


def fit_margin(config, x_train, y_train, x_test, seed):
    """Train one detector. Returns (margin per test row, alarm level): alarm = margin > level."""
    import tensorflow as tf
    from energy_fault_detector.fault_detector import FaultDetector
    from energy_fault_detector.threshold_selectors import AdaptiveThresholdSelector
    tf.keras.utils.set_random_seed(seed)
    model = FaultDetector(config)
    model.fit(sensor_data=x_train, normal_index=y_train, save_models=False)
    res = model.predict(x_test)
    score, sel = res.anomaly_score, model.threshold_selector
    if isinstance(sel, AdaptiveThresholdSelector):
        level = float(sel.gamma)
        margin = score - (pd.Series(np.asarray(sel.threshold), index=score.index) - level)
    else:
        level, margin = float(sel.threshold), score
    alarm = np.asarray(res.predicted_anomalies, bool)
    if ((margin.to_numpy() > level) != alarm).mean() > 0.001:
        raise ValueError("stored margin does not reproduce the detector's alarms")
    return margin, level


def part_path(out, farm, eid, cfg, run):
    return os.path.join(out, "parts", f"{farm}_{eid}_{cfg}_{run}.npz")


def run_task(task):
    farm, eid, cfgs, runs = task
    if "init_error" in _S:
        return farm, eid, cfgs, 0, 0.0, "worker setup failed:\n" + _S["init_error"]
    todo = [(c, r) for c in cfgs for r in runs
            if not os.path.exists(part_path(_S["out"], farm, eid, c, r))]
    if not todo:
        return farm, eid, cfgs, 0, 0.0, None
    t0 = time.time()
    try:
        x_train, x_test, ids = load_event(farm, eid)
        y_train = training_rows(x_train, farm)
        xtr = x_train.drop(columns=META, errors="ignore")
        xte = x_test.drop(columns=META, errors="ignore")
        for c, r in todo:
            margin, level = fit_margin(config_for(c, farm), xtr, y_train, xte, seed_for(eid, r))
            margin = margin[~margin.index.duplicated()].reindex(ids["time_stamp"]).to_numpy()
            p = part_path(_S["out"], farm, eid, c, r)
            tmp = f"{p}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, ids=ids["id"].to_numpy(), margin=margin.astype(np.float64),
                                status=ids["status_type_id"].to_numpy(), level=level)
            os.replace(tmp, p)
    except Exception:
        return farm, eid, cfgs, 0, time.time() - t0, traceback.format_exc()
    return farm, eid, cfgs, len(todo), time.time() - t0, None


def collect(out, events_by_farm):
    """Parts -> one score file per dataset, in the format of the other runs."""
    sdir = os.path.join(out, "benchmark", "scores")
    os.makedirs(sdir, exist_ok=True)
    groups = {}
    for f in os.listdir(os.path.join(out, "parts")):
        if f.endswith(".npz") and ".tmp" not in f:
            farm, eid, cfg, run = f[:-4].split("_")
            groups.setdefault((farm, int(eid)), []).append((cfg, int(run), f))
    for (farm, eid), parts in groups.items():
        ev, store, thr = events_by_farm[farm].loc[eid], {}, {}
        for cfg, run, f in sorted(parts):
            d = np.load(os.path.join(out, "parts", f))
            if not store:
                normal = np.isin(d["status"], L.NORMAL_STATUS)
                store = dict(ids=d["ids"], status=d["status"],
                             eval_normal=np.ones(len(normal), bool) if farm == "A" else normal,
                             in_window=(d["ids"] >= ev["event_start_id"])
                             & (d["ids"] <= ev["event_end_id"]))
            key = f"efd{cfg}_s{run}|raw"
            store[key], thr[key] = d["margin"], float(d["level"])
        meta = dict(event_id=eid, farm=farm, label=ev["event_label"], thresholds=thr)
        if "asset" in ev.index and pd.notna(ev["asset"]):
            meta["asset"] = int(ev["asset"])
        with open(os.path.join(sdir, f"{farm}_{eid}.json"), "w") as fh:
            json.dump(meta, fh)
        np.savez_compressed(os.path.join(sdir, f"{farm}_{eid}.npz"), **store)
    return len(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="out_j")
    ap.add_argument("--zip", default="results_v9.zip")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--budget-h", type=float, default=10.0,
                    help="stop starting new work after this many hours (Kaggle stops at 12)")
    ap.add_argument("--events", type=int, nargs="*", help="test on a few event ids only")
    ap.add_argument("--farms", nargs="+", default=list(L.FARMS),
                    help="target farms to train (split the run over two Kaggle accounts)")
    a = ap.parse_args()
    import run_all
    t0, failures = time.time(), []
    os.makedirs(os.path.join(a.out, "parts"), exist_ok=True)
    events_by_farm = {}
    if not os.path.isdir(a.data_dir) or not os.listdir(a.data_dir):
        os.makedirs(a.data_dir, exist_ok=True)
        open(os.path.join(a.data_dir, MARK), "w").close()
    for farm in L.FARMS:
        events_by_farm[farm] = L.load_event_info(a.data_dir, farm).set_index("event_id")
        L.load_features(a.data_dir, farm)          # fetched once, before the workers start
    events = [(f, int(e)) for f in L.FARMS if f in a.farms for e in events_by_farm[f].index
              if not a.events or e in a.events]
    tasks = make_tasks(events, a.runs)
    try:
        for attempt in (1, 2):
            failed = []
            with mp.get_context("spawn").Pool(a.workers, init_worker, (a.data_dir, a.out)) as pool:
                for farm, eid, cfgs, n, secs, err in pool.imap_unordered(run_task, tasks):
                    print(f"farm {farm} event {eid} settings {'+'.join(cfgs)}: "
                          + (f"FAILED\n{err}" if err else f"{n} models, {secs:.0f}s"), flush=True)
                    if err:
                        failed.append((farm, eid, cfgs, tuple(range(1, a.runs + 1))))
                    if (time.time() - t0) / 3600 > a.budget_h:
                        print(f"time budget of {a.budget_h} h reached", flush=True)
                        failures.append("time budget reached before all models were trained")
                        pool.terminate()
                        failed = []
                        break
            if not failed:
                break
            tasks = failed
            print(f"{len(failed)} task(s) failed on attempt {attempt}", flush=True)
        failures += [f"{f}-{e} {'+'.join(c)}" for f, e, c, _ in failed]
        print(collect(a.out, events_by_farm), "datasets collected", flush=True)
        run_all.step("result tables", [os.path.join(HERE, "efd_tables.py"), "--input",
                                       os.path.join(a.out, "benchmark"), "--out",
                                       os.path.join(a.out, "tables")], failures)
    finally:
        with open(os.path.join(a.out, "RUN_INFO.txt"), "w") as f:
            f.write(f"total time: {(time.time() - t0) / 3600:.2f} h\n"
                    f"failed steps: {', '.join(failures) or 'none'}\n")
        import shutil
        if os.path.isdir(os.path.join(a.out, "benchmark", "scores")):
            shutil.rmtree(os.path.join(a.out, "parts"), ignore_errors=True)
        shutil.rmtree(os.path.join(a.out, "cache"), ignore_errors=True)
        run_all.make_zips(a.out, a.zip)
    print(f"\nAll done in {(time.time() - t0) / 3600:.2f} h. Failed: {failures or 'none'}")
    print(f"Download {a.zip}")


if __name__ == "__main__":
    main()
