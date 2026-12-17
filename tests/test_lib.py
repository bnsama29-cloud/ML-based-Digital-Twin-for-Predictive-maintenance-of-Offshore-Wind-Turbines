import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import wtpm_lib as L  # noqa: E402
from analyze_case import time_to_threshold  # noqa: E402
import arch_select  # noqa: E402,F401


def test_criticality_counts_up_down_and_freezes_on_abnormal_status():
    anom = np.array([1, 1, 1, 0, 1, 0, 0, 0], bool)
    norm = np.array([1, 1, 0, 1, 1, 1, 1, 1], bool)
    assert L.criticality(anom, norm).tolist() == [1, 2, 2, 1, 2, 1, 0, 0]


@pytest.mark.parametrize("desc,expected", [
    ("Cooling water temp. generator outlet 1", "COOLING"),
    ("Generator cooling air temperature A", "COOLING"),
    ("Axis 1 cooling element temperature", "PITCH_HUB"),
    ("Hydraulic pressure azimuth circuit A", "YAW"),
    ("Hydraulic pressure rotor brake A", "HYDRAULIC_BRAKE"),
    ("Motor current gear oil pump A", "GEARBOX"),
    ("Electrical cabinet ambient temperature", "ELECTRICAL"),
    ("Ambient temperature", "ENVIRONMENT"),
    ("Rotor bearing temperature 1", "ROTOR_DRIVETRAIN"),
    ("Something unseen", "OTHER"),
])
def test_subsystem_rules(desc, expected):
    assert L.subsystem_of(desc) == expected


def test_base_sensor_strips_statistic_suffix():
    assert L.base_sensor("wind_speed_236_std") == "wind_speed_236"
    assert L.base_sensor("sensor_12_avg") == "sensor_12"


def test_wilson_interval_contains_point_estimate():
    lo, hi = L.wilson(13, 26)
    assert lo < 0.5 < hi


def _toy_prepared():
    n = 400
    ids = np.arange(n)
    df = pd.DataFrame({
        "time_stamp": pd.date_range("2023-01-01", periods=n, freq="10min"),
        "id": ids, "train_test": np.where(ids < 200, "train", "prediction"),
        "status_type_id": 0})
    pred = ids >= 200
    return L.Prepared(np.zeros((n, 1), np.float32), ["x"], ids[:150], ids[150:200], pred,
                      np.ones(n, bool), df)


def test_evaluate_detects_sustained_event_and_not_before_it():
    prep = _toy_prepared()
    ev = pd.Series(dict(event_id=1, event_label="anomaly", event_start_id=300, event_end_id=399,
                        event_start=prep.df["time_stamp"][300]))
    score = np.zeros(400)
    score[300:] = 5.0
    r = L.evaluate(score, prep, ev, threshold=1.0)
    assert r["detected"] and r["tp"] == 100 and r["fp"] == 0
    assert r["first_alarm_h_rel_start"] == pytest.approx(71 / 6)   # 72nd flagged row
    assert r["roc_auc"] == 1.0


def test_evaluate_normal_event_counts_false_alarm():
    prep = _toy_prepared()
    ev = pd.Series(dict(event_id=2, event_label="normal", event_start_id=300, event_end_id=399,
                        event_start=prep.df["time_stamp"][300]))
    score = np.zeros(400)
    score[220:300] = 5.0
    r = L.evaluate(score, prep, ev, threshold=1.0)
    assert r["alarm_any"] and np.isnan(r["detected"]) and r["fp"] == 80


def test_time_to_threshold_on_a_linear_decline():
    hours = np.arange(300) / 6.0
    hi = 1.0 - 0.01 * hours                       # loses 0.01 per hour
    ttt, lo, hi_band, slope = time_to_threshold(hi, hours, win=30)
    assert slope[-1] == pytest.approx(-0.01)
    assert ttt[-1] == pytest.approx((hi[-1] - 0.2) / 0.01)
    assert lo[-1] <= ttt[-1] <= hi_band[-1]


def test_fetch_member_retries_and_never_leaves_partial_file(tmp_path, monkeypatch):
    import types
    calls = {"n": 0}

    class FakeZip:
        def __init__(self, url, **kw):
            assert "timeout" in kw

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract(self, member, dest):
            calls["n"] += 1
            path = os.path.join(dest, member)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write("partial" if calls["n"] == 1 else "a;b\n1;2\n")
            if calls["n"] == 1:
                raise ConnectionError("dropped")

    monkeypatch.setitem(sys.modules, "remotezip", types.SimpleNamespace(RemoteZip=FakeZip))
    out = L.fetch_member("x/y.csv", str(tmp_path), wait_s=0)
    assert calls["n"] == 2
    assert open(out).read() == "a;b\n1;2\n"
    assert sorted(os.listdir(tmp_path)) == ["x"]          # temp folders cleaned up


# ----------------------------------------------------------------- v2 additions

@pytest.mark.parametrize("desc,expected", [
    ("Tower vibration axis Y", "NACELLE_TOWER"),          # 'axis' alone is not pitch
    ("Motor current axis 1", "PITCH_HUB"),
    ("Axis1 Motor temperature KTY84", "PITCH_HUB"),
    ("Temperature measured by the IGBT-driver on the rotor side inverter phase1", "ELECTRICAL"),
    ("Drive train vibration axis Z", "ROTOR_DRIVETRAIN"),
    ("Rotor rpm", "ROTOR_DRIVETRAIN"),
    ("Temperature oil in hydraulic group", "HYDRAULIC_BRAKE"),
    ("Transformator core temperature", "ELECTRICAL"),
])
def test_subsystem_rules_farms_a_b(desc, expected):
    assert L.subsystem_of(desc) == expected


def test_care_event_and_score_follow_definition():
    n = 300
    win = np.zeros(n, bool)
    win[100:200] = True
    normal = np.ones(n, bool)
    pred = np.zeros(n, bool)
    pred[100:180] = True                                  # 80 rows flagged inside the window
    a = L.care_event(pred, normal, win, "anomaly")
    assert a["detected"] and a["tp"] == 80 and a["fp"] == 0 and a["fn"] == 20
    assert a["coverage"] == pytest.approx(1.25 * 80 / (1.25 * 80 + 0.25 * 20))
    assert 0.8 < a["earliness"] <= 1.0                    # flagged the early part
    b = L.care_event(np.zeros(n, bool), normal, win, "normal")
    assert b["accuracy"] == 1.0 and not b["detected"]
    s = L.care_score(pd.DataFrame([a, b]))
    assert s["reliability"] == 1.0 and s["detected"] == 1 and s["false_alarms"] == 0
    assert s["care"] == pytest.approx((a["coverage"] + a["earliness"] + 1.0 + 2 * 1.0) / 5)


def test_care_score_special_cases():
    win = np.r_[np.zeros(50, bool), np.ones(50, bool)]
    none = L.care_event(np.zeros(100, bool), np.ones(100, bool), win, "anomaly")
    norm = L.care_event(np.zeros(100, bool), np.ones(100, bool), win, "normal")
    assert L.care_score(pd.DataFrame([none, norm]))["care"] == 0.0     # nothing detected


def test_smooth_is_causal():
    s = np.r_[np.zeros(50), 10.0, np.zeros(49)]
    out = L.smooth(s, rows=5)
    assert (out[:50] == 0).all()                          # no look-ahead
    assert out[50] == 0                                   # one spike does not move a median


def test_condition_normalise_removes_load_dependence():
    rng = np.random.default_rng(0)
    n = 4000
    op = np.column_stack([rng.uniform(0, 20, n), rng.uniform(0, 1, n), rng.uniform(0, 1, n),
                          rng.uniform(0, 1, n)])
    score = np.exp(0.2 * op[:, 0]) * rng.lognormal(0, 0.1, n)      # error grows with wind
    prep = _toy_prepared()
    prep.op, prep.cal_a = op, np.arange(2000)
    out = L.condition_normalise(score, prep)
    assert abs(np.corrcoef(op[2000:, 0], np.log(score[2000:]))[0, 1]) > 0.9
    assert abs(np.corrcoef(op[2000:, 0], out[2000:])[0, 1]) < 0.2


def test_rank_subsystems_rules():
    ratio = np.array([5.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    subs = np.array(["A", "B", "B", "B", "C", "C"])
    assert L.rank_subsystems(ratio, subs, "mean")[0] == "A"
    assert L.rank_subsystems(ratio, subs, "sum")[0] == "A"          # 5 > 4 > 3
    assert L.rank_subsystems(ratio, subs, "vote", top_k=3)[0] == "C"


def test_prepare_drops_counters_and_filters_idle_rows():
    n = 400
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "time_stamp": pd.date_range("2023-01-01", periods=n, freq="10min"),
        "asset_id": 1, "id": np.arange(n),
        "train_test": np.where(np.arange(n) < 300, "train", "prediction"),
        "status_type_id": 0,
        "wind_speed_236_avg": rng.uniform(6, 12, n),
        "power_6_avg": rng.uniform(500, 2000, n),
        "sensor_144_avg": rng.normal(10, 1, n), "sensor_7_avg": rng.normal(10, 1, n),
        "sensor_0_avg": np.cumsum(rng.uniform(0, 1, n)),
    })
    df.loc[10:29, "power_6_avg"] = 0.0                     # idle in good wind
    feats = pd.DataFrame({"description": ["energy counter"], "is_angle": ["False"],
                          "is_counter": ["True"]}, index=["sensor_0"])
    p = L.prepare(df, feats, farm="C", train_filter=True)
    assert "sensor_0_avg" not in p.columns
    assert p.n_filtered == 20 and not set(range(10, 30)) & set(p.fit_idx)
    # journal protocol: F | V | C_a | C_b, disjoint and in time order
    parts = [p.fit_idx, p.val_idx, p.cal_a, p.cal_b]
    assert all(len(x) for x in parts)
    assert all(a.max() < b.min() for a, b in zip(parts, parts[1:]))
    pc = L.prepare(df, feats, farm="C", train_filter=True, split="conference")
    assert len(pc.cal_a) + len(pc.cal_b) == len(pc.val_idx)


def test_split_protocols_sizes_and_disjointness():
    tr = np.arange(10, 1010)
    f, v, c = L.split_training_rows(tr, "journal")
    assert (len(f), len(v), len(c)) == (750, 100, 150)
    assert np.array_equal(np.concatenate([f, v, c]), tr)
    f2, v2, c2 = L.split_training_rows(tr, "conference")
    assert len(f2) == 850 and np.array_equal(v2, c2) and np.array_equal(c2, c)
    with pytest.raises(ValueError):
        L.split_training_rows(tr, "random")


# ----------------------------------------------------------------- v3 additions

def test_care_event_steps_override():
    n = 200
    win = np.r_[np.zeros(100, bool), np.ones(100, bool)]
    pred = np.r_[np.zeros(100, bool), np.ones(50, bool), np.zeros(50, bool)]
    assert not L.care_event(pred, np.ones(n, bool), win, "anomaly")["detected"]   # default 72
    assert not L.care_event(pred, np.ones(n, bool), win, "anomaly", steps=60)["detected"]
    assert L.care_event(pred, np.ones(n, bool), win, "anomaly", steps=36)["detected"]


def test_split_key_handles_seedless_and_underscored_names():
    assert L.split_key("ae_s2") == ("ae", 2)
    assert L.split_key("ae_nofilter_s0") == ("ae_nofilter", 0)
    assert L.split_key("iforest_s1") == ("iforest", 1)
    assert L.split_key("three_sigma") == ("three_sigma", 0)
    assert L.split_key("pca") == ("pca", 0)


def test_corrupt_touches_only_the_given_rows():
    X = np.ones((10, 4), np.float32)
    fill = np.zeros(4, np.float32)
    rows = np.arange(5, 10)
    n = L.corrupt(X, rows, "noise", 0.5, fill)
    assert (n[:5] == 1).all() and not np.allclose(n[5:], 1)
    m = L.corrupt(X, rows, "missing", 1.0, fill)
    assert (m[:5] == 1).all() and (m[5:] == 0).all()
    assert (X == 1).all()                                  # input left unchanged
    with pytest.raises(ValueError):
        L.corrupt(X, rows, "spikes", 0.1, fill)


def test_zscore_ratio_points_at_the_shifted_channel():
    prep = _toy_prepared()
    X = np.zeros((400, 3), np.float32) + 0.5
    X[300:, 1] = 5.0
    prep.X, prep.columns = X, ["a", "b", "c"]
    ev = pd.Series(dict(event_start_id=300, event_end_id=399))
    r = L.zscore_ratios(X, prep, ev)
    assert np.argmax(r) == 1 and r[1] == pytest.approx(10.0, rel=1e-3)


def test_conditional_autoencoder_trains_and_scores():
    rng = np.random.default_rng(0)
    U = rng.normal(size=(600, 2)).astype(np.float32)
    X = np.column_stack([U[:, 0] * 2, U[:, 1] - U[:, 0], rng.normal(size=600)]).astype(np.float32)
    fn, log = L.train_autoencoder(X[:400], X[400:500], epochs=3, U_fit=U[:400], U_val=U[400:500])
    err = fn(X, U)
    assert err.shape == X.shape and np.isfinite(err).all() and len(log) == 3
    fn2, _ = L.train_autoencoder(X[:400], X[400:500], epochs=1, output="sigmoid")
    assert fn2(X).shape == X.shape


def _events(farm, score):
    """One anomaly + one normal dataset whose detection depends on the alarm counter."""
    a = L.care_event(np.r_[np.zeros(50, bool), np.ones(score, bool), np.zeros(100 - score, bool)],
                     np.ones(150, bool), np.r_[np.zeros(50, bool), np.ones(100, bool)], "anomaly")
    b = L.care_event(np.zeros(150, bool), np.ones(150, bool), np.zeros(150, bool), "normal")
    return pd.DataFrame([dict(a, farm=farm), dict(b, farm=farm)])


def test_lofo_select_never_uses_the_held_out_farm():
    rows = []
    for farm in "ABC":
        for q in (0.9, 0.99):
            # setting q=0.9 is good on A and B, setting q=0.99 is good only on C
            good = (q == 0.9) != (farm == "C")
            rows.append(dict(farm=farm, q=q, steps=72, seed=0, events=_events(farm, 90 if good else 10)))
    sel = L.lofo_select(pd.DataFrame(rows))
    chosen = sel.drop_duplicates("heldout").set_index("heldout")["q"]
    assert chosen["C"] == 0.9            # chosen on A+B, even though 0.99 would win on C
    assert chosen["A"] == 0.9 and chosen["B"] == 0.9
    assert set(sel["heldout"]) == {"A", "B", "C"}


# ----------------------------------------------------------------- run B additions

def test_lstm_autoencoder_scores_every_row_causally():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4)).astype(np.float32)
    score, log = L.train_lstm_autoencoder(X, np.arange(200), np.arange(200, 250), epochs=2,
                                          hidden=8)
    assert score.shape == (300,) and np.isfinite(score).all() and len(log) == 2
    X2 = X.copy()
    X2[280:] += 50.0                                      # change only the future
    s2, _ = L.train_lstm_autoencoder(X2, np.arange(200), np.arange(200, 250), epochs=2,
                                     hidden=8)
    assert np.allclose(score[:280], s2[:280], atol=1e-5)  # earlier scores unaffected
    assert s2[285] > score[285]


def test_load_raw_combines_run_a_and_run_b(tmp_path):
    import json
    from merge_results import load_raw
    rows = dict(ids=np.arange(5), eval_normal=np.ones(5, bool), in_window=np.zeros(5, bool))
    for run, key in (("a", "ae_s0|raw"), ("b", "lstm_s0|raw")):
        d = tmp_path / run / "scores"
        d.mkdir(parents=True)
        json.dump(dict(event_id=7, farm="B", label="normal", thresholds={key: 1.0}),
                  open(d / "B_7.json", "w"))
        np.savez(d / "B_7.npz", **rows, **{key: np.zeros(5)})
    raw = load_raw([str(tmp_path / "a"), str(tmp_path / "b")])
    assert len(raw) == 1
    meta, data = raw[0]
    assert set(meta["thresholds"]) == {"ae_s0|raw", "lstm_s0|raw"} and "lstm_s0|raw" in data


# ------------------------------------------------------------- polish run (run C)

def test_ewma_is_causal_and_matches_recursion():
    s = np.r_[np.zeros(10), np.ones(10)]
    e = L.ewma(s, span=3)
    lam = 2 / 4
    ref, acc = [], 0.0
    for v in s:
        acc = lam * v + (1 - lam) * acc
        ref.append(acc)
    assert np.allclose(e, ref)
    s2 = s.copy()
    s2[15:] = 100                                  # the future must not change the past
    assert np.allclose(L.ewma(s2, span=3)[:15], e[:15])


def test_cusum_accumulates_a_sustained_shift_only():
    rng = np.random.default_rng(0)
    healthy = rng.normal(size=2000)
    med, sd = L.robust_scale(healthy)
    assert abs(med) < 0.1 and abs(sd - 1) < 0.1
    s = np.r_[rng.normal(size=500), rng.normal(size=500) + 1.5]
    c = L.cusum(s, med, sd)
    assert (c >= 0).all()
    assert c[:500].max() < 15 and c[-1] > 300   # drift of about (1.5 - 0.5) per row
    assert L.robust_scale(np.ones(10))[1] > 0   # constant calibration score: no division by 0


def test_variants_with_rules_adds_ewma_and_cusum():
    prep = _toy_prepared()
    prep.op = np.random.default_rng(1).normal(size=(400, 4))
    prep.cal_a, prep.cal_b = np.arange(200, 250), np.arange(250, 300)
    score = np.abs(np.random.default_rng(2).normal(size=400)) + 0.1
    v = L.variants(score, prep, rules=True)
    assert set(v) == {"raw", "smooth", "cn", "cn_smooth", *L.RULE_VARIANTS}
    assert all(len(x) == 400 and np.isfinite(x).all() for x in v.values())
    assert set(L.variants(score, prep)) == {"raw", "smooth", "cn", "cn_smooth"}


def test_condition_model_learns_load_dependent_channels():
    rng = np.random.default_rng(0)
    U = rng.normal(size=(1500, 4)).astype(np.float32)
    X = np.column_stack([2 * U[:, 0], U[:, 1] * U[:, 2], rng.normal(size=1500)]).astype(np.float32)
    fn, log = L.train_condition_model(U[:1000], X[:1000], U[1000:1200], X[1000:1200], epochs=30)
    err = fn(U, X)
    assert err.shape == X.shape and np.isfinite(err).all() and 1 <= len(log) <= 30
    # the explained channel is reconstructed far better than pure noise
    assert err[1200:, 0].mean() < 0.2 * err[1200:, 2].mean()


def test_sensor_fault_kinds():
    X = np.zeros((20, 4), np.float32)
    X[:, 1] = np.arange(20)
    rows = np.arange(10, 20)
    fill = np.full(4, 7.0, np.float32)
    area = np.array([1, 2])
    d = L.sensor_fault(X, rows, "drift", 1, area, fill)
    assert np.allclose(d[:10], X[:10]) and d[19, 1] == pytest.approx(19 + L.DRIFT_SD)
    st = L.sensor_fault(X, rows, "stuck", 1, area, fill)
    assert (st[10:, 1] == 10).all() and (st[:10, 1] == X[:10, 1]).all()
    dr = L.sensor_fault(X, rows, "dropout", 1, area, fill)
    assert (dr[10:, 1:3] == 7).all() and (dr[:10] == X[:10]).all() and (dr[:, [0, 3]] == 0).all()
    assert (X[:, 0] == 0).all()                       # input untouched
    with pytest.raises(ValueError):
        L.sensor_fault(X, rows, "spike", 1, area, fill)


def test_pick_fault_channel_is_fixed_and_skips_environment():
    cols = ["a", "b", "c", "d"]
    sub = {"a": "ENVIRONMENT", "b": "GEARBOX", "c": "OTHER", "d": "COOLING"}
    picks = {L.pick_fault_channel(cols, sub, e) for e in range(30)}
    assert picks <= {1, 3} and L.pick_fault_channel(cols, sub, 5) == L.pick_fault_channel(cols, sub, 5)
    assert L.pick_fault_channel(["a"], {"a": "OTHER"}, 1) is None
    only_d = {L.pick_fault_channel(["b_avg", "d_avg"], {"b_avg": "GEARBOX", "d_avg": "COOLING"},
                                   e, exclude={"b"}) for e in range(20)}
    assert only_d == {1}                               # operating sensors are never corrupted


def test_window_ratios_and_sensorfault_table():
    prep = _toy_prepared()
    err = np.ones((400, 3))
    err[300:, 2] = 9.0
    r = L.window_ratios(err, prep, np.arange(300, 400))
    assert np.argmax(r) == 2 and r[2] == pytest.approx(9.0, rel=1e-6)
    import merge_results as M
    sf = pd.DataFrame([dict(kind="drift", base="ae_s0", label="normal", channel_rank=1,
                            area_rank=1, n_channels=50),
                       dict(kind="drift", base="ae_s0", label="normal", channel_rank=4,
                            area_rank=2, n_channels=50),
                       dict(kind="drift", base="ae_s0", label="anomaly", channel_rank=9,
                            area_rank=5, n_channels=50)])
    t = M.sensorfault_table(sf)
    row = t.iloc[0]
    assert row.n == 2 and row.channel_top1 == 0.5 and row.area_top1 == 0.5 and row.area_top3 == 1.0


# ------------------------------------------------------------- run D: architecture search

def test_autoencoder_widths_and_arch_configs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6)).astype(np.float32)
    fn, log = L.train_autoencoder(X[:200], X[200:], epochs=2, widths=(16, 8, 4), lr=3e-4)
    assert fn(X).shape == X.shape and len(log) == 2
    m = L._build_ae(6, widths=(16, 8, 4))
    assert m.enc[0].out_features == 16 and m.enc[4].out_features == 4 and m.dec[-1].out_features == 6
    assert len(L.ARCH_CONFIGS) == 6 and L.ARCH_CONFIGS[L.ARCH_REFERENCE] == ((256, 64, 16), 1e-3)


def _arch_rows():
    """Two configs on three farms: 'good' detects the farm-A fault, 'bad' does not."""
    rows = {}
    for key, hit in (("good", True), ("bad", False)):
        evs = []
        for farm, eid in (("A", 1), ("B", 2), ("C", 3)):
            n = 100 if (hit and farm == "A") else 0
            a = L.care_event(np.r_[np.zeros(50, bool), np.ones(n, bool), np.zeros(100 - n, bool)],
                             np.ones(150, bool), np.r_[np.zeros(50, bool), np.ones(100, bool)],
                             "anomaly")
            b = L.care_event(np.zeros(150, bool), np.ones(150, bool), np.zeros(150, bool), "normal")
            evs += [dict(a, farm=farm, event_id=eid), dict(b, farm=farm, event_id=eid + 10)]
        rows[key] = pd.DataFrame(evs)
    return rows


def test_arch_selection_helpers():
    import arch_select as A
    rows = _arch_rows()
    # the held-out farm never decides its own choice: for A, B and C carry no signal -> tie
    lofo = A.lofo_pick(rows, ["A", "B", "C"])
    assert lofo["B"] == "good" and lofo["C"] == "good"      # chosen on data that includes A
    assert lofo["A"] == "bad"                                # A's own win is invisible -> tie, sorted first
    orc = A.oracle_pick(rows, ["A", "B", "C"])
    assert orc["A"] == "good"
    ev = A.assemble(rows, lambda f, e: "good" if f == "A" else "bad")
    assert len(ev) == 6 and ev[ev.farm == "A"]["detected"].any()
    log = pd.DataFrame(dict(event_id=[1, 1, 2, 2],
                            base=["arch_s_hi_s0", "arch_l_hi_s0", "arch_s_hi_s0", "arch_l_hi_s0"],
                            epoch=0, train=1.0, val=[0.5, 0.4, 0.3, 0.6]))
    vf, vd = A.choose_by_val(A.best_val(log), {1: "A", 2: "A"})
    assert vd == {1: "arch_l_hi", 2: "arch_s_hi"} and vf["A"] in {"arch_s_hi", "arch_l_hi"}
    bt = A.paired_bootstrap(rows["good"], rows["bad"], n_boot=50)
    assert bt["diff"] > 0 and bt["ci_lo"] <= bt["diff"] <= bt["ci_hi"]


# ------------------------------------------------------------- run E: thermal model

def test_thermal_model_recovers_first_order_heating_and_flags_a_shift():
    rng = np.random.default_rng(0)
    n = 3000
    amb = 10 + 5 * np.sin(np.arange(n) / 500)
    p = np.clip(rng.random(n).cumsum() % 1.0, 0, 1)            # varying load fraction
    # simulated component: heats with P^2 through a 6-h lag, cools to ambient
    temp = amb + 30 * L.ewma(p ** 2, 36) + rng.normal(0, 0.1, n)
    prep = _toy_prepared()
    prep.fit_idx = np.arange(0, 2000)
    prep.op = np.column_stack([np.full(n, 8.0), p * 2000, p * 15, amb])
    F = L.thermal_inputs(prep)
    assert F.shape == (n, 12) and np.allclose(F[prep.fit_idx].mean(axis=0), 0, atol=1e-6)
    Y = temp[:, None].copy()
    Y[2500:, 0] += 3.0                                         # fault: 3 degC extra heating
    pred = L.fit_thermal(F, Y, prep.fit_idx)
    res = (Y[:, 0] - pred[:, 0]) ** 2
    assert res[2000:2500].mean() < 0.5                         # healthy, unseen rows: small error
    assert res[2500:].mean() > 5 * res[2000:2500].mean()       # the shift stands out


def test_temperature_channels_selects_component_averages():
    feats = pd.DataFrame(dict(description=["Ambient temperature", "Temperature oil in gearbox",
                                           "Generator bearing temperature", "Rotor speed"]),
                         index=["s0", "s1", "s2", "s3"])
    cols = ["s0_avg", "s1_avg", "s1_max", "s2_avg", "s3_avg"]
    sub = {"s0_avg": "ENVIRONMENT", "s1_avg": "GEARBOX", "s1_max": "GEARBOX",
           "s2_avg": "GENERATOR", "s3_avg": "ROTOR_DRIVETRAIN"}
    assert L.temperature_channels(cols, feats, sub) == [1, 3]
    assert L.temperature_channels(cols, feats, sub, exclude={"s2"}) == [1]


def test_complement_table_counts_either_rule():
    import merge_results as M
    n = 150
    win = np.r_[np.zeros(50, bool), np.ones(100, bool)]
    hit = np.r_[np.zeros(50), np.ones(100)].astype(np.float32)
    raw = []
    for eid, (a_hit, b_hit) in enumerate([(True, False), (False, True), (False, False)]):
        data = {"ids": np.arange(n), "eval_normal": np.ones(n, bool), "in_window": win,
                "ae_s0|cn_smooth": hit * a_hit, "thermal|cn_smooth": hit * b_hit}
        meta = dict(event_id=eid, farm="A", label="anomaly",
                    thresholds={"ae_s0|cn_smooth": 0.5, "thermal|cn_smooth": 0.5})
        raw.append((meta, data))
    data = {"ids": np.arange(n), "eval_normal": np.ones(n, bool), "in_window": np.zeros(n, bool),
            "ae_s0|cn_smooth": np.zeros(n, np.float32), "thermal|cn_smooth": np.zeros(n, np.float32)}
    raw.append((dict(event_id=9, farm="A", label="normal",
                     thresholds={"ae_s0|cn_smooth": 0.5, "thermal|cn_smooth": 0.5}), data))
    t = M.complement_table(raw).set_index("rule")
    assert t.loc["ae_s0", "detected"] == 1 and t.loc["thermal", "detected"] == 1
    assert t.loc["ae_s0 or thermal", "detected"] == 2
    assert t.loc["faults detected only by thermal", "detected"] == 1
    assert t.loc["faults detected by both", "detected"] == 0


def test_recent_rows_keeps_the_latest_fraction_in_order():
    idx = np.array([3, 5, 8, 13, 21, 34, 55, 89])
    assert L.recent_rows(idx, 0.25).tolist() == [55, 89]
    assert L.recent_rows(idx, 0.5).tolist() == [13, 21, 34, 55, 89][1:]
    assert L.recent_rows(idx, 0.01).tolist() == [89]           # never empty
    assert L.recent_rows(idx, 1.0).tolist() == idx.tolist()


def test_negative_selection_flags_points_outside_self():
    rng = np.random.default_rng(0)
    X_fit = rng.normal(size=(3000, 5)).astype(np.float32)
    X = np.vstack([rng.normal(size=(200, 5)), rng.normal(size=(200, 5)) + 6]).astype(np.float32)
    s = L.score_negative_selection(X_fit, X, seed=0, k=3, n_self=1000, n_det=300)
    assert s.shape == (400,) and np.isfinite(s).all()
    assert (s > 0).all() and np.median(s[:200]) < 1            # positive; healthy rows inside self
    assert np.median(s[200:]) > np.quantile(s[:200], 0.99)     # shifted rows beat a 99th-pct threshold
    assert (s[200:] > np.quantile(s[:200], 0.99)).mean() > 0.7
    s2 = L.score_negative_selection(X_fit, X, seed=0, k=3, n_self=1000, n_det=300)
    assert np.allclose(s, s2)                                 # deterministic for a seed


def test_benchmark_skips_a_failed_download_and_retries_it(tmp_path, monkeypatch, capsys):
    import run_benchmark as RB
    ev = pd.DataFrame(dict(event_id=[1, 2, 3])).set_index("event_id")
    monkeypatch.setattr(RB.L, "load_event_info", lambda d, f: ev.reset_index())
    monkeypatch.setattr(RB.L, "load_features", lambda d, f: pd.DataFrame())
    calls = []

    def fake_run_one(farm, events, feats, eid, a, sdir, t0):
        calls.append(eid)
        if eid == 2 and calls.count(2) == 1:
            raise OSError("503 Service Temporarily Unavailable")
        return True
    monkeypatch.setattr(RB, "run_one", fake_run_one)
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--farms", "A", "--out", str(tmp_path)])
    RB.main()
    assert calls == [1, 2, 3, 2]                     # 2 failed, the rest went on, 2 retried
    out = capsys.readouterr().out
    assert "FAILED" in out and "second pass over 1" in out and "still failed" not in out


def test_prepare_avg_only_drops_min_max_std():
    n = 300
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"time_stamp": pd.date_range("2023-01-01", periods=n, freq="10min"),
                       "id": np.arange(n), "asset_id": 1,
                       "train_test": np.where(np.arange(n) < 200, "train", "prediction"),
                       "status_type_id": 0,
                       "s1_avg": rng.normal(size=n), "s1_max": rng.normal(size=n),
                       "s1_min": rng.normal(size=n), "s1_std": rng.normal(size=n),
                       "s2_avg": rng.normal(size=n), "sensor_44": rng.normal(size=n)})
    feats = pd.DataFrame(dict(description=["a", "b", "c"], is_angle=False, is_counter=False),
                         index=["s1", "s2", "sensor_44"])
    full = L.prepare(df, feats, farm="C")
    avg = L.prepare(df, feats, farm="C", avg_only=True)
    assert set(full.columns) == {"s1_avg", "s1_max", "s1_min", "s1_std", "s2_avg", "sensor_44"}
    assert set(avg.columns) == {"s1_avg", "s2_avg", "sensor_44"}


def test_farm_file_finds_an_attached_copy_without_downloading(tmp_path, monkeypatch):
    nested = tmp_path / "care-to-compare" / "CARE_To_Compare" / "Wind Farm B" / "datasets"
    nested.mkdir(parents=True)
    (nested / "7.csv").write_text("x")
    monkeypatch.setattr(L, "fetch_member", lambda *a, **k: pytest.fail("must not download"))
    assert L.farm_file("datasets/7.csv", str(tmp_path), "B") == str(nested / "7.csv")
    flat = tmp_path / "Wind Farm A" / "datasets"
    flat.mkdir(parents=True)
    (flat / "0.csv").write_text("x")
    assert L.farm_file("datasets/0.csv", str(tmp_path), "A") == str(flat / "0.csv")


def test_farm_file_finds_a_deeply_nested_kaggle_copy(tmp_path, monkeypatch):
    farm = tmp_path / "datasets" / "owner" / "care" / "CARE_To_Compare" / "CARE_To_Compare" / "Wind Farm C"
    (farm / "datasets").mkdir(parents=True)
    (farm / "event_info.csv").write_text("x")
    (farm / "datasets" / "3.csv").write_text("x")
    monkeypatch.setattr(L, "fetch_member", lambda *a, **k: pytest.fail("must not download"))
    assert L.farm_file("datasets/3.csv", str(tmp_path), "C") == str(farm / "datasets" / "3.csv")
    assert L.farm_file("event_info.csv", str(tmp_path), "C") == str(farm / "event_info.csv")


def test_best_val_ignores_detectors_outside_the_search():
    import arch_select as A
    log = pd.DataFrame(dict(event_id=[1, 1, 1], base=["arch_s_hi_s0", "arch_l_hi_s0", "ae_avg_s0"],
                            epoch=0, train=1.0, val=[0.5, 0.4, 0.1]))
    bv = A.best_val(log)
    assert set(bv["config"]) == {"arch_s_hi", "arch_l_hi"}
    assert A.choose_by_val(bv, {1: "A"})[1] == {1: "arch_l_hi"}


# ------------------------------------------------------------------ journal runs H-K

def test_mahalanobis_flags_a_broken_correlation_that_per_channel_scores_miss():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(5000, 1))
    X_fit = np.hstack([z, z + 0.05 * rng.normal(size=(5000, 1))]).astype(np.float32)
    healthy = np.array([[1.0, 1.0]], np.float32)
    broken = np.array([[1.0, -1.0]], np.float32)       # each value normal, the pair is not
    s = L.score_mahalanobis(X_fit, np.vstack([healthy, broken]))
    assert s.shape == (2,) and np.isfinite(s).all()
    assert s[1] > 50 * s[0]


def test_cal_rank_is_the_calibration_cdf():
    cal = np.array([1.0, 2.0, 3.0, 4.0])
    assert L.cal_rank(np.array([0.5, 2.0, 2.5, 9.0]), cal).tolist() == [0.0, 0.5, 0.5, 1.0]
    assert np.isnan(L.cal_rank(np.array([1.0]), np.array([]))).all()


def test_fuse_scores_averages_ranks_and_ignores_scale():
    rng = np.random.default_rng(1)
    cal_a, cal_b = rng.normal(size=1000), 1000 * rng.normal(size=1000)
    test_a, test_b = np.array([0.0, 5.0]), np.array([0.0, 5000.0])
    fused, fused_cal = L.fuse_scores([(test_a, cal_a), (test_b, cal_b)])
    assert fused_cal.shape == (1000,) and 0 <= fused_cal.min() and fused_cal.max() <= 1
    assert abs(fused[0] - 0.5) < 0.05 and fused[1] == 1.0
    assert fused[1] > np.quantile(fused_cal, 0.99)


def test_adaptive_alarm_adds_gamma_to_the_expected_score():
    score, expected = np.array([1.0, 1.25, 2.0]), np.array([1.0, 1.0, 1.0])
    assert L.adaptive_alarm(score, expected, 0.2).tolist() == [False, True, True]
    assert L.adaptive_alarm(score, expected, 1.5).tolist() == [False, False, False]


def test_transformer_autoencoder_scores_every_row_causally_and_sees_a_shift():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 6)).astype(np.float32)
    X[1100:] += 4.0
    score, log = L.train_transformer_autoencoder(X, np.arange(0, 800), np.arange(800, 1000),
                                                 seed=0, epochs=3, batch=128)
    assert score.shape == (1200,) and np.isfinite(score).all() and len(log) >= 1
    assert np.median(score[1100:]) > 3 * np.median(score[:1000])
    X2 = X.copy()
    X2[1150:] += 10.0                           # changing later rows leaves earlier scores alone
    s2, _ = L.train_transformer_autoencoder(X2, np.arange(0, 800), np.arange(800, 1000),
                                            seed=0, epochs=3, batch=128)
    assert np.allclose(score[:1150], s2[:1150], rtol=1e-4, atol=1e-6)


def _synthetic_event(n=1600, fault_from=1450):
    rng = np.random.default_rng(3)
    wind = rng.uniform(3, 15, n)
    df = pd.DataFrame({"time_stamp": pd.date_range("2023-01-01", periods=n, freq="10min"),
                       "id": np.arange(n), "asset_id": 7,
                       "train_test": np.where(np.arange(n) < 1300, "train", "prediction"),
                       "status_type_id": 0})
    op = L.OPERATING["C"]                       # the farm-C operating channels prepare() uses
    df[op["wind"]] = wind
    df[op["power"]] = np.clip(wind - 3, 0, None) ** 3
    df[op["rotor"]] = 0.8 * wind + rng.normal(scale=0.1, size=n)
    df[op["ambient"]] = 10 + rng.normal(size=n)
    for i in range(6):
        df[f"s{i}_avg"] = wind * (i + 1) + rng.normal(size=n)
    df.loc[fault_from:, "s2_avg"] += 25.0
    names = [f"s{i}" for i in range(6)] + [L.base_sensor(c) for c in op.values()]
    feats = pd.DataFrame(dict(description=[f"sensor {k}" for k in names], is_angle=False,
                              is_counter=False), index=names)
    ev = pd.Series(dict(event_id=9, event_label="anomaly", event_start_id=fault_from,
                        event_end_id=n - 1, asset=7))
    return df, feats, ev


@pytest.mark.parametrize("mode", ["extra", "transformer"])
def test_new_benchmark_modes_store_scores_thresholds_and_turbine(monkeypatch, mode):
    import types
    import run_benchmark as RB
    df, feats, ev = _synthetic_event()
    monkeypatch.setattr(RB.L, "load_dataset", lambda e, d, f: df.copy())
    a = types.SimpleNamespace(data_dir="unused", epochs=2)
    fn = RB.run_dataset_extra if mode == "extra" else RB.run_dataset_transformer
    (store, meta), logs, timing = fn(9, "C", ev, feats, a)
    base = "mahal" if mode == "extra" else "transformer_s0"
    assert meta["asset"] == 7 and meta["label"] == "anomaly"
    for var in L.VARIANTS:
        key = f"{base}|{var}"
        assert key in meta["thresholds"] and len(store[key]) == len(store["ids"])
        assert len(store[key + "@cal"]) > 0
    assert len(timing) == (1 if mode == "extra" else 3)
    if mode == "extra":                          # the injected fault crosses the threshold
        thr = meta["thresholds"]["mahal|raw"]
        assert (store["mahal|raw"][store["in_window"]] > thr).mean() > 0.9


# ------------------------------------------------------------------ run J: the authors' detector

def test_paper_earliness_weight_stays_flat_for_the_first_half():
    w14, w12 = L.earliness_weights(101), L.earliness_weights(101, L.EARLINESS_FLAT_PAPER)
    assert w14[40] < 1.0 and w12[40] == 1.0 and w12[49] == 1.0
    assert w12[-1] == 0.0 and np.isclose(w12[75], 0.5)
    pred = np.zeros(101, bool)
    pred[30:60] = True
    ones = np.ones(101, bool)
    late = L.care_event(pred, ones, ones, "anomaly", flat=L.EARLINESS_FLAT_PAPER)["earliness"]
    assert late > L.care_event(pred, ones, ones, "anomaly")["earliness"]


def test_efd_tasks_train_own_settings_first_and_use_the_published_seeds():
    import run_efd as J
    tasks = J.make_tasks([("A", 1), ("C", 4)], 3)
    assert [t[2] for t in tasks] == [("A",), ("C",), ("B", "C"), ("A", "B")]
    pub = pd.read_csv(os.path.join(J.CONFIG_DIR, "published_runs.csv"))
    assert len(pub) == 950
    assert (pub.seed == [J.seed_for(e, r) for e, r in zip(pub.event_id, pub.run)]).all()


def test_efd_farm_c_training_filter():
    import run_efd as J
    x = pd.DataFrame({"status_type_id": [0, 0, 0, 2], J.WIND_C: [8, 1, 8, 8.],
                      J.POWER_C: [5, 5, 0, 5.]})
    assert J.training_rows(x, "C").tolist() == [True, False, False, False]
    assert J.training_rows(x, "A").tolist() == [True, True, True, False]


def test_efd_deletes_only_files_it_downloaded(tmp_path, monkeypatch):
    import run_efd as J
    csv = tmp_path / "1.csv"
    stub = type("C", (), {"load_event_dataset": lambda s, **k: ("train", "test")})()
    monkeypatch.setattr(J.L, "farm_file", lambda *a: str(csv))
    for downloads in (False, True):
        csv.write_text("id;time_stamp;train_test;status_type_id\n5;2023-01-01;prediction;0\n"
                       "1;2022-01-01;train;0\n")
        out = tmp_path / str(downloads)
        monkeypatch.setattr(J, "_S", dict(out=str(out), data_dir="x", c2c=stub,
                                          downloads=downloads))
        assert J.load_event("A", 1)[2]["id"].tolist() == [5]
        assert csv.exists() is not downloads
    assert J.has_local_copy(str(tmp_path))
    (tmp_path / J.MARK).touch()
    assert not J.has_local_copy(str(tmp_path))


def _efd_events(good):
    """good[(farm, cfg)] = share of the fault window that settings cfg flag on that farm."""
    rows, eid = [], 0
    for farm in "ABC":
        for label in ("anomaly", "normal", "anomaly", "normal"):
            for cfg in "ABC":
                win = np.ones(400, bool)
                pred = np.zeros(400, bool)
                if label == "anomaly":
                    pred[:int(400 * good[farm, cfg])] = True
                rows.append(dict(event_id=eid, farm=farm, cfg=cfg, run=1, gamma=-1.0, steps=72,
                                 **L.care_event(pred, win, win, label)))
            eid += 1
    return pd.DataFrame(rows)


def test_efd_transfer_never_looks_at_the_held_out_farm():
    import efd_tables as T
    good = {(f, c): 0.3 for f in "ABC" for c in "ABC"}
    good["A", "A"] = good["A", "B"] = 1.0          # B's settings look perfect on farm A ...
    good["B", "C"] = good["C", "C"] = 0.5          # ... but C's are better on farms B and C
    ev = _efd_events(good)
    assert T.choose(ev, "A", "transfer")[0] == "C"
    assert T.choose(ev, "A", "oracle")[0] in "AB"
    assert T.choose(ev, "A", "own")[0] == "A"
    t = T.protocol_table(ev).set_index(["protocol", "farm"])["care"]
    assert t["transfer", "A"] < t["own", "A"] <= t["oracle", "A"]


def test_efd_unfinished_settings_are_left_out():
    import efd_tables as T
    ev = _efd_events({(f, c): 0.5 for f in "ABC" for c in "ABC"})
    cut = ev[~((ev.farm == "C") & (ev.cfg == "A") & (ev.event_id == ev.event_id.max()))]
    assert set(T.protocol_table(ev).protocol) == {"own", "transfer", "transfer+", "oracle"}
    assert set(T.protocol_table(cut).protocol) == {"own"}


def test_result_tables_accept_the_timing_files_of_runs_h_and_k(tmp_path):
    """Runs H and K store one combined fit + scoring time; the results step must not fail."""
    import subprocess
    sdir = tmp_path / "in" / "scores"
    sdir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i, (farm, label) in enumerate([("A", "anomaly"), ("A", "normal"), ("B", "anomaly"),
                                       ("B", "normal")]):
        store, thr = dict(ids=np.arange(300), eval_normal=np.ones(300, bool),
                          in_window=np.ones(300, bool)), {}
        for v in L.VARIANTS:
            k = f"mahal|{v}"
            store[k], store[k + "@cal"], thr[k] = rng.random(300), rng.random(200), 0.5
        np.savez(sdir / f"{farm}_{i}.npz", **store)
        import json
        (sdir / f"{farm}_{i}.json").write_text(json.dumps(
            dict(event_id=i, farm=farm, label=label, thresholds=thr)))
    pd.DataFrame(dict(event_id=[0], farm=["A"], n_features=[5], detector=["mahalanobis"],
                      fit_score_s=[1.5])).to_csv(tmp_path / "in" / "timing.csv", index=False)
    script = os.path.join(os.path.dirname(L.__file__), "merge_results.py")
    r = subprocess.run([sys.executable, script, "--inputs", str(tmp_path / "in"), "--out",
                        str(tmp_path / "out")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert pd.read_csv(tmp_path / "out" / "timing.csv")["fit_score_s"].iloc[0] == 1.5


# ------------------------------------------------------- fusion and leave-one-turbine-out

def _stored_scores(n=600):
    """Four turbines, one fault and one normal dataset each; every detector sees the fault."""
    rng, raw, eid = np.random.default_rng(0), [], 0
    for farm, asset in (("A", 1), ("A", 2), ("B", 1), ("C", 1)):
        for label in ("anomaly", "normal"):
            data = dict(ids=np.arange(n), eval_normal=np.ones(n, bool),
                        in_window=np.arange(n) >= 300)
            thr = {}
            for base, scale in (("ae_s0", 1), ("ae_s1", 1), ("pca", 50), ("lstm_s0", 1),
                                ("lstm_s1", 1), ("mahal", 1e4)):
                for v in L.VARIANTS:
                    s, k = scale * rng.random(n), f"{base}|{v}"
                    if label == "anomaly":
                        s[300:] += scale
                    data[k], data[k + "@cal"] = s, scale * rng.random(500)
                    thr[k] = float(np.quantile(data[k + "@cal"], 0.99))
            raw.append((dict(event_id=eid, farm=farm, asset=asset, label=label, thresholds=thr),
                        data))
            eid += 1
    return raw


def test_fusion_needs_every_part_and_gives_a_working_detector():
    import offline_extra as O
    raw = _stored_scores()
    assert O.add_fusion(raw) == 8 * 3 * 2                   # datasets x variants x seeds
    care, _ = O.tables(raw)
    f = care[(care.method == "fused") & (care.tuning == "fixed")]
    assert len(f) == 6 and (f.detected == 4).all() and (f.false_alarms == 0).all()
    for _, d in raw:
        for v in L.VARIANTS:
            d.pop(f"mahal|{v}")
    assert O.add_fusion(raw) == 0


def test_leave_one_turbine_out_ignores_the_held_out_turbine():
    import offline_extra as O
    rows = []
    for t in ("A-1", "A-2", "B-1"):
        for q in (0.95, 0.99):
            good = (q == 0.95) if t == "A-1" else (q == 0.99)
            for label in ("anomaly", "normal"):
                win = np.ones(300, bool)
                pred = np.full(300, label == "anomaly" and good)
                rows.append(dict(turbine=t, q=q, steps=72, **L.care_event(pred, win, win, label)))
    sel = O.loto_select(pd.DataFrame(rows))
    assert sel[sel.turbine == "A-1"].q.unique().tolist() == [0.99]      # its own best is 0.95


def test_turbine_id_survives_the_merge_with_older_runs(tmp_path):
    import json
    import merge_results as M
    base = dict(event_id=3, farm="A", label="normal")
    arr = dict(ids=np.arange(5), eval_normal=np.ones(5, bool), in_window=np.ones(5, bool))
    for run, meta in (("a", {}), ("h", {"asset": 21})):
        d = tmp_path / run / "scores"
        d.mkdir(parents=True)
        (d / "A_3.json").write_text(json.dumps(dict(base, thresholds={f"{run}|raw": 1.0}, **meta)))
        np.savez(d / "A_3.npz", **arr, **{f"{run}|raw": np.zeros(5)})
    (meta, data), = M.load_raw([str(tmp_path / "a"), str(tmp_path / "h")])
    assert meta["asset"] == 21 and set(meta["thresholds"]) == {"a|raw", "h|raw"}


# ------------------------------------------------------------------ journal analyses

def test_criticality_vectorised_matches_the_loop():
    def loop(anomaly, normal):
        c, v = np.zeros(len(anomaly), np.int32), 0
        for i, (a, n) in enumerate(zip(anomaly, normal)):
            if n:
                v = v + 1 if a else max(v - 1, 0)
            c[i] = v
        return c
    rng = np.random.default_rng(5)
    for _ in range(100):
        m = int(rng.integers(0, 300))
        a, n = rng.random(m) < rng.random(), rng.random(m) < 0.9
        assert np.array_equal(loop(a, n), L.criticality(a, n))


def test_regimes_follow_each_turbines_own_rated_power():
    import journal_analysis as J
    assert list(J.regime_of(np.array([0, 50, 100, 899, 900, 2000]), 1000)) == [0, 0, 1, 1, 2, 2]
    assert list(J.regime_of(np.array([0.05, 0.5, 0.95]), 1.0)) == [0, 1, 2]


def _journal_scores(n=900):
    rng, raw = np.random.default_rng(2), []
    for eid, (farm, label) in enumerate((("A", "anomaly"), ("A", "normal"),
                                         ("B", "anomaly"), ("B", "normal"))):
        power = np.r_[np.full(n // 3, 50.0), np.full(n // 3, 500.0), np.full(n - 2 * (n // 3), 990.0)]
        data = dict(ids=np.arange(n), eval_normal=np.ones(n, bool),
                    in_window=np.arange(n) >= 600, op=np.c_[np.zeros(n), power, np.zeros((n, 2))],
                    time_s=np.arange(n) * 600)
        thr = {}
        for v in L.VARIANTS:
            s = rng.random(n)
            if label == "anomaly":
                s[600:] += 2.0
            data[f"ae_s0|{v}"], data[f"ae_s0|{v}@cal"] = s, rng.random(500)
            thr[f"ae_s0|{v}"] = float(np.quantile(data[f"ae_s0|{v}@cal"], 0.99))
        raw.append((dict(event_id=[0, 1, 53, 3][eid], farm=farm, label=label, p_rated=1000.0,
                         thresholds=thr), data))
    return raw


def test_journal_lead_time_energy_and_regimes():
    import journal_analysis as J
    raw = _journal_scores()
    keys = J.score_keys(raw)
    ev = J.event_rows(raw, keys)
    f = ev[(ev.label == "anomaly") & (ev.variant == "raw")]
    assert f["detected"].all()
    # alarm after 72 flagged rows from row 600: lead = (899 - 671) / 6 h, all at 99 % load
    assert np.allclose(f["lead_h"], (899 - 671) / 6)
    assert np.allclose(f["energy_at_risk_flh"], 0.99 * (899 - 671 + 1) / 6)
    lt = J.leadtime_table(ev)
    row = lt[(lt.variant == "raw") & (lt.farm == "all") & (lt.lead_requirement_h == 24)].iloc[0]
    assert row["faults_meeting"] == 2 and row["false_alarms"] == 0
    rows, pooled = J.regime_rows(raw, keys)
    reg, dist = J.regime_table(rows, pooled)
    r = reg[(reg.variant == "raw") & (reg.farm == "all")].set_index("regime")
    assert r.loc[J.REGIMES[2], "fault_flag_rate"] == 1.0 and r.loc[J.REGIMES[2], "auc"] > 0.99
    assert r.loc[J.REGIMES[2], "fault_alarm_onsets"] == 2
    assert np.isnan(r.loc[J.REGIMES[0], "auc"])          # no fault rows at low load here
    wo = J.workorder_table(J.workorder_rows(raw, keys))
    assert set(wo["gate_h"]) == set(J.GATES)
    cat = J.category_table(ev, {})
    assert set(cat["category"]) == {"GENERATOR", "ROTOR_DRIVETRAIN"}


def test_transfer_run_end_to_end_on_synthetic_farms(tmp_path):
    import subprocess
    sys.path.insert(0, os.path.dirname(__file__))
    import fake_care
    data = fake_care.make(str(tmp_path / "data"))
    script = os.path.join(os.path.dirname(L.__file__), "run_transfer.py")
    r = subprocess.run([sys.executable, script, "--data-dir", data, "--out", str(tmp_path / "t"),
                        "--epochs", "1", "--seeds", "1"], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    care = pd.read_csv(tmp_path / "t" / "tables" / "transfer_care.csv")
    days = (7, 14, 30, 60)
    assert set(care["setting"]) == {"own", "fleet_same", "transfer_cal", "transfer_cold",
                                    *(f"{k}_d{n}" for k in ("own", "fleet_same", "transfer")
                                      for n in days)}
    assert set(care[care.setting == "fleet_same"]["target"]) == {"A", "B", "C"}
    cross = care[care.setting.str.startswith("transfer")]
    assert not (cross["source"].str.split("+").apply(set)
                .combine(cross["target"], lambda s, t: t in s)).any()
    att = pd.read_csv(tmp_path / "t" / "tables" / "transfer_attribution.csv")
    assert len(att) and att["top3"].between(0, 1).all()


def test_efd_worker_setup_error_is_reported_not_raised():
    import run_efd as E
    E._S.clear()
    E._S["init_error"] = "Traceback ... ImportError: boom"
    farm, eid, cfgs, n, secs, err = E.run_task(("A", 0, ("A",), (1,)))
    assert n == 0 and "worker setup failed" in err and "boom" in err
    E._S.clear()


def test_efd_clears_the_notebook_matplotlib_backend(monkeypatch):
    import importlib
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    import run_efd
    importlib.reload(run_efd)
    assert os.environ["MPLBACKEND"] == "Agg" and os.environ["KERAS_BACKEND"] == "tensorflow"
