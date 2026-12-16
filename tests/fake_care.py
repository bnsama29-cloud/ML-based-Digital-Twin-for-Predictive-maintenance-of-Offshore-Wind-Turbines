"""A small synthetic copy of the CARE-to-Compare layout (three farms, two turbines each, faults
and normal periods), so the whole journal pipeline can be smoke-tested without the real data.

    python tests/fake_care.py /tmp/fake_care

Not a model of any real turbine: temperatures follow ambient plus a lagged load term, and each
fault is a slow drift of the channels of its plant area during the event window.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
import wtpm_lib as L  # noqa: E402

AREA_SENSORS = {   # plant area -> description of its channels (matched by SUBSYSTEM_RULES)
    "GENERATOR": "Temperature generator bearing",
    "GEARBOX": "Gearbox oil temperature",
    "PITCH_HUB": "Pitch motor temperature axis 1",
    "ELECTRICAL": "Converter temperature",
    "COOLING": "Cooling water outlet temperature",
    "ROTOR_DRIVETRAIN": "Rotor bearing temperature",
    "NACELLE_TOWER": "Nacelle temperature",
}
FARMS = {  # farm -> (rated power in its own units, channels per area, events)
    "A": (2000.0, 1, [(0, "anomaly", 1, "GENERATOR"), (72, "anomaly", 2, "GEARBOX"),
                      (1, "normal", 1, None), (2, "normal", 2, None)]),
    "B": (3600.0, 2, [(53, "anomaly", 1, "ROTOR_DRIVETRAIN"), (34, "anomaly", 2, "ELECTRICAL"),
                      (3, "normal", 1, None), (4, "normal", 2, None)]),
    "C": (1.0, 3, [(55, "anomaly", 1, "PITCH_HUB"), (81, "anomaly", 2, "ELECTRICAL"),
                   (6, "normal", 1, None), (8, "normal", 2, None)]),
}
TRAIN_DAYS, PRED_DAYS, EVENT_DAYS = 60, 15, 7


def make(root: str, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    for farm, (rated, per_area, events) in FARMS.items():
        d = os.path.join(root, "CARE_To_Compare", f"Wind Farm {farm}")
        os.makedirs(os.path.join(d, "datasets"), exist_ok=True)
        op = L.OPERATING[farm]
        names, descs = [], []
        for base, desc in ((L.base_sensor(op["wind"]), "Wind speed"),
                           (L.base_sensor(op["power"]), "Active power"),
                           (L.base_sensor(op["rotor"]), "Rotor speed rpm"),
                           (L.base_sensor(op["ambient"]), "Ambient temperature")):
            names.append(base)
            descs.append(desc)
        area_cols = {}
        k = 900
        for area, desc in AREA_SENSORS.items():
            for j in range(per_area):
                names.append(f"sensor_{k}")
                descs.append(f"{desc} {j + 1}")
                area_cols.setdefault(area, []).append(f"sensor_{k}")
                k += 1
        pd.DataFrame(dict(sensor_name=names, statistics_type="average,std_dev",
                          description=descs, unit="", is_angle=False,
                          is_counter=False)).to_csv(os.path.join(d, "feature_description.csv"),
                                                    sep=";", index=False)
        n_tr, n_pr = TRAIN_DAYS * 144, PRED_DAYS * 144
        n = n_tr + n_pr
        info = []
        for eid, label, asset, area in events:
            t = pd.date_range("2022-01-01", periods=n, freq="10min") + pd.Timedelta(days=eid)
            hour = np.arange(n) / 6.0
            wind = np.clip(8 + 3 * np.sin(hour / 37) + rng.normal(0, 2, n), 0, 25)
            load = np.clip((wind - 3) / 9, 0, 1) ** 3
            df = pd.DataFrame({"time_stamp": t.strftime("%Y-%m-%d %H:%M:%S"),
                               "asset_id": asset, "id": np.arange(n),
                               "train_test": np.where(np.arange(n) < n_tr, "train", "prediction"),
                               "status_type_id": 0})
            amb = 10 + 5 * np.sin(hour / 24 / 30) + rng.normal(0, 0.5, n)
            df[op["wind"]] = wind
            df[op["power"]] = load * rated
            df[op["rotor"]] = 14 * np.clip(wind / 12, 0, 1) + rng.normal(0, 0.2, n)
            df[op["ambient"]] = amb
            lagged = pd.Series(load).ewm(span=12).mean().to_numpy()
            ev_start = n - EVENT_DAYS * 144
            for ar, cols in area_cols.items():
                for c in cols:
                    x = amb + 30 * lagged + rng.normal(0, 0.7, n)
                    if area == ar:
                        x[ev_start:] += np.linspace(0, 12, n - ev_start)
                    df[c + "_avg"] = x
                    df[c + "_std"] = np.abs(rng.normal(0.5, 0.1, n))
            df.loc[rng.choice(n_tr, 50, replace=False), "status_type_id"] = 4
            df.to_csv(os.path.join(d, "datasets", f"{eid}.csv"), sep=";", index=False)
            info.append(dict(asset=asset, event_id=eid, event_label=label,
                             event_start=t[ev_start], event_end=t[n - 1],
                             event_start_id=ev_start, event_end_id=n - 1,
                             event_description=area or ""))
        pd.DataFrame(info).to_csv(os.path.join(d, "event_info.csv"), sep=";", index=False)
    return root


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "fake_care"))
