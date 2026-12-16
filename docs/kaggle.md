> **Journal runs:** see [`journal_runs.md`](journal_runs.md) and `notebooks/journal/`. This page
> documents the conference runs A-K.

# Running the full experiment on Kaggle

The main study is two notebook runs: **run A** (all detectors, case studies, result tables)
and **run B** (LSTM autoencoder and compute-time measurements); run B can run in parallel on a
second account. The follow-up experiments in the paper come from **run C** (alarm rules, NBM,
sensor faults), **run E** (thermal model, negative selection, history length) and **run G**
(architecture search and average-value-only detectors; it supersedes runs D and F), described
further down. Each run downloads only the files it needs from
Zenodo and ends with a zip in the Output tab.

| | Run A | Run B |
|---|---|---|
| Detectors | AE ×3 seeds, AE without idle filter, conditional AE ×3, sigmoid-output AE, Isolation Forest ×3, PCA, 3σ | LSTM AE ×3 seeds |
| Extra | robustness tests, two case studies | fit/score time of every detector |
| Measured time (T4 GPU) | 5.3 h | 4.8 h |
| Output | `results_v3.zip`, `results_v3_scores.zip` | `results_v3_lstm.zip`, `results_v3_lstm_scores.zip` |

A 10-hour guard stops new datasets from starting late, so the tables and the zip are always
written before Kaggle's 12-hour limit.

## Run C: polish experiments (optional, one notebook)
Adds three experiments on all 95 datasets, with every setting fixed in advance:

- **Alarm rules:** EWMA (6 h span) and CUSUM (one-sided, k = 0.5 robust s.d. of the C_b score)
  as alternatives to the 6 h median, for every detector; threshold and counter unchanged.
- **Condition model (NBM):** an MLP 4-64-256-d that predicts every channel from the four
  operating conditions (3 seeds), scored and attributed like the AE.
- **Sensor faults:** in the prediction window one channel drifts to +3 s.d., freezes, or its
  whole plant area drops out (imputed with the training median); AE seed 0 and NBM seed 0
  rescore without retraining. The channel is drawn with the event id as seed, never an
  operating-condition sensor.

```python
!python pipeline/run_all.py --detectors polish --data-dir /tmp/care --out /tmp/results_c --zip /kaggle/working/results_v4.zip
```
Output: `results_v4.zip` (tables) and `results_v4_scores.zip`. New tables: `sensorfault.csv`,
`attribution_nbm.csv`; the alarm rules appear as variants `raw_ewma`, `raw_cusum`, `cn_ewma`,
`cn_cusum` in `care.csv`, `lofo.csv` and `bootstrap.csv`.

## Run D: per-farm architecture search (optional, one notebook)
The AE in six configurations fixed in advance (sizes 128-32-8, 256-64-16, 512-128-32 x learning
rates 1e-3, 3e-4; seed 0) on all 95 datasets. `arch_select.py` then compares a single fixed
configuration with a label-free choice per farm and per dataset (lowest validation loss), a choice
made on the two other farms (configuration alone, or jointly with threshold quantile and counter),
and an in-sample per-farm oracle that serves only as a ceiling.

```python
!python pipeline/run_all.py --detectors arch --data-dir /tmp/care --out /tmp/results_d --zip /kaggle/working/results_v5.zip
```
Output: `results_v5.zip` with `tables/arch_search.csv`, `arch_bootstrap.csv`, `arch_val_loss.csv`
(about 6.5 h on a T4).

## Run E: physics-structured thermal model (optional, one notebook)
Every component temperature channel (average values, not ambient, not an operating input) is
modelled as a first-order thermal network: ambient temperature, load fraction p, p^2 (copper
losses) and rotor-speed fraction, each also through 1 h and 6 h first-order lags, fitted by
ridge least squares on healthy fit rows. Its squared residuals give a fault score and a
plant-area attribution, compared with the AE (seed 0) on the same channels and with an
"either" rule (AE or thermal). The same run trains the AE on only the most recent 25 % and 50 %
of the fit rows (`ae_hist25`, `ae_hist50`) to show how much healthy history is needed, and an
immune-inspired negative-selection detector (`nsa`, V-detector of Ji and Dasgupta, GECCO 2004)
on 10 PCA components, 3 seeds.

```python
!python pipeline/run_all.py --detectors thermal --data-dir /tmp/care --out /tmp/results_e --zip /kaggle/working/results_v6.zip
```
Output: `results_v6.zip` with `care.csv` (methods `ae`, `thermal`, `ae_temp`),
`attribution_thermal.csv`, `attribution_ae_temp.csv`, `complement.csv` (about 3.5-4 h on a T4).

## Run F / run G: average values only (+ architecture search)
The dataset authors list the min / max / std statistics as unreliable (Zenodo record, "Known Data
Issues"). Run F (`--detectors avg`) repeats AE, IF (3 seeds each), PCA and 3-sigma on average
values only; run G (`--detectors final`) does run F and run D (architecture search) together on
every dataset, so one run covers both.

```python
!python pipeline/run_all.py --detectors final --data-dir /tmp/care --out /tmp/results_g --zip /kaggle/working/results_v7.zip
```

## Journal runs H, J and K
One notebook with **one cell** per Kaggle account; the three can run at the same time.
Settings → **Internet on**, then **Save Version → Save & Run All (Commit)**. The tests must
report all passed (80 tests since the journal version). Each run ends with two zips in the Output tab; both are needed, because the
fusion and the leave-one-turbine-out tuning are computed afterwards from the `_scores` zip.

| Run | What it answers | Accelerator | Output |
|---|---|---|---|
| H | Mahalanobis distance (the strongest baseline of Haneef et al. 2026); turbine ids | None (CPU) | `results_v8*.zip` |
| J | The benchmark authors' detector with their own published settings and seeds, and with settings taken from the other farms only | None (CPU) | `results_v9*.zip` |
| K | Transformer AE, 3 seeds, same windows as the LSTM AE | GPU T4 | `results_v10*.zip` |

### Run H
```python
!pip -q install remotezip
!rm -rf /tmp/repo && git clone -q --depth 1 https://github.com/bnsama29-cloud/ML-based-Digital-Twin-for-Predictive-maintenance-of-Offshore-Wind-Turbines.git /tmp/repo
!cd /tmp/repo && python -m pytest -q tests
!cd /tmp/repo && python pipeline/run_all.py --detectors extra --data-dir /kaggle/input --out /tmp/results_h --zip /kaggle/working/results_v8.zip

from IPython.display import FileLink, display
for f in ("results_v8.zip", "results_v8_scores.zip"):
    display(FileLink(f))
```

### Run J
energy-fault-detector 0.8.1 does not support Python 3.13, so the run gets its own Python 3.11.
```python
!pip -q install remotezip
!rm -rf /tmp/repo && git clone -q --depth 1 https://github.com/bnsama29-cloud/ML-based-Digital-Twin-for-Predictive-maintenance-of-Offshore-Wind-Turbines.git /tmp/repo
!cd /tmp/repo && python -m pytest -q tests
!pip -q install uv && uv venv -q --python 3.11 /tmp/efd && uv pip install -q --python /tmp/efd/bin/python energy-fault-detector==0.8.1 remotezip
# quick check on four real datasets first; the long run starts only if it succeeds
!cd /tmp/repo && /tmp/efd/bin/python pipeline/run_efd.py --runs 1 --events 10 21 7 44 --data-dir /kaggle/input --out /tmp/test_j --zip /tmp/test_j.zip && grep -q 'failed steps: none' /tmp/test_j/RUN_INFO.txt && /tmp/efd/bin/python pipeline/run_efd.py --data-dir /kaggle/input --out /tmp/results_j --zip /kaggle/working/results_v9.zip

from IPython.display import FileLink, display
for f in ("results_v9.zip", "results_v9_scores.zip"):
    display(FileLink(f))
```
`tables/efd_reproduction.csv` compares runs 1-3 with the authors' published results of the same
seeds; check it before using any other number of this run.

### Run K
```python
!pip -q install remotezip
!rm -rf /tmp/repo && git clone -q --depth 1 https://github.com/bnsama29-cloud/ML-based-Digital-Twin-for-Predictive-maintenance-of-Offshore-Wind-Turbines.git /tmp/repo
!cd /tmp/repo && python -m pytest -q tests
!cd /tmp/repo && python pipeline/run_all.py --detectors transformer --data-dir /kaggle/input --out /tmp/results_k --zip /kaggle/working/results_v10.zip

from IPython.display import FileLink, display
for f in ("results_v10.zip", "results_v10_scores.zip"):
    display(FileLink(f))
```

### Afterwards: fusion and leave-one-turbine-out tuning
```bash
python pipeline/offline_extra.py --inputs A/results_v3/benchmark B/results_v3_lstm/benchmark \
    H/results_v8/benchmark K/results_v10/benchmark --out results/journal
```

## Using an attached copy of the data instead of Zenodo
Since December 2026 Zenodo answers Kaggle's partial downloads with 403 Forbidden, so runs H, J and K
read an attached copy: make one private Kaggle dataset from `CARE_To_Compare.zip`, share it with the
other accounts, attach it (Add Input) and pass `--data-dir /kaggle/input`. Files are found at any
depth up to six folders down and are never deleted. Without a local copy, files are fetched from Zenodo; a failed download is retried
for about 20 minutes, the dataset is skipped, and it is tried again at the end of the run.

## Notebook settings
- Settings → **Internet on** (phone-verified account)
- Accelerator → **GPU T4**
- **Save Version → Save & Run All (Commit)**, so the run continues after the tab is closed

## Cell 1: setup (clones to /tmp so the repo stays out of the Output tab)
```python
!pip -q install remotezip
!git clone -q --depth 1 https://github.com/bnsama29-cloud/ML-based-Digital-Twin-for-Predictive-maintenance-of-Offshore-Wind-Turbines.git /tmp/repo
%cd /tmp/repo
!python -m pytest -q tests
```
The tests must report all passed (80 tests since the journal version).

## Cell 2: run
Run A:
```python
!python pipeline/run_all.py --data-dir /tmp/care --out /tmp/results --zip /kaggle/working/results_v3.zip
```
Run B:
```python
!python pipeline/run_all.py --detectors lstm --data-dir /tmp/care --out /tmp/results_b --zip /kaggle/working/results_v3_lstm.zip
```

## Cell 3: download links
```python
from IPython.display import FileLink, display
for f in ("results_v3.zip", "results_v3_scores.zip"):  # run B: results_v3_lstm*.zip, run C: results_v4*.zip, run D: results_v5*.zip, run E: results_v6*.zip
    display(FileLink(f))
```

## Merging run A and run B
Unzip both score archives, then:
```bash
python pipeline/merge_results.py --inputs A/results_v3/benchmark B/results_v3_lstm/benchmark --out results/tables
python pipeline/make_figures.py --tables results/tables --out figures
```
Datasets are matched by farm and event id, and the script checks that both runs saw the
same rows.

## What the outputs contain
| File | Content |
|---|---|
| `tables/care.csv` | CARE score and its parts for every detector × post-processing, all farms and per farm |
| `tables/bootstrap.csv` | paired, label-stratified bootstrap of CARE differences between configurations |
| `tables/lofo.csv` | leave-one-farm-out choice of quantile and counter, plus the in-sample ceiling |
| `tables/counter_sensitivity.csv` | alarm counter of 36 / 72 / 144 rows |
| `tables/robustness.csv` | CARE, detections and false alarms under noise and missing values |
| `tables/val_loss_heads.csv` | best validation loss: linear vs sigmoid output, conditional AE, LSTM AE |
| `tables/attribution.csv` | plant-area attribution vs random, majority-class and z-score floors |
| `tables/timing.csv` | fit and scoring time per detector and farm |
| `tables/per_event.csv` | every dataset × detector × seed × post-processing |
| `case_44/`, `case_40/` | health index, time-to-threshold, gate sensitivity, attribution, figures; temperature model and Unity CSV for farm C |
| `RUN_INFO.txt` | total time and any failed step |

## Settings fixed before the runs
- Training rows: training year, status 0/2, minus idle-in-good-wind rows (wind 5–20 m/s,
  power < 2 % of P99); the final 15 % of these rows form C_a (first half) and C_b (second half)
- Condition model: HistGBR (200 trees, rate 0.05) on wind, power, rotor speed, ambient, fitted on C_a
- Smoothing: causal 6 h rolling median
- Threshold: 99th percentile on C_b; alarm: criticality counter ≥ 72 (12 h)
- AE: d-256-64-16-64-256-d, ReLU, linear output, Adam 1e-3, batch 256, ≤ 40 epochs, patience 5
- Conditional AE: same widths, the four scaled operating conditions added to input and code
- LSTM AE: 1 h windows (6 rows), hidden size 64, scored causally
- Tuning grid (leave-one-farm-out only): quantile {0.95, 0.975, 0.99, 0.995, 0.999} × counter {36, 72, 144}
- Robustness: only the test window is altered (Gaussian noise σ ∈ {0.1, 0.3, 0.5}, or 5 % /
  20 % of values replaced by the training median); thresholds stay as calibrated
- Case studies: dataset 44 (cooling-water valve, farm C) and dataset 40 (generator bearing, farm A),
  both chosen before the run
