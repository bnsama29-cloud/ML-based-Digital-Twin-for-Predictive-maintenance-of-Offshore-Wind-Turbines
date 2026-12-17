# Journal runs (branch `journal-v1`)

Every number in the journal version comes from these runs. They differ from the conference
runs in one protocol change and add three analyses and one experiment.

## What changed

- **Split protocol.** The eligible healthy training rows are split in time into
  **F** (fit, 75 %) | **V** (early stopping, 10 %) | **C_a** (condition model, 7.5 %) |
  **C_b** (threshold, 7.5 %). In the conference runs early stopping used C_a + C_b, so C_b had
  influenced the checkpoint it later calibrated. `WTPM_SPLIT=conference` reproduces the old
  protocol. Every stored dataset records its protocol (`split` in the score JSON).
- **Stored context.** Each prediction row's raw operating conditions and time stamp are kept
  with the scores, so the analyses below need neither the raw data nor retraining.
- **PCA attribution** (`channels_pca.csv`) as a second attribution baseline next to |z|.
- **`pipeline/journal_analysis.py`**: operating regimes, lead time and energy at risk, work
  orders on every dataset, fault categories, attribution stability.
- **`pipeline/run_transfer.py`**: fleet models and onshore-to-offshore transfer (run J6).
- **`run_efd.py --farms`**: run J (the benchmark authors' detector) can be split over two accounts.

## Who runs what

Notebooks: [`notebooks/journal/`](../notebooks/journal). Each one: *File → Import Notebook*
on Kaggle, attach the dataset **samarthium/care-to-compare**, Internet on, the accelerator in
the table, then **Save Version → Save & Run All (Commit)**. The first cell checks the dataset,
clones the frozen `journal-v1` branch (do not push to it while runs are going) and runs the unit tests before anything long starts.

| Account | GPU notebook | CPU notebook (same time) | Output to download |
|---|---|---|---|
| 1 | J1 main detectors (5.5 h) | – | `results_j1.zip`, `results_j1_scores.zip` |
| 2 | J2 LSTM AE + timing (5 h) | J6 transfer (2-4 h) | `results_j2*.zip`, `results_j6.zip` |
| 3 | J3 thermal / hybrid (4 h) | J5a authors' detector, farms A+B | `results_j3*.zip`, `results_j5a*.zip` |
| 4 | – | J4 Mahalanobis, then J5b authors' detector, farm C | `results_j4*.zip`, `results_j5b*.zip` |

If Kaggle refuses a second session on one account, start the CPU notebook after the GPU one.
Times are estimates from the conference runs; the 10-hour guard always writes the zips.

Dropped on purpose: the Transformer AE (run K) adds an architecture without a new question.
Optional later, only if there is time: run C (`--detectors polish`, alarm rules and sensor
faults) and run G (`--detectors final`, average-only values and architecture search).

## Afterwards

Put all zips in one folder and unzip them, then:

```bash
# main tables of the journal split (CARE, bootstrap, LOFO, attribution incl. PCA, ...)
python pipeline/merge_results.py --inputs J1/results_j1/benchmark J2/results_j2/benchmark \
    J3/results_j3/benchmark J4/results_j4/benchmark --out results/journal/tables
# regimes, lead time and energy at risk, work orders, categories, attribution stability
python pipeline/journal_analysis.py --inputs J1/results_j1/benchmark J2/results_j2/benchmark \
    J3/results_j3/benchmark J4/results_j4/benchmark --out results/journal/analysis
# score fusion (AE + LSTM + Mahalanobis) and leave-one-turbine-out tuning
python pipeline/offline_extra.py --inputs J1/results_j1/benchmark J2/results_j2/benchmark \
    J4/results_j4/benchmark --out results/journal/fusion
# authors' detector: copy both parts' benchmark/scores into one folder, then
python pipeline/efd_tables.py --input J5/benchmark --out results/journal/efd
```

`journal_analysis.py` definitions, fixed before the runs: operating regimes per turbine from
its own power curve (load below 10 % of P_rated, 10-90 %, 90 % and above; P_rated = 99th
percentile of active power on the fit rows); lead-time requirements 24 / 72 / 168 / 336 h;
work-order gates 72 / 168 / 336 h; energy at risk = energy produced between the first alarm and
the end of the fault window, in full-load hours, reported as potential exposure only.

## Smoke test without the real data

Run J's quick check under the variables a Kaggle notebook passes to its subprocesses:
```bash
uv venv --python 3.11 /tmp/efd && uv pip install --python /tmp/efd/bin/python energy-fault-detector==0.8.1 remotezip
python tests/fake_care.py /tmp/fake/data
MPLBACKEND=module://matplotlib_inline.backend_inline PYTHONPATH=/kaggle/lib \
  /tmp/efd/bin/python pipeline/run_efd.py --runs 1 --events 0 --data-dir /tmp/fake/data \
  --out /tmp/fake/j --zip /tmp/fake/j.zip && grep 'failed steps' /tmp/fake/j/RUN_INFO.txt
```

Other runs:

```bash
python tests/fake_care.py /tmp/fake/data          # three tiny synthetic farms
python pipeline/run_all.py --data-dir /tmp/fake/data --out /tmp/fake/j1 --zip /tmp/fake/j1.zip \
    --epochs 2 --events 0 72 1 2 53 34 3 4 55 81 6 8
python pipeline/journal_analysis.py --inputs /tmp/fake/j1/benchmark --out /tmp/fake/analysis
python tests/fake_care.py /tmp/fake/data          # the run deletes dataset files it read
python pipeline/run_transfer.py --data-dir /tmp/fake/data --out /tmp/fake/t --epochs 2
```

## Round 2 (branch `journal-v2`): J6b and J7

| Account | Notebook (GPU T4) | Output |
|---|---|---|
| 1 | J6b transfer, seed 0 | `results_j6b_s0.zip` |
| 2 | J6b transfer, seed 1 | `results_j6b_s1.zip` |
| 3 | J6b transfer, seed 2 | `results_j6b_s2.zip` |
| 4 | J7 average values only | `results_j7.zip`, `results_j7_scores.zip` |

Afterwards:
```bash
python pipeline/run_transfer.py --out results/journal/transfer_v2 --merge S0/results_t S1/results_t S2/results_t
python pipeline/regime_alarms.py --inputs J1/benchmark J2/benchmark J3/benchmark J4/benchmark J7/benchmark \
    --efd J5/benchmark --out results/journal/regime_alarms
```
`regime_alarms.py` (stored scores only): per-regime thresholds on C_b and a low-load gate,
regime boundaries as fixed for journal_analysis.py; detectability ceiling over all detectors.
