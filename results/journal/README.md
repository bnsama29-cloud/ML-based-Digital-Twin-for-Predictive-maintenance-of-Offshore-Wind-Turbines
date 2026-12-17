# Journal results (runs J1-J7, split protocol "journal")

All seven Kaggle runs finished with no failed step (`RUN_INFO_*.txt`); 95 / 95 datasets in
J1-J4, 37 + 58 in J5a + J5b, all 95 in J6. Built with
`merge_results.py` (tables/), `journal_analysis.py` (analysis/), `efd_tables.py` (efd/),
`offline_extra.py` (fusion/); J6 tables copied to transfer/. Case studies: J1 zip (`case_40`, `case_44`).

## Headline numbers (CARE, 95 datasets; mean over 3 seeds where seeded)

| Detector | Label-free, fixed settings | Notes |
|---|---|---|
| PCA, cond. norm. + smoothing | **0.604** | 17 / 45 faults, 9 / 50 normal periods alarmed |
| Fusion AE + PCA + LSTM + Mahalanobis (mean rank), cond. norm. + smoothing | **0.604 ± 0.001** | fewest false alarms of the strong detectors (3.7) |
| Mahalanobis, smoothing | 0.595 | |
| Conditional AE, cond. norm. + smoothing | 0.593 ± 0.010 | |
| AE, smoothing / raw / cond. norm. + smoothing | 0.592 / 0.587 / 0.586 | |
| LSTM AE, cond. norm. + smoothing | 0.567 ± 0.011 | |
| Thermal (physics) model | 0.555 | |
| Isolation Forest raw -> cond. norm. + smoothing | 0.475 -> 0.525 | only significant post-processing gain (+0.050, CI 0.008 to 0.094) |
| AE, thresholds tuned leave-one-farm-out | 0.608 | ceiling tuned on the test data: 0.619 |

Benchmark authors' detector (EnergyFaultDetector 0.8.1, their settings and seeds, J5):
reproduces their published per-event results (same rows in 100 %, same alarm decision in 97 %
of 285 models). CARE: **0.618** with each farm's own published settings (tuned by the authors
on that farm's labels), **0.553-0.560** when settings come from the other farms (the
label-free situation), **0.639** oracle. Their paper reports 0.66.

## What the new analyses show

- **Operating regimes** (analysis/regimes.csv, AE): condition normalisation cuts the
  false-flag rate near rated power from 0.038 to 0.007 and raises separability (AUC) there
  from 0.59 to 0.67; in partial load 0.031 -> 0.017. At low load / cut-in (a third of normal
  operation) it changes nothing (0.037 -> 0.038), and that is where most false alarms start.
- **Lead time and energy at risk** (analysis/leadtime.csv): AE full pipeline alarms 13.3 / 45
  faults, 9.7 at least 72 h ahead, 6.0 at least a week ahead (13 %, CI 6-26 %); median lead
  137 h; median energy produced between first alarm and end of the fault window 63 full-load
  hours (potential exposure, not savings). PCA full pipeline: 12 / 45 at >= 72 h.
- **Work-order gate** (analysis/workorders.csv): the time-to-threshold gate removes almost no
  alarms (work orders = alarms for 72, 168 and 336 h gates), so it adds no filtering.
- **Fault categories** (analysis/categories.csv): best recall for rotor/drive train (2 / 3),
  hydraulics and brakes (5 / 9) and generator (1 / 2); weakest for yaw (0 / 2), cooling
  (0 / 1), gearbox (1 / 6), electrical (2 / 8). Most categories have fewer than 10 events.
- **Attribution** (tables/attribution*.csv): AE top-1 0.33-0.35, top-3 0.56-0.63; PCA 0.28-0.33;
  |z| 0.23; random 0.12; always naming pitch/hub 0.30 / 0.70. Seed stability: same top-1 area
  in 80 % of 40 faults.
- **Onshore-to-offshore transfer** (transfer/transfer_care.csv, plant-area feature space):
  own-turbine models 0.55-0.57; a model from other farms with the target's own healthy
  calibration 0.46-0.54 (best B->A, C->B, B->C); cold start with two weeks of target data and
  source calibration fails (alarms on nearly every normal period), except both offshore farms ->
  onshore A (0.59). Same-farm fleet results exist for farm A only (event_info of farms B and C
  has no turbine id; fixed in run_transfer.py after this run).

## Round 2 (branch `journal-v2`)

All four round 2 Kaggle runs finished with no failed step (`RUN_INFO_j6b_s*.txt`, `RUN_INFO_j7.txt`).

- **Regime-aware thresholds** (regime_alarms/, offline from the stored J1-J4 scores): one 99th
  percentile per operating regime on C_b. With condition normalisation and smoothing:
  AE 0.586 -> 0.604 (+0.018, CI 0.000 to 0.041), CAE 0.593 -> 0.605, Mahalanobis 0.589 -> 0.611
  (+0.022, CI 0.002 to 0.054), PCA 0.604 -> 0.614, LSTM AE 0.567 -> 0.580. A low-load gate costs
  0.05-0.08 for every detector (significant). The rule was designed after the regime analysis.
- **Detectability ceiling** (regime_alarms/detectability.csv): any of our 96 detector/rule
  combinations alarms 32 / 45 faults, the authors' detector with own-farm settings 29 / 45, either
  35 / 45; 26 by both, 6 by ours only, 3 by EFD only, 10 by none (pitch/hub 3, hydraulics 3,
  gearbox 2, electrical 1, unspecified 1).
- **Short target history** (transfer_v2/, J6b seeds 0-2 merged; pooled over 95 datasets with
  `pipeline/history_summary.py` -> transfer_v2/tables/history_pooled.csv; plant-area features,
  AE cond. norm. + smoothing): own turbine 7 / 14 / 30 / 60 days / full year: CARE 0.497 / 0.554 /
  0.539 / 0.571 / 0.557, normal periods alarmed 43.7 / 37.7 / 24.0 / 15.0 / 5.7 of 50. Same-farm
  fleet (now for all three farms): 0.509 / 0.507 / 0.537 / 0.564 / 0.551. Other farms with N days
  of target calibration: 0.523 / 0.514 / 0.502 / 0.531, full calibration 0.497; cold start 0.392.
  Two months of the turbine's own data match a full year; fleet or cross-farm models do not
  replace it, and below a month false alarms dominate.
- **Average values only** (j7/): AE 0.592 raw, 0.593 with cond. norm. + smoothing (all features:
  0.587 / 0.586); farm B rises from 0.588 to 0.644 (cn_smooth), farm A falls from 0.595 to 0.566.
  Mahalanobis 0.591 raw, PCA 0.578 (cn_smooth; all features 0.604). Attribution with averages
  only: top-1 0.29-0.32 (all features 0.32-0.35). The J7 row-score zip was not uploaded, so
  regime-aware thresholds were not applied to J7.
