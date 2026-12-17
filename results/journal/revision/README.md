# Revision analyses (from stored scores, no retraining)

Made by `pipeline/revision_offline.py` from the per-row score zips of runs J1-J4 and J5a/J5b:

    python pipeline/revision_offline.py --inputs J1/benchmark J2/benchmark J3/benchmark J4/benchmark \
        --efd J5a/benchmark J5b/benchmark [--turbines turbine_map.csv] --out results/journal/revision

| File | Content |
|---|---|
| lofo_picks.csv, lofo_care.csv | leave-one-farm-out: settings chosen on two farms (variant, rule, boundaries, q; 260 configs) and held-out CARE per farm |
| lofo_bootstrap.csv | paired label-stratified bootstrap (2000) of LOFO comparisons |
| ablation.csv | CN / smoothing / per-regime threshold on-off, fixed defaults and LOFO-tuned q + boundaries |
| boundary_sensitivity.csv | per-regime thresholds for low 5/10/15/20 %, high 85/90/95 % of P_rated |
| tradeoff.csv | detected / false alarms / alarm episodes per turbine-year over q (EFD: own threshold x 0.7-2.0) |
| delay_events.csv, delay_summary.csv, delay_by_category.csv | lead time, faults still ahead after 0/6/24/48/168 h, production exposed (full-load hours) |
| baselines.csv | EWMA, CUSUM, median + 3 MAD on the same scores; thermal regression NBM |
| cluster_bootstrap.csv | turbine-cluster bootstrap (5000 draws), final: full turbine ids from J8 (turbine_map.csv; A 5, B 9, C 22 turbines) |
| turbine_map.csv | dataset to turbine (asset_id) map for all 95 datasets, from Kaggle run J8_turbine_map |

Headlines: LOFO held-out CARE AE 0.616, Mahalanobis 0.609, PCA 0.603 (no post-processing 0.585-0.587; EFD own-farm 0.618).
Per-regime thresholds help at fixed q = 0.99 (+0.010 to +0.022, all 12 boundary pairs) but not beyond a LOFO-chosen
single threshold (-0.005 to +0.008). Label-free detectors and EFD lie on one detection / false-alarm curve.
