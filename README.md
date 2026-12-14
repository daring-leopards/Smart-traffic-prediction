# FINAL - Metro Interstate Traffic Volume (UCI) - next-hour traffic class forecast

Data: 48,204 real hourly I-94 readings (2012-2018) with weather + holiday. Source: UCI repo #492 (CC BY 4.0), copy obtained from GitHub (Gmann13/Traffic-Projection).
Task: forecast the NEXT HOUR class Low / Medium / High (cut-offs fitted on train only: Low<2206, Medium<4534, High>=4534 veh/h). Chronological 80/20 split, 31,733 usable rows.

## Run
    pip install -r requirements.txt
    python run_all.py ds5        # this dataset (~2.5 min) -> results_ds5/
    python run_all.py compare    # cross-dataset comparison

## Results (test set, 6,347 rows; P/R/F1 macro-averaged)
| Model | Acc | Prec | Recall | F1 | AUC |
| XGBoost | 0.946 | 0.946 | 0.946 | 0.946 | 0.994 |
| Random Forest | 0.945 | 0.946 | 0.945 | 0.945 | 0.993 |
| LightGBM | 0.945 | 0.945 | 0.945 | 0.945 | 0.993 |
| Extra Trees | 0.943 | 0.943 | 0.943 | 0.943 | 0.993 |
| MLP | 0.941 | 0.942 | 0.942 | 0.941 | 0.993 |
| KNN | 0.939 | 0.939 | 0.939 | 0.939 | 0.989 |
| Decision Tree | 0.931 | 0.931 | 0.931 | 0.931 | 0.973 |
| Logistic Regression | 0.924 | 0.925 | 0.924 | 0.924 | 0.987 |
| Persistence baseline | 0.802 | 0.801 | 0.801 | 0.801 | 0.851 |
| Majority baseline | 0.364 | 0.121 | 0.333 | 0.178 | 0.500 |

## Honest notes
- Best models beat persistence by ~14 points (McNemar p<0.001); F1 95% CI 0.941-0.951.
- Weather does NOT add measurable accuracy here (ablation: with weather 0.945, without 0.948). Weather+calendar alone, without traffic history, gives ~0.90.
- Permutation-test p=0.0625 is the minimum possible with 15 permutations (1/16); real F1 0.933 vs ~0.33 for shuffled labels. Run with more permutations for a finer p-value.
- Class labels are volume thresholds, so "next class" is an easy-ish target when volume is smooth; hard cases are class transitions (Medium class F1 0.916 is lowest).
- Weather used is the CURRENT hour; a deployed system would need weather forecasts.
- Light cleaning: duplicate timestamps removed (7,629), 0 K temperatures and one 9,831 mm rain value set to missing and interpolated, 11,976 missing hours left as gaps (rows needing them were dropped).

## Folders
results_FINAL_Metro (24 figures + 18 tables + run log), results_dataset_comparison, other_datasets_results, data
