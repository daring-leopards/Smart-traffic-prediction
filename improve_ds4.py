"""Improvement experiments on the two real-structure datasets (ds4a, ds4b):
 (1) tuned direct classifiers (RandomizedSearch, time-series CV)   (2) two-stage: forecast counts -> rule classifier."""
import os, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, mean_absolute_error, r2_score, precision_score, recall_score, matthews_corrcoef
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
import run_all as RA
warnings.filterwarnings("ignore"); SEED = 42; os.makedirs("results_improvement/figures", exist_ok=True); os.makedirs("results_improvement/tables", exist_ok=True); sns.set_theme(style="whitegrid")
CNT = ["CarCount", "BikeCount", "BusCount", "TruckCount"]; rows = []; cl = ["Low", "Normal", "High", "Heavy"]
for tag, path in [("ds4a", "data/Traffic.csv")]:
    B = RA.build_ds4(path, tag); d, X, y, ycur = B["d"].copy(), B["X"].copy(), B["y"], B["ycur"]
    for c in CNT:                                                       # extra per-count lags (known at time t)
        for k in (1, 2): X[f"{c}_L{k}"] = d[c].shift(k).bfill().values
    X["total_roll12"] = d.TotalCount.rolling(12, min_periods=1).mean().values
    cut = int(len(d)*.8); tr = np.arange(len(d)) < cut-1; te = np.arange(len(d)) >= cut; Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]; persist = ycur[te]
    maj = np.bincount(yte).max()/len(yte); mets = lambda p, pr=None: dict(Accuracy=accuracy_score(yte, p), Precision=precision_score(yte, p, average="macro", zero_division=0), Recall=recall_score(yte, p, average="macro", zero_division=0), F1_macro=f1_score(yte, p, average="macro"), MCC=matthews_corrcoef(yte, p), AUC_ROC=(roc_auc_score(yte, pr, multi_class="ovr") if pr is not None else np.nan))
    rows.append(dict(Dataset=tag, Method="Majority class", **mets(np.full(len(yte), np.bincount(ytr).argmax()))))
    rows.append(dict(Dataset=tag, Method="Persistence (next = current)", **mets(persist)))
    # (1) tuned direct classifiers
    cv = TimeSeriesSplit(4); grids = {
        "LightGBM (tuned)": (LGBMClassifier(verbose=-1, n_jobs=-1, random_state=SEED), dict(n_estimators=[200, 400, 600], learning_rate=[.02, .05, .1], num_leaves=[7, 15, 31], min_child_samples=[10, 30, 60], subsample=[.7, .9], subsample_freq=[1], colsample_bytree=[.6, .8, 1.0], reg_lambda=[0, 1, 5])),
        "XGBoost (tuned)": (XGBClassifier(eval_metric="mlogloss", n_jobs=-1, random_state=SEED), dict(n_estimators=[200, 400], learning_rate=[.03, .08], max_depth=[3, 5, 7], subsample=[.7, .9], colsample_bytree=[.6, .8, 1.0], min_child_weight=[1, 5, 10])),
        "Random Forest (tuned)": (RandomForestClassifier(n_jobs=-1, random_state=SEED), dict(n_estimators=[200, 300], max_depth=[8, 12, None], min_samples_leaf=[1, 3, 8], max_features=["sqrt", .5], class_weight=[None, "balanced"]))}
    tuned = {}
    for nm, (est, g) in grids.items():
        s = RandomizedSearchCV(est, g, n_iter=8, cv=cv, scoring="accuracy", random_state=SEED, n_jobs=1).fit(Xtr, ytr); p = s.predict(Xte); tuned[nm] = (p, s.predict_proba(Xte))
        rows.append(dict(Dataset=tag, Method=nm, **mets(p, tuned[nm][1]), Note=f"CV acc {s.best_score_:.3f}")); print(tag, nm, round(accuracy_score(yte, p), 3), round(f1_score(yte, p, average="macro"), 3))
    # (2) two-stage: forecast next-step counts, then rule classifier trained on observed (counts -> class)
    dn = d.copy(); nxt = dn[CNT + ["TotalCount"]].shift(-1); ok = nxt.notna().all(1).values; trm, tem = tr & ok, te & ok
    rule = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=.1, eval_metric="mlogloss", n_jobs=-1, random_state=SEED).fit(dn.loc[tr, CNT + ["TotalCount"]], ycur[tr])
    pred_c = pd.DataFrame(index=dn.index[tem], columns=CNT + ["TotalCount"], dtype=float); reg_rows = []
    for c in CNT:
        r = LGBMRegressor(n_estimators=500, learning_rate=.03, num_leaves=15, min_child_samples=20, subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=SEED).fit(X[trm], nxt.loc[trm, c])
        pred_c[c] = r.predict(X[tem]); reg_rows.append(dict(Dataset=tag, Target=c, MAE=mean_absolute_error(nxt.loc[tem, c], pred_c[c]), R2=r2_score(nxt.loc[tem, c], pred_c[c]), Naive_persistence_MAE=mean_absolute_error(nxt.loc[tem, c], dn.loc[tem, c])))
    pred_c["TotalCount"] = pred_c[CNT].sum(1); reg_rows.append(dict(Dataset=tag, Target="TotalCount", MAE=mean_absolute_error(nxt.loc[tem, "TotalCount"], pred_c.TotalCount), R2=r2_score(nxt.loc[tem, "TotalCount"], pred_c.TotalCount), Naive_persistence_MAE=mean_absolute_error(nxt.loc[tem, "TotalCount"], dn.loc[tem, "TotalCount"])))
    pd.DataFrame(reg_rows).round(4).to_csv(f"results_improvement/tables/count_forecast_{tag}.csv", index=False)
    yte2 = y[tem]; p2 = rule.predict(pred_c); pr2 = rule.predict_proba(pred_c)
    m2 = dict(Accuracy=accuracy_score(yte2, p2), Precision=precision_score(yte2, p2, average="macro", zero_division=0), Recall=recall_score(yte2, p2, average="macro", zero_division=0), F1_macro=f1_score(yte2, p2, average="macro"), MCC=matthews_corrcoef(yte2, p2), AUC_ROC=roc_auc_score(yte2, pr2, multi_class="ovr"))
    rows.append(dict(Dataset=tag, Method="Two-stage: forecast counts -> rule", **m2, Note="uses the label rule learned from observed data")); print(tag, "two-stage", {k: round(v, 3) for k, v in m2.items()})
    # oracle ceiling: rule applied to TRUE next counts (shows how much of the error is forecasting noise)
    po = rule.predict(nxt.loc[tem]); rows.append(dict(Dataset=tag, Method="Oracle ceiling (rule on TRUE next counts)", Accuracy=accuracy_score(yte2, po), F1_macro=f1_score(yte2, po, average="macro")))
    cm = confusion_matrix(yte2, p2, normalize="true"); plt.figure(figsize=(6, 5)); sns.heatmap(cm, annot=True, fmt=".2f", cmap="Greens", xticklabels=cl, yticklabels=cl); plt.title(f"{tag} two-stage forecast: confusion (row-norm)\nacc={m2['Accuracy']:.3f}"); plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout(); plt.savefig(f"results_improvement/figures/{tag}_twostage_confusion.png", dpi=200); plt.close()
    n_ = min(288, tem.sum()); plt.figure(figsize=(14, 4)); plt.plot(nxt.loc[tem, "TotalCount"].values[:n_], c="#264653", label="actual next Total"); plt.plot(pred_c.TotalCount.values[:n_], c="#e63946", ls="--", label="forecast"); plt.legend(); plt.title(f"{tag}: stage-1 forecast of Total vehicles (first {n_} test steps)"); plt.tight_layout(); plt.savefig(f"results_improvement/figures/{tag}_count_forecast.png", dpi=200); plt.close()
R = pd.DataFrame(rows); R.round(4).to_csv("results_improvement/tables/improvement_results.csv", index=False)
plt.figure(figsize=(13, 5.5)); sns.barplot(data=R, y="Method", x="Accuracy", hue="Dataset"); plt.axvline(.9, c="k", ls=":", label="90% target"); plt.xlim(0, 1); plt.legend(); plt.title("Forecast accuracy: direct vs tuned vs two-stage"); plt.tight_layout(); plt.savefig("results_improvement/figures/improvement_comparison.png", dpi=200); plt.close()
print(R.round(3).to_string())
