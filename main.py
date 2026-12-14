"""
Smart Traffic Jam Prediction - full ML pipeline
------------------------------------------------
Task : predict congestion level (Low / Medium / High) ONE HOUR AHEAD.
Run  : python main.py                      -> synthetic stand-in dataset
       python main.py --csv my_kaggle.csv --target Congestion_Level
         (real CSV: stratified split, no lag features; edit load_real() if needed)
Outputs: results/figures/*.png , results/tables/*.csv
"""
import argparse, time, warnings, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold, learning_curve, train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, matthews_corrcoef, cohen_kappa_score, log_loss, confusion_matrix,
    classification_report, roc_curve, auc, precision_recall_curve, silhouette_score)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_classif
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)
FIG, TAB = "results/figures", "results/tables"
CLASSES = ["Low", "Medium", "High"]
PAL = {"Low": "#2a9d8f", "Medium": "#e9c46a", "High": "#e63946"}
sns.set_theme(style="whitegrid", context="notebook")
FF = {"highway": 100, "arterial": 60, "local": 40}          # nominal free-flow speed (km/h)

def savefig(name):
    plt.tight_layout(); plt.savefig(f"{FIG}/{name}.png", dpi=200, bbox_inches="tight"); plt.close()

def level_from_ratio(r):
    return np.where(r < 0.50, 2, np.where(r < 0.75, 1, 0))

# ------------------------------------------------------------------ 1. DATA
def make_synthetic(n_seg=12, days=90):
    """Hourly sensor data for n_seg road segments. Demand follows commuter peaks, weather, accidents."""
    T = days * 24
    ts = pd.date_range("2025-01-01", periods=T, freq="h")
    h, dow = ts.hour.values, ts.dayofweek.values
    # city-wide weather Markov chain
    P = {"clear": [.94, .04, .015, .005], "rain": [.15, .80, .03, .02],
         "fog": [.20, .05, .75, 0.0], "snow": [.15, .10, 0.0, .75]}
    names = ["clear", "rain", "fog", "snow"]; w = ["clear"]
    for _ in range(T - 1): w.append(rng.choice(names, p=P[w[-1]]))
    w = np.array(w)
    temp = 18 + 8*np.sin(2*np.pi*(np.arange(T)/24/365 - .25)) + 5*np.sin(2*np.pi*(h-9)/24) + rng.normal(0, 1.5, T)
    temp -= np.where(w == "snow", 12, 0)
    wf = pd.Series(w).map({"clear": 1.0, "rain": .88, "fog": .85, "snow": .65}).values
    wk = dow >= 5
    prof = np.where(wk, .30 + .30*np.exp(-(h-13)**2/(2*3.5**2)),
                    .30 + .50*np.exp(-(h-8)**2/(2*1.5**2)) + .55*np.exp(-(h-17.5)**2/(2*2**2)))
    rows = []
    for s in range(n_seg):
        rt = rng.choice(["highway", "arterial", "local"], p=[.35, .40, .25])
        cap = {"highway": 2400, "arterial": 1500, "local": 800}[rt] * rng.uniform(.85, 1.1)
        scale = rng.uniform(.9, 1.35)
        ar = np.zeros(T)
        for t in range(1, T): ar[t] = .8*ar[t-1] + rng.normal(0, .07)
        acc = np.zeros(T)
        for t in np.where(rng.random(T) < .012)[0]: acc[t:t+rng.integers(1, 4)] = 1
        demand = cap * prof * scale * (1 + ar)
        eff = cap * wf * (1 - .4*acc)
        util = demand / eff
        ratio = 1 / (1 + .8*util**4)
        speed = FF[rt] * ratio * np.exp(rng.normal(0, .04, T))
        vol = np.minimum(demand, eff) * rng.normal(1, .04, T)
        lvl = level_from_ratio(ratio)
        d = pd.DataFrame(dict(timestamp=ts, segment_id=s, road_type=rt, weather=w, temperature=temp,
                              vehicle_count=vol, avg_speed=speed, accident=acc.astype(int), cur_level=lvl))
        d["target"] = d["cur_level"].shift(-1)                # TRUE next-hour level
        rows.append(d)
    return pd.concat(rows, ignore_index=True)

def corrupt(df):
    """Simulate sensor faults: ~2.5% missing readings and ~0.4% spike outliers."""
    df = df.copy()
    for c in ["temperature", "vehicle_count", "avg_speed"]:
        df.loc[rng.random(len(df)) < .025, c] = np.nan
    idx = rng.random(len(df)) < .004
    df.loc[idx, "avg_speed"] = df.loc[idx, "avg_speed"] * rng.choice([3, 5, 8], idx.sum())
    idx = rng.random(len(df)) < .003
    df.loc[idx, "vehicle_count"] = df.loc[idx, "vehicle_count"] * rng.choice([4, 6], idx.sum())
    return df

# ------------------------------------------------------------------ 2. PREPROCESS
def clean(df):
    rep = pd.DataFrame({"missing_before": df[["temperature", "vehicle_count", "avg_speed"]].isna().sum()})
    out = df.sort_values(["segment_id", "timestamp"]).copy()
    out["speed_raw"] = out["avg_speed"]
    # domain rule: speed cannot exceed 1.2 x free-flow limit; sensor flow cap 3000 veh/h
    lim = out["road_type"].map(FF) * 1.2
    out.loc[out["avg_speed"] > lim, "avg_speed"] = np.nan
    out.loc[out["vehicle_count"] > 3000, "vehicle_count"] = np.nan
    rep["after_outlier_rule"] = out[["temperature", "vehicle_count", "avg_speed"]].isna().sum()
    for c in ["temperature", "vehicle_count", "avg_speed"]:
        out[c] = out.groupby("segment_id")[c].transform(lambda x: x.interpolate(limit=3, limit_direction="both"))
        out[c] = out[c].fillna(out[c].median())
    rep["missing_after"] = out[["temperature", "vehicle_count", "avg_speed"]].isna().sum()
    return out.sort_values(["timestamp", "segment_id"]).reset_index(drop=True), rep

def engineer(df):
    d = df.sort_values(["segment_id", "timestamp"]).copy()
    d["speed_ratio"] = d["avg_speed"] / d["road_type"].map(FF)
    g = d.groupby("segment_id")
    for k in (1, 2):
        d[f"count_lag{k}"] = g["vehicle_count"].shift(k)
        d[f"speed_lag{k}"] = g["avg_speed"].shift(k)
    d["count_roll3"] = g["vehicle_count"].transform(lambda x: x.rolling(3).mean())
    d["speed_roll3"] = g["avg_speed"].transform(lambda x: x.rolling(3).mean())
    d["speed_delta"] = d["avg_speed"] - d["speed_lag1"]
    d["hour_sin"] = np.sin(2*np.pi*d.timestamp.dt.hour/24); d["hour_cos"] = np.cos(2*np.pi*d.timestamp.dt.hour/24)
    d["dow"] = d.timestamp.dt.dayofweek; d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["persist_pred"] = level_from_ratio(d["speed_ratio"].values)
    d = d.dropna(subset=["count_lag2", "speed_lag2", "target"])
    d["target"] = d["target"].astype(int)
    return d.sort_values(["timestamp", "segment_id"]).reset_index(drop=True)

# ------------------------------------------------------------------ 3. MODELS
def get_models():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, n_jobs=-1)),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=.08, subsample=.8, colsample_bytree=.8,
                                 eval_metric="mlogloss", n_jobs=-1, random_state=SEED),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, class_weight="balanced",
                                   verbose=-1, n_jobs=-1, random_state=SEED),
        "MLP (ANN)": make_pipeline(StandardScaler(), MLPClassifier((64, 32), early_stopping=True, max_iter=300, random_state=SEED)),
    }

def metrics(y, pred, proba):
    return dict(Accuracy=accuracy_score(y, pred), Balanced_Acc=balanced_accuracy_score(y, pred),
                Precision=precision_score(y, pred, average="macro", zero_division=0),
                Recall=recall_score(y, pred, average="macro", zero_division=0),
                F1_macro=f1_score(y, pred, average="macro"), F1_weighted=f1_score(y, pred, average="weighted"),
                AUC_ROC=roc_auc_score(y, proba, multi_class="ovr", average="macro"),
                MCC=matthews_corrcoef(y, pred), Kappa=cohen_kappa_score(y, pred), LogLoss=log_loss(y, proba, labels=[0, 1, 2]))

def boot_ci(y, pred, n=300):
    r = np.random.default_rng(SEED); v = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y)); v.append(f1_score(y[i], pred[i], average="macro"))
    return np.percentile(v, [2.5, 97.5])

def mcnemar_exact(y, a, b):
    ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return 1.0 if n01 + n10 == 0 else stats.binomtest(n01, n01 + n10, .5).pvalue

# ------------------------------------------------------------------ FIGURES
def fig_workflow():
    steps = [("Raw sensor data\n(speed, volume, weather,\nroad type, accidents)", "#264653"),
             ("Cleaning\nsort by time | interpolate\nmissing | domain-rule\noutlier removal", "#2a9d8f"),
             ("Feature engineering\nlags, rolling means,\nspeed ratio, cyclic hour", "#2a9d8f"),
             ("Chronological split\n80% train / 20% test\n(1 h gap, no shuffle)", "#e9c46a"),
             ("Correlation filter\n+ one-hot encoding", "#f4a261"),
             ("KMeans clustering\n(k by silhouette)\ncluster ID as feature", "#f4a261"),
             ("Feature selection\nRF importance\n(95% cumulative)", "#f4a261"),
             ("8 ML models\nLR, KNN, DT, RF, ET,\nXGB, LGBM, MLP", "#e76f51"),
             ("Evaluation\nTimeSeries CV + test\nACC/P/R/F1/AUC/MCC", "#9d4edd"),
             ("Statistics\nbootstrap CI, Friedman,\nMcNemar + Holm, ablation", "#9d4edd")]
    fig, ax = plt.subplots(figsize=(17, 6.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
    pos = [(i*2 + .05, 2.0) for i in range(5)] + [((4-i)*2 + .05, .5) for i in range(5)]
    for k, ((t, c), (x, y)) in enumerate(zip(steps, pos)):
        ax.add_patch(FancyBboxPatch((x, y), 1.8, 1.0, boxstyle="round,pad=0.03", fc=c, ec="none"))
        ax.text(x + .9, y + .5, t, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        ax.text(x + .08, y + 1.06, str(k+1), fontsize=11, fontweight="bold", color=c)
        if k < 9:
            nx, ny = pos[k+1]
            if k == 4: ax.annotate("", xy=(nx + .9, ny + 1.03), xytext=(x + .9, y - .03), arrowprops=dict(arrowstyle="-|>", lw=2, color="#444"))
            elif k < 4: ax.annotate("", xy=(nx - .03, ny + .5), xytext=(x + 1.83, y + .5), arrowprops=dict(arrowstyle="-|>", lw=2, color="#444"))
            else: ax.annotate("", xy=(nx + 1.83, ny + .5), xytext=(x - .03, y + .5), arrowprops=dict(arrowstyle="-|>", lw=2, color="#444"))
    ax.set_title("Workflow: Smart Traffic Jam Prediction (1-hour-ahead congestion level)", fontsize=14, fontweight="bold")
    savefig("01_workflow")

def run(args):
    t0 = time.time()
    # ---------------- load
    if args.csv:
        df = pd.read_csv(args.csv); tgt = args.target
        y_all = df[tgt]
        if y_all.dtype == object: y_all = y_all.astype("category").cat.codes
        X_all = pd.get_dummies(df.drop(columns=[tgt]), drop_first=False).astype(float)
        X_all = X_all.fillna(X_all.median())
        Xtr, Xte, ytr, yte = train_test_split(X_all, y_all.values, test_size=.2, stratify=y_all, random_state=SEED)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED); synth = False
        raw = df; rep = pd.DataFrame({"missing": df.isna().sum()})
        d_full = pd.concat([X_all, pd.Series(y_all.values, name="target")], axis=1)
        d_full["road_type"] = "n/a"; d_full["weather"] = "n/a"
    else:
        synth = True
        raw = corrupt(make_synthetic()); raw.drop(columns=["target"]).assign(next_level=raw["target"]).to_csv("data/synthetic_traffic_raw.csv", index=False)
        clean_df, rep = clean(raw); d = engineer(clean_df); d_full = d
        drop = ["timestamp", "segment_id", "cur_level", "target", "speed_raw", "persist_pred"]
        X_all = pd.get_dummies(d.drop(columns=drop), columns=["road_type", "weather"]).astype(float)
        y_all = d["target"]
        ts_u = np.sort(d.timestamp.unique()); cut = ts_u[int(len(ts_u)*.8)]
        tr = (d.timestamp < cut - np.timedelta64(1, "h")).values; te = (d.timestamp >= cut).values
        Xtr, Xte, ytr, yte = X_all[tr], X_all[te], y_all[tr].values, y_all[te].values
        persist_te = d.loc[te, "persist_pred"].values
        cv = TimeSeriesSplit(5)
    rep.to_csv(f"{TAB}/01_missing_outlier_report.csv")
    d_full.drop(columns=[c for c in ["timestamp"] if c in d_full]).describe().T.to_csv(f"{TAB}/02_descriptive_stats.csv")
    cd = pd.Series(y_all).map(dict(enumerate(CLASSES))).value_counts().reindex(CLASSES)
    pd.DataFrame({"count": cd, "percent": (cd/cd.sum()*100).round(2)}).to_csv(f"{TAB}/03_class_distribution.csv")
    print(f"data {X_all.shape} train {len(Xtr)} test {len(Xte)}  [{time.time()-t0:.0f}s]")

    # ---------------- EDA figs
    fig_workflow()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.barplot(x=cd.index, y=cd.values, palette=[PAL[c] for c in CLASSES], ax=ax[0])
    for i, v in enumerate(cd.values): ax[0].text(i, v, f"{v/cd.sum()*100:.1f}%", ha="center", va="bottom")
    ax[0].set_title("Class distribution (target = next-hour level)"); ax[0].set_ylabel("rows")
    ax[1].pie(cd.values, labels=CLASSES, colors=[PAL[c] for c in CLASSES], autopct="%1.1f%%", startangle=90); ax[1].set_title("Share")
    savefig("02_class_distribution")

    if synth:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
        hh = d_full.assign(hour=d_full.timestamp.dt.hour, wk=np.where(d_full.is_weekend == 1, "Weekend", "Weekday"))
        sns.lineplot(data=hh, x="hour", y="avg_speed", hue="road_type", style="wk", ax=ax[0], errorbar=None); ax[0].set_title("Mean speed by hour")
        hh["high"] = (hh.cur_level == 2).astype(int)
        sns.lineplot(data=hh, x="hour", y="high", hue="wk", ax=ax[1], errorbar=None); ax[1].set_title("P(High congestion) by hour")
        wc = pd.crosstab(d_full.weather, pd.Series(d_full.target).map(dict(enumerate(CLASSES))), normalize="index")[CLASSES]
        wc.plot(kind="bar", stacked=True, color=[PAL[c] for c in CLASSES], ax=ax[2]); ax[2].set_title("Next-hour congestion by weather"); ax[2].tick_params(axis="x", rotation=0)
        savefig("03_temporal_weather_patterns")

        fig, ax = plt.subplots(1, 3, figsize=(16, 4))
        rep[["missing_before", "after_outlier_rule", "missing_after"]].plot(kind="bar", ax=ax[0], color=["#e63946", "#f4a261", "#2a9d8f"])
        ax[0].set_title("Missing values: raw -> outlier rule -> imputed"); ax[0].tick_params(axis="x", rotation=15)
        ax[1].hist(clean_df["speed_raw"].dropna(), bins=80, color="#e63946"); ax[1].set_title("avg_speed BEFORE (spikes visible)"); ax[1].set_yscale("log")
        ax[2].hist(clean_df["avg_speed"], bins=80, color="#2a9d8f"); ax[2].set_title("avg_speed AFTER cleaning")
        savefig("04_cleaning_before_after")

    num = X_all.select_dtypes("number"); nu = [c for c in num.columns if num[c].nunique() > 2]
    plt.figure(figsize=(12, 9.5)); sns.heatmap(num[nu].corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 6.5}, cbar_kws={"shrink": .7})
    plt.title("Feature correlation matrix (Pearson)"); savefig("05_correlation_heatmap")

    key = [c for c in ["avg_speed", "vehicle_count", "speed_ratio", "temperature"] if c in X_all] or nu[:4]
    fig, ax = plt.subplots(1, len(key), figsize=(4.2*len(key), 4))
    ax = np.atleast_1d(ax)
    for a, c in zip(ax, key):
        sns.boxplot(x=pd.Series(y_all.values if hasattr(y_all, "values") else y_all).map(dict(enumerate(CLASSES))).values[:len(X_all)],
                    y=X_all[c].values, order=CLASSES, palette=PAL, ax=a, showfliers=False); a.set_title(c); a.set_xlabel("next-hour level")
    savefig("06_features_by_class")

    # ---------------- feature statistical tests (train only)
    ftest = []
    for c in Xtr.columns:
        grp = [Xtr[c].values[ytr == k] for k in range(3)]
        if Xtr[c].nunique() <= 2:
            ct = pd.crosstab(Xtr[c], ytr); chi2, p, _, _ = stats.chi2_contingency(ct)
            ftest.append((c, "Chi-square", chi2, p, np.sqrt(chi2/(len(Xtr)*(min(ct.shape)-1)))))
        else:
            F, p = stats.f_oneway(*grp); H, pk = stats.kruskal(*grp)
            ftest.append((c, "ANOVA F", F, p, F*2/(F*2 + len(Xtr) - 3)))
    ft = pd.DataFrame(ftest, columns=["feature", "test", "statistic", "p_value", "effect_size(eta2/CramerV)"]).sort_values("p_value")
    ft["significant_0.05"] = ft.p_value < .05; ft.to_csv(f"{TAB}/04_feature_vs_target_tests.csv", index=False)

    # ---------------- correlation filter -> clustering -> feature selection (fit on TRAIN only)
    cm = Xtr[[c for c in Xtr.columns if Xtr[c].nunique() > 2]].corr().abs()
    up = cm.where(np.triu(np.ones(cm.shape), 1).astype(bool))
    dropc = [c for c in up.columns if (up[c] > .97).any()]
    keep1 = [c for c in Xtr.columns if c not in dropc]; Xtr1, Xte1 = Xtr[keep1], Xte[keep1]
    print("corr-filter dropped:", dropc)

    cl_cols = [c for c in ["vehicle_count", "avg_speed", "speed_ratio", "hour_sin", "hour_cos"] if c in keep1] or keep1[:5]
    sc = StandardScaler().fit(Xtr1[cl_cols]); Ztr = sc.transform(Xtr1[cl_cols])
    sub = rng.choice(len(Ztr), min(5000, len(Ztr)), replace=False); sil = {}
    for k in range(2, 8): sil[k] = silhouette_score(Ztr[sub], KMeans(k, n_init=5, random_state=SEED).fit_predict(Ztr[sub]))
    kbest = max(sil, key=sil.get); km = KMeans(kbest, n_init=10, random_state=SEED).fit(Ztr)
    ctr, cte = km.predict(Ztr), km.predict(sc.transform(Xte1[cl_cols]))
    pr = pd.DataFrame(Xtr1[cl_cols]).assign(cluster=ctr, target=ytr).groupby("cluster").agg(["mean"]); pr.columns = [a for a, b in pr.columns]
    pr["size"] = np.bincount(ctr); pr["P(High next hr)"] = pd.Series(ytr == 2).groupby(ctr).mean().values
    pr.round(3).to_csv(f"{TAB}/05_cluster_profile.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8)); ax[0].plot(list(sil), list(sil.values()), "o-", color="#264653"); ax[0].axvline(kbest, ls="--", c="r")
    ax[0].set_title(f"Silhouette score vs k (best k={kbest})"); ax[0].set_xlabel("k")
    pc = PCA(2).fit_transform(Ztr[sub]); sc_ = ax[1].scatter(pc[:, 0], pc[:, 1], c=ctr[sub], cmap="tab10", s=6, alpha=.6)
    ax[1].set_title("Traffic-state clusters (PCA projection)"); ax[1].legend(*sc_.legend_elements(), title="cluster")
    savefig("07_clustering")

    def add_cluster(X, c):
        X = X.copy()
        for k in range(kbest): X[f"cluster_{k}"] = (c == k).astype(float)
        return X
    Xtr2, Xte2 = add_cluster(Xtr1, ctr), add_cluster(Xte1, cte)

    rf0 = RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=SEED).fit(Xtr2, ytr)
    imp = pd.Series(rf0.feature_importances_, Xtr2.columns).sort_values(ascending=False)
    mi = pd.Series(mutual_info_classif(Xtr2.sample(min(8000, len(Xtr2)), random_state=SEED), pd.Series(ytr, index=Xtr2.index).loc[Xtr2.sample(min(8000, len(Xtr2)), random_state=SEED).index], random_state=SEED), index=Xtr2.columns)
    cum = imp.cumsum(); sel = list(imp.index[:int((cum < .95).sum()) + 1])
    pd.DataFrame({"rf_importance": imp, "cum_importance": cum, "selected": imp.index.isin(sel)}).to_csv(f"{TAB}/06_feature_selection.csv")
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    cols = ["#2a9d8f" if f in sel else "#bbb" for f in imp.index]
    ax[0].barh(imp.index[::-1], imp.values[::-1], color=cols[::-1]); ax[0].set_title(f"RF importance (green = selected, {len(sel)}/{len(imp)})")
    mis = mi.sort_values(); ax[1].barh(mis.index, mis.values, color="#457b9d"); ax[1].set_title("Mutual information with target")
    savefig("08_feature_selection")
    Xtr3, Xte3 = Xtr2[sel], Xte2[sel]
    print(f"features: raw {Xtr.shape[1]} -> corr-filter {len(keep1)} -> +cluster {Xtr2.shape[1]} -> selected {len(sel)}  [{time.time()-t0:.0f}s]")

    # ---------------- train / CV / test
    models = get_models(); res, cvs, preds, probas, fitted, fit_t = [], {}, {}, {}, {}, {}
    for n, m in models.items():
        s = time.time(); f = []
        for a, b in cv.split(Xtr3, ytr):
            from sklearn.base import clone
            mm = clone(m).fit(Xtr3.iloc[a], ytr[a]); f.append(f1_score(ytr[b], mm.predict(Xtr3.iloc[b]), average="macro"))
        cvs[n] = f
        m.fit(Xtr3, ytr); fit_t[n] = time.time() - s; fitted[n] = m
        preds[n] = m.predict(Xte3); probas[n] = m.predict_proba(Xte3)
        r = metrics(yte, preds[n], probas[n]); lo, hi = boot_ci(yte, preds[n])
        r.update(Model=n, F1_CI_low=lo, F1_CI_high=hi, CV_F1_mean=np.mean(f), CV_F1_std=np.std(f), Time_s=fit_t[n]); res.append(r)
        print(f"  {n:20s} F1={r['F1_macro']:.4f} AUC={r['AUC_ROC']:.4f} acc={r['Accuracy']:.4f} [{fit_t[n]:.0f}s]")
    R = pd.DataFrame(res).set_index("Model").sort_values("F1_macro", ascending=False)
    if synth:   # persistence baseline: "next hour = current level"
        oh = np.eye(3)[persist_te]; b = metrics(yte, persist_te, oh * .97 + .01); lo, hi = boot_ci(yte, persist_te)
        b.update(F1_CI_low=lo, F1_CI_high=hi, CV_F1_mean=np.nan, CV_F1_std=np.nan, Time_s=0)
        R.loc["BASELINE: Persistence"] = pd.Series(b)
    R.round(4).to_csv(f"{TAB}/07_model_metrics_test.csv")
    best = R.drop(index=[i for i in R.index if "BASELINE" in i]).index[0]; print("BEST:", best)
    pd.DataFrame(cvs, index=[f"fold{i+1}" for i in range(5)]).round(4).to_csv(f"{TAB}/08_cv_f1_per_fold.csv")

    # ---------------- statistics
    cvdf = pd.DataFrame(cvs); fr = stats.friedmanchisquare(*[cvdf[c] for c in cvdf])
    pd.DataFrame({"test": ["Friedman (CV macro-F1, 5 folds x 8 models)"], "chi2": [fr.statistic], "p_value": [fr.pvalue]}).to_csv(f"{TAB}/09_friedman.csv", index=False)
    names = list(models); pw = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names: pw.loc[a, b] = 1.0 if a == b else mcnemar_exact(yte, preds[a], preds[b])
    others = [n for n in names if n != best]; pv = np.array([pw.loc[best, o] for o in others]); order = np.argsort(pv); holm = np.empty(len(pv)); run_max = 0
    for rnk, i in enumerate(order): run_max = max(run_max, min(1, pv[i]*(len(pv)-rnk))); holm[i] = run_max
    pd.DataFrame({"best_model": best, "compared_with": others, "mcnemar_p": pv, "holm_adj_p": holm, "significant_0.05": holm < .05,
                  "F1_diff": [R.loc[best, "F1_macro"] - R.loc[o, "F1_macro"] for o in others]}).round(5).to_csv(f"{TAB}/10_mcnemar_best_vs_others.csv", index=False)
    pw.round(5).to_csv(f"{TAB}/11_mcnemar_pairwise_matrix.csv")

    # per-class
    rows = []
    for n in names:
        rp = classification_report(yte, preds[n], target_names=CLASSES, output_dict=True, zero_division=0)
        for c in CLASSES: rows.append((n, c, rp[c]["precision"], rp[c]["recall"], rp[c]["f1-score"], rp[c]["support"]))
    pc_df = pd.DataFrame(rows, columns=["Model", "Class", "Precision", "Recall", "F1", "Support"]); pc_df.round(4).to_csv(f"{TAB}/12_per_class_metrics_all_models.csv", index=False)
    pd.DataFrame(classification_report(yte, preds[best], target_names=CLASSES, output_dict=True)).T.round(4).to_csv(f"{TAB}/13_classification_report_best.csv")
    pd.DataFrame(confusion_matrix(yte, preds[best]), index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES]).to_csv(f"{TAB}/14_confusion_matrix_best.csv")

    # ---------------- result figures
    Rm = R.copy(); mets = ["Accuracy", "Precision", "Recall", "F1_macro", "AUC_ROC"]
    Rm[mets].plot(kind="bar", figsize=(14, 5.5), width=.8, colormap="viridis"); lo_ = max(0, Rm[mets].min().min() - .08)
    plt.ylim(lo_, 1.0); plt.title("Model comparison on held-out test set"); plt.xticks(rotation=30, ha="right"); plt.legend(ncol=5, loc="lower center"); savefig("09_model_comparison")

    fig, ax = plt.subplots(2, 4, figsize=(19, 9))
    for a, n in zip(ax.ravel(), names):
        cmx = confusion_matrix(yte, preds[n], normalize="true"); sns.heatmap(cmx, annot=True, fmt=".2f", cmap="Blues", cbar=False, xticklabels=CLASSES, yticklabels=CLASSES, ax=a, vmin=0, vmax=1)
        a.set_title(f"{n}\nF1={R.loc[n,'F1_macro']:.3f}"); a.set_xlabel("Predicted"); a.set_ylabel("True")
    savefig("10_confusion_matrices_all")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    cmx = confusion_matrix(yte, preds[best])
    sns.heatmap(cmx, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[0]); ax[0].set_title(f"{best}: counts")
    sns.heatmap(confusion_matrix(yte, preds[best], normalize="true"), annot=True, fmt=".2%", cmap="Greens", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[1]); ax[1].set_title("row-normalised (recall)")
    for a in ax: a.set_xlabel("Predicted"); a.set_ylabel("True")
    savefig("11_confusion_best")

    Yb = label_binarize(yte, classes=[0, 1, 2]); fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for k, c in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(Yb[:, k], probas[best][:, k]); ax[0].plot(fpr, tpr, c=PAL[c], lw=2, label=f"{c} (AUC={auc(fpr, tpr):.3f})")
        p, r, _ = precision_recall_curve(Yb[:, k], probas[best][:, k]); ax[1].plot(r, p, c=PAL[c], lw=2, label=c)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title(f"{best}: per-class ROC (OvR)"); ax[0].legend(); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
    ax[1].set_title("Precision-Recall"); ax[1].legend(); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    for n in names:   # macro ROC all models
        g = np.linspace(0, 1, 200); tp = []
        for k in range(3):
            f_, t_, _ = roc_curve(Yb[:, k], probas[n][:, k]); tp.append(np.interp(g, f_, t_))
        ax[2].plot(g, np.mean(tp, 0), label=f"{n} ({R.loc[n,'AUC_ROC']:.3f})")
    ax[2].plot([0, 1], [0, 1], "k--"); ax[2].set_title("Macro-average ROC, all models"); ax[2].legend(fontsize=7); ax[2].set_xlabel("FPR")
    savefig("12_roc_pr_curves")

    plt.figure(figsize=(11, 5)); pd.DataFrame(cvs).plot(kind="box", ax=plt.gca(), rot=30); plt.ylabel("macro-F1"); plt.title("Time-series CV macro-F1 (5 folds)"); savefig("13_cv_boxplot")

    ang = np.linspace(0, 2*np.pi, len(mets), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(8, 8)); ax = plt.subplot(111, polar=True)
    for n in names:
        v = R.loc[n, mets].tolist(); v += v[:1]; ax.plot(ang, v, lw=1.8, label=n); ax.fill(ang, v, alpha=.04)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(mets); ax.set_ylim(max(0, R.loc[names, mets].min().min() - .05), 1); ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8); ax.set_title("Radar: metric profile", y=1.08)
    savefig("14_radar")

    plt.figure(figsize=(8, 6.5)); sns.heatmap(pw.astype(float), annot=True, fmt=".3f", cmap="RdYlGn_r", vmin=0, vmax=.2, cbar_kws={"label": "McNemar p"}); plt.title("Pairwise McNemar exact p-values (test set)\nlow = significantly different"); savefig("15_mcnemar_heatmap")

    pcp = pc_df.pivot(index="Model", columns="Class", values="F1")[CLASSES]; plt.figure(figsize=(7, 5)); sns.heatmap(pcp, annot=True, fmt=".3f", cmap="YlGnBu"); plt.title("Per-class F1 by model"); savefig("16_per_class_f1_heatmap")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for k, c in enumerate(CLASSES):
        fo, mp = calibration_curve(Yb[:, k], probas[best][:, k], n_bins=10, strategy="quantile"); ax[k].plot(mp, fo, "o-", c=PAL[c]); ax[k].plot([0, 1], [0, 1], "k--"); ax[k].set_title(f"Calibration - {c}"); ax[k].set_xlabel("mean predicted prob"); ax[k].set_ylabel("observed frequency")
    savefig("17_calibration_best")

    from sklearn.base import clone
    tsz, trs, vas = learning_curve(clone(models[best]), Xtr3, ytr, cv=TimeSeriesSplit(3), scoring="f1_macro", train_sizes=np.linspace(.2, 1, 5), n_jobs=1)
    plt.figure(figsize=(7, 5)); plt.plot(tsz, trs.mean(1), "o-", label="train"); plt.plot(tsz, vas.mean(1), "s-", label="validation")
    plt.fill_between(tsz, vas.mean(1)-vas.std(1), vas.mean(1)+vas.std(1), alpha=.2); plt.legend(); plt.xlabel("training rows"); plt.ylabel("macro-F1"); plt.title(f"Learning curve - {best}"); savefig("18_learning_curve")

    ix = np.random.default_rng(SEED).choice(len(Xte3), min(5000, len(Xte3)), replace=False)
    pi = permutation_importance(fitted[best], Xte3.iloc[ix], yte[ix], scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=1)
    pim = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, index=Xte3.columns).sort_values("mean", ascending=False); pim.round(5).to_csv(f"{TAB}/15_permutation_importance_best.csv")
    plt.figure(figsize=(8, 7)); t15 = pim.head(15)[::-1]; plt.barh(t15.index, t15["mean"], xerr=t15["std"], color="#e76f51"); plt.title(f"Permutation importance (drop in macro-F1) - {best}"); savefig("19_permutation_importance")

    if synth:
        dte = d_full[te].reset_index(drop=True); seg = dte.segment_id.iloc[0]; mk = (dte.segment_id == seg).values
        sx = dte[mk].iloc[:168]; pp = preds[best][mk][:168]
        plt.figure(figsize=(14, 4)); plt.step(range(len(sx)), sx.target.values, where="mid", lw=2.5, label="actual (t+1)", c="#264653"); plt.step(range(len(sx)), pp, where="mid", ls="--", lw=1.8, label=f"{best} prediction", c="#e63946")
        plt.yticks([0, 1, 2], CLASSES); plt.xlabel("hours (first test week, one segment)"); plt.title("Actual vs predicted congestion level"); plt.legend(); savefig("20_timeseries_actual_vs_pred")

    # ---------------- ablations (does each claimed contribution help?)
    ab = []
    def fit_eval(Xa, Xb, label, nm="LightGBM"):
        m = clone(models[nm]).fit(Xa, ytr); p = m.predict(Xb); pr_ = m.predict_proba(Xb); ab.append((label, nm, f1_score(yte, p, average="macro"), roc_auc_score(yte, pr_, multi_class="ovr"), accuracy_score(yte, p)))
    base_cols = [c for c in sel if not c.startswith("cluster_")]
    for nm in ["LightGBM", "Random Forest"]:
        fit_eval(Xtr3, Xte3, "Selected feats + clusters (main)", nm)
        fit_eval(Xtr3[base_cols], Xte3[base_cols], "Without clustering", nm)
        fit_eval(Xtr, Xte, "All raw features (no selection/cluster)", nm)
        if synth:
            nolag = [c for c in Xtr.columns if "lag" not in c and "roll" not in c and "delta" not in c]
            fit_eval(Xtr[nolag], Xte[nolag], "No lag/rolling features", nm)
            nowx = [c for c in Xtr.columns if not c.startswith("weather_") and c not in ["temperature", "accident"]]
            fit_eval(Xtr[nowx], Xte[nowx], "No weather/accident features", nm)
    AB = pd.DataFrame(ab, columns=["Setting", "Model", "F1_macro", "AUC_ROC", "Accuracy"]); AB.round(4).to_csv(f"{TAB}/16_ablation.csv", index=False)
    plt.figure(figsize=(11, 5)); sns.barplot(data=AB, y="Setting", x="F1_macro", hue="Model"); plt.xlim(max(0, AB.F1_macro.min() - .05), AB.F1_macro.max() + .02)
    if synth: plt.axvline(R.loc["BASELINE: Persistence", "F1_macro"], c="k", ls="--", label="persistence baseline")
    plt.legend(); plt.title("Ablation: which design choices actually matter?"); savefig("21_ablation")
    print(AB.round(4).to_string()); print(R[["Accuracy", "Precision", "Recall", "F1_macro", "AUC_ROC", "MCC"]].round(4).to_string())
    print(f"done in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv"); ap.add_argument("--target", default="Congestion_Level"); run(ap.parse_args())
