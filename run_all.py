"""
Run the full pipeline on 3 datasets and compare:   python run_all.py ds3 | ds4a | ds4b | compare
  ds3  = smart_mobility_dataset.csv   (5000 rows, 5-min, 3 classes)
  ds4a = Traffic.csv                  (2976 rows, 15-min, 4 classes)
  ds4b = TrafficTwoMonth.csv          (5952 rows, 15-min, 4 classes)
Main task = FORECAST next-step traffic class (chronological split). Controls: nowcast without / with label-defining columns.
"""
import sys, warnings, time, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, learning_curve, permutation_test_score
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score,
    matthews_corrcoef, cohen_kappa_score, log_loss, confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, silhouette_score)
import main as M
warnings.filterwarnings("ignore"); SEED = 42; sns.set_theme(style="whitegrid", context="notebook")

def palette(cl): return {3: ["#2a9d8f", "#e9c46a", "#e63946"], 4: ["#2a9d8f", "#4cc9f0", "#f4a261", "#e63946"]}[len(cl)]

def metr(y, p, pr, K):
    try: a = roc_auc_score(y, pr, multi_class="ovr", average="macro", labels=list(range(K)))
    except Exception: a = np.nan
    return dict(Accuracy=accuracy_score(y, p), Balanced_Acc=balanced_accuracy_score(y, p), Precision=precision_score(y, p, average="macro", zero_division=0),
                Recall=recall_score(y, p, average="macro", zero_division=0), F1_macro=f1_score(y, p, average="macro"), F1_weighted=f1_score(y, p, average="weighted"),
                AUC_ROC=a, MCC=matthews_corrcoef(y, p), Kappa=cohen_kappa_score(y, p), LogLoss=log_loss(y, np.clip(pr, 1e-6, 1), labels=list(range(K))))

# =========================================================== DATASET BUILDERS
def build_ds3():
    d = pd.read_csv("data/smart_mobility_dataset.csv", parse_dates=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    classes = ["Low", "Medium", "High"]; d["cur"] = d.Traffic_Condition.map({c: i for i, c in enumerate(classes)})
    d["target"] = d.cur.shift(-1)
    for c, n in [("Vehicle_Count", "veh"), ("Traffic_Speed_kmh", "speed"), ("Road_Occupancy_%", "occ")]:
        for k in (1, 2): d[f"{n}_lag{k}"] = d[c].shift(k)
        d[f"{n}_roll5"] = d[c].rolling(5).mean()
    mn = d.Timestamp.dt.hour*60 + d.Timestamp.dt.minute; d["hour_sin"], d["hour_cos"] = np.sin(2*np.pi*mn/1440), np.cos(2*np.pi*mn/1440)
    d["cur_level_code"] = d.cur
    raw = d.copy(); d = d.dropna(subset=["veh_lag2", "veh_roll5", "target"]).reset_index(drop=True)
    X = pd.get_dummies(d.drop(columns=["Timestamp", "Traffic_Condition", "cur", "target"]), columns=["Traffic_Light_State", "Weather_Condition"]).astype(float)
    num = ["Vehicle_Count", "Traffic_Speed_kmh", "Road_Occupancy_%", "Latitude", "Longitude", "Accident_Report", "Sentiment_Score", "Ride_Sharing_Demand", "Parking_Availability", "Emission_Levels_g_km", "Energy_Consumption_L_h"]
    return dict(tag="ds3", title="smart_mobility_dataset.csv", raw=pd.read_csv("data/smart_mobility_dataset.csv"), d=d, X=X, y=d.target.astype(int).values, ycur=d.cur.astype(int).values, classes=classes,
                rule_ex=["vehicle", "veh_", "speed", "occ", "cur_level"], cl_cols=["Vehicle_Count", "Traffic_Speed_kmh", "Road_Occupancy_%", "hour_sin", "hour_cos"], num=num, step="5 min",
                time_only=["hour_sin", "hour_cos"], lag_key=["lag", "roll"], corr_thr=.9)

def build_ds4(path, tag):
    e = pd.read_csv(path); classes = ["Low", "Normal", "High", "Heavy"]            # ordered by mean Total
    e["cur"] = e["Traffic Situation"].map({"low": 0, "normal": 1, "high": 2, "heavy": 3}); e["target"] = e.cur.shift(-1)
    e["ts"] = pd.Timestamp("2023-10-10") + pd.to_timedelta(np.arange(len(e))*15, unit="min")
    tt = pd.to_datetime(e.Time, format="%I:%M:%S %p"); e["hour"] = tt.dt.hour                  # hour/weekday taken from the file's own columns (Date repeats every 31 rows-days; ts is order-only)
    e = e.rename(columns={"Total": "TotalCount"}); T = e.TotalCount
    for k in (1, 2, 3, 4): e[f"total_lag{k}"] = T.shift(k)
    e["car_lag1"], e["truck_lag1"], e["bus_lag1"] = e.CarCount.shift(1), e.TruckCount.shift(1), e.BusCount.shift(1)
    e["total_roll4"], e["total_roll8"] = T.rolling(4).mean(), T.rolling(8).mean(); e["total_diff1"] = T.diff()
    e["total_yday"], e["total_yday_next"] = T.shift(96), T.shift(95)               # same slot yesterday / yesterday's next slot
    e["truck_share"], e["car_share"] = e.TruckCount/T, e.CarCount/T
    mn = tt.dt.hour*60 + tt.dt.minute; e["hour_sin"], e["hour_cos"] = np.sin(2*np.pi*mn/1440), np.cos(2*np.pi*mn/1440)
    e["is_weekend"] = e["Day of the week"].isin(["Saturday", "Sunday"]).astype(int); e["dow"] = e["Day of the week"]; e["cur_level_code"] = e.cur
    raw = e.copy(); d = e.dropna(subset=["total_yday", "target"]).reset_index(drop=True)
    X = pd.get_dummies(d[["CarCount", "BikeCount", "BusCount", "TruckCount", "TotalCount", "total_lag1", "total_lag2", "total_lag3", "total_lag4", "car_lag1", "truck_lag1", "bus_lag1", "total_roll4", "total_roll8",
                          "total_diff1", "total_yday", "total_yday_next", "truck_share", "car_share", "hour_sin", "hour_cos", "is_weekend", "dow", "cur_level_code"]], columns=["dow"]).astype(float)
    return dict(tag=tag, title=os.path.basename(path), raw=pd.read_csv(path), d=d, X=X, y=d.target.astype(int).values, ycur=d.cur.astype(int).values, classes=classes,
                rule_ex=["count", "total", "share", "cur_level", "yday", "lag", "roll", "diff"], cl_cols=["CarCount", "TruckCount", "TotalCount", "hour_sin", "hour_cos"],
                num=["CarCount", "BikeCount", "BusCount", "TruckCount", "Total"], step="15 min", time_only=["hour_sin", "hour_cos", "is_weekend"] + [c for c in X.columns if c.startswith("dow_")],
                lag_key=["lag", "roll", "diff", "yday"], corr_thr=.95)


def build_metro():
    raw = pd.read_csv("data/Metro_Interstate_Traffic_Volume.csv", parse_dates=["date_time"]); classes = ["Low", "Medium", "High"]
    rep = {"raw_rows": len(raw), "duplicate_timestamps_removed": int(raw.date_time.duplicated().sum()), "temp_0K_sensor_errors": int((raw.temp == 0).sum()), "rain_gt_100mm_outliers": int((raw.rain_1h > 100).sum())}
    hol = raw.assign(day=raw.date_time.dt.normalize()).groupby("day").holiday.apply(lambda x: int((x != "None").any()))
    u = raw.drop_duplicates("date_time", keep="first").set_index("date_time").sort_index()
    u.loc[u.temp == 0, "temp"] = np.nan; u.loc[u.rain_1h > 100, "rain_1h"] = np.nan
    full = pd.date_range(u.index.min(), u.index.max(), freq="h"); rep["missing_hours_in_range"] = int(len(full) - len(u)); u = u.reindex(full)
    for c in ["temp", "rain_1h", "snow_1h", "clouds_all"]: u[c] = u[c].interpolate(limit=3, limit_direction="both")
    u["weather_main"] = u["weather_main"].ffill(limit=3).fillna("Unknown"); u["temp_c"] = u.temp - 273.15
    v = u.traffic_volume; e = pd.DataFrame(index=full); e["ts"] = full; e["traffic_volume"] = v.values; e["vol_next"] = v.shift(-1).values
    for k in (1, 2, 3, 23, 24, 167, 168): e[f"vol_lag{k}"] = v.shift(k).values
    e["vol_roll3"] = v.rolling(3, min_periods=3).mean().values; e["vol_roll24"] = v.rolling(24, min_periods=18).mean().values; e["vol_diff1"] = (v - v.shift(1)).values
    for c in ["temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_main"]: e[c] = u[c].values
    tn = e.ts + pd.Timedelta(hours=1)                                                  # target-hour calendar features (known in advance)
    e["hour_sin"], e["hour_cos"] = np.sin(2*np.pi*tn.dt.hour/24), np.cos(2*np.pi*tn.dt.hour/24); e["month_sin"], e["month_cos"] = np.sin(2*np.pi*tn.dt.month/12), np.cos(2*np.pi*tn.dt.month/12)
    e["dow_t"] = tn.dt.day_name().values; e["is_weekend_t"] = (tn.dt.dayofweek >= 5).astype(int).values; e["holiday_flag"] = tn.dt.normalize().map(hol).fillna(0).astype(int).values
    e["hour"] = e.ts.dt.hour; e["dow"] = e.ts.dt.day_name(); e["is_weekend"] = (e.ts.dt.dayofweek >= 5).astype(int)
    d = e.dropna(subset=["traffic_volume", "vol_next", "vol_lag168", "vol_lag167", "vol_lag24", "vol_lag23", "vol_lag3", "vol_roll3", "vol_roll24", "vol_diff1", "temp_c", "rain_1h", "snow_1h", "clouds_all"]).reset_index(drop=True)
    rep["usable_rows_after_lag_construction"] = len(d); cut = int(len(d)*.8); q1, q2 = d.traffic_volume[:cut].quantile([1/3, 2/3])           # class cut-offs fitted on TRAIN only
    cls = lambda x: np.where(x < q1, 0, np.where(x < q2, 1, 2)); d["cur"] = cls(d.traffic_volume.values); d["target"] = cls(d.vol_next.values); d["cur_level_code"] = d.cur
    rep["class_cutoffs_veh_per_hour"] = f"Low<{q1:.0f} | Medium<{q2:.0f} | High>={q2:.0f}"
    X = pd.get_dummies(d[["traffic_volume", "vol_lag1", "vol_lag2", "vol_lag3", "vol_lag23", "vol_lag24", "vol_lag167", "vol_lag168", "vol_roll3", "vol_roll24", "vol_diff1", "temp_c", "rain_1h", "snow_1h", "clouds_all",
                          "holiday_flag", "weather_main", "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_t", "is_weekend_t", "cur_level_code"]], columns=["weather_main", "dow_t"]).astype(float)
    acf_s = v.interpolate(limit_direction="both").values
    return dict(tag="ds5", title="Metro_Interstate_Traffic_Volume.csv (UCI, hourly I-94)", raw=raw, d=d, X=X, y=d.target.astype(int).values, ycur=d.cur.astype(int).values, classes=classes, rule_ex=["traffic_volume", "vol_", "cur_level"],
                cl_cols=["traffic_volume", "hour_sin", "hour_cos", "temp_c", "clouds_all"], num=["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"], step="1 h", time_only=["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend_t", "holiday_flag"] + [c for c in X.columns if c.startswith("dow_t_")],
                lag_key=["lag", "roll", "diff"], corr_thr=.95, vol="traffic_volume", acf_series=acf_s, acf_lines=[24, 168], week_n=168, fast=True, clean_report=rep)

# =========================================================== PIPELINE
def pipeline(B):
    t0 = time.time(); tag = B["tag"]; R_ = f"results_{tag}"; FIG, TAB = f"{R_}/figures", f"{R_}/tables"; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True); M.FIG, M.TAB = FIG, TAB
    sv = lambda n: M.savefig(n)
    X_all, y, ycur, classes, d, K = B["X"], B["y"], B["ycur"], B["classes"], B["d"], len(B["classes"]); PAL = dict(zip(classes, palette(classes)))
    cut = int(len(d)*.8); tr = np.arange(len(d)) < cut - 1; te = np.arange(len(d)) >= cut
    Xtr, Xte, ytr, yte = X_all[tr], X_all[te], y[tr], y[te]; persist = ycur[te]
    # ---- audit
    raw = B["raw"]; num = B["num"]; au = []
    for c in num:
        x = raw[c]; q1, q3 = x.quantile([.25, .75]); i = q3 - q1; xs = (x - x.min())/(x.max() - x.min())
        au.append(dict(feature=c, missing=int(x.isna().sum()), duplicated_rows=int(raw.duplicated().sum()), iqr_outliers=int(((x < q1-1.5*i) | (x > q3+1.5*i)).sum()), skew=x.skew(), KS_uniform_p=stats.kstest(xs, "uniform").pvalue, lag1_autocorr=x.autocorr(1)))
    pd.DataFrame(au).round(4).to_csv(f"{TAB}/01_data_audit.csv", index=False); raw[num].describe().T.round(3).to_csv(f"{TAB}/02_descriptive_stats.csv")
    if "clean_report" in B: pd.Series(B["clean_report"]).to_csv(f"{TAB}/00_cleaning_report.csv", header=["value"])
    cr = raw[num].corr(); cr.round(4).to_csv(f"{TAB}/03_correlation_matrix.csv")
    cd = pd.Series(y).map(dict(enumerate(classes))).value_counts().reindex(classes); pd.DataFrame({"count": cd, "percent": (cd/cd.sum()*100).round(2)}).to_csv(f"{TAB}/04_class_distribution.csv")
    print(f"[{tag}] X {X_all.shape} train {tr.sum()} test {te.sum()} classes {dict(cd)}")
    # ---- workflow
    steps = [(f"Raw CSV\n{B['title']}\n{len(raw)} rows", "#264653"), ("Audit & cleaning\nmissing, duplicates,\nIQR, KS-uniformity", "#2a9d8f"), ("Timeline & target\nnext-step class\n(forecasting)", "#2a9d8f"),
             ("Feature engineering\nlags, rolling, yesterday,\ncyclic time, one-hot", "#2a9d8f"), ("Chronological split\n80/20, 1-row gap", "#e9c46a"), ("KMeans clusters\n(k by silhouette)", "#f4a261"),
             ("Corr filter +\nfeature selection\n(RF 95% cum.)", "#f4a261"), ("8 ML models +\n3 baselines", "#e76f51"), ("Evaluation\nTS-CV + test set\nACC/P/R/F1/AUC/MCC", "#9d4edd"),
             ("Statistics & controls\nCI, Friedman, McNemar,\npermutation test, leakage", "#9d4edd")]
    fig, ax = plt.subplots(figsize=(17, 6.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); pos = [(i*2+.05, 2.0) for i in range(5)] + [((4-i)*2+.05, .5) for i in range(5)]
    for k, ((t, c), (x, yy)) in enumerate(zip(steps, pos)):
        ax.add_patch(FancyBboxPatch((x, yy), 1.8, 1.0, boxstyle="round,pad=0.03", fc=c, ec="none")); ax.text(x+.9, yy+.5, t, ha="center", va="center", color="black" if c == "#e9c46a" else "white", fontsize=9.5, fontweight="bold"); ax.text(x+.08, yy+1.06, str(k+1), fontsize=11, fontweight="bold", color=c)
        if k < 9:
            nx, ny = pos[k+1]
            if k == 4: ax.annotate("", xy=(nx+.9, ny+1.03), xytext=(x+.9, yy-.03), arrowprops=dict(arrowstyle="-|>", lw=2, color="#444"))
            elif k < 4: ax.annotate("", xy=(nx-.03, ny+.5), xytext=(x+1.83, yy+.5), arrowprops=dict(arrowstyle="-|>", lw=2, color="#444"))
            else: ax.annotate("", xy=(nx+1.83, ny+.5), xytext=(x-.03, yy+.5), arrowprops=dict(arrowstyle="-|>", lw=2, color="#444"))
    ax.set_title(f"Workflow - {B['title']}", fontsize=14, fontweight="bold"); sv("01_workflow")
    # ---- EDA
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); sns.barplot(x=cd.index, y=cd.values, palette=list(PAL.values()), ax=ax[0])
    for i, v in enumerate(cd.values): ax[0].text(i, v, f"{v/cd.sum()*100:.1f}%", ha="center", va="bottom")
    ax[0].set_title("Class distribution (target)"); ax[1].pie(cd.values, labels=classes, colors=list(PAL.values()), autopct="%1.1f%%", startangle=90); sv("02_class_distribution")
    nc = len(num); fig, ax = plt.subplots(2, (nc+1)//2, figsize=(4.2*((nc+1)//2), 7)); 
    for a, c in zip(ax.ravel(), num): a.hist(raw[c], bins=30, color="#457b9d", edgecolor="white"); a.set_title(c, fontsize=9)
    for a in ax.ravel()[nc:]: a.axis("off")
    sv("03_distributions")
    plt.figure(figsize=(max(7, nc*.8), max(6, nc*.7))); sns.heatmap(cr, cmap="coolwarm", center=0, annot=True, fmt=".2f", vmin=-1, vmax=1, annot_kws={"size": 7}); plt.title("Correlation matrix (raw numeric columns)"); sv("04_correlation_heatmap")
    if tag != "ds3":
        dd = d.assign(lvl=d.cur.map(dict(enumerate(classes))))
        fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
        dd["wk"] = np.where(dd.is_weekend == 1, "Weekend", "Weekday"); vcol = B.get("vol", "TotalCount"); sns.lineplot(data=dd, x="hour", y=vcol, hue="wk", ax=ax[0], errorbar="sd"); ax[0].set_title("Total vehicles by hour (mean +/- sd)")
        pv = dd.pivot_table(index=dd["dow"], columns="hour", values=vcol, aggfunc="mean").reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]); sns.heatmap(pv, cmap="YlOrRd", ax=ax[1]); ax[1].set_title("Mean traffic: weekday x hour")
        ct = pd.crosstab(dd.hour, dd.lvl, normalize="index")[classes]; ct.plot(kind="bar", stacked=True, color=list(PAL.values()), ax=ax[2], width=.9); ax[2].set_title("Traffic class share by hour"); ax[2].legend(fontsize=7)
        sv("05_temporal_patterns")
        n_ = min(len(dd), B.get("week_n", 96*7)); plt.figure(figsize=(15, 4)); plt.plot(dd.ts[:n_], dd[vcol][:n_], c="#264653", lw=1)
        for k, c in enumerate(classes): m_ = dd.cur[:n_] == k; plt.scatter(dd.ts[:n_][m_], dd[vcol][:n_][m_], s=6, c=PAL[c], label=c, zorder=3)
        plt.legend(); plt.title("First week: Total traffic coloured by class"); sv("06_timeseries_week")
        from statsmodels.tsa.stattools import acf
        plt.figure(figsize=(9, 3.8)); sr = B["acf_series"] if "acf_series" in B else raw["Total"].values; plt.bar(range(1, 200), acf(sr, nlags=199)[1:], color="#457b9d")
        for L_ in B.get("acf_lines", [96]): plt.axvline(L_, c="r", ls="--", label=f"lag {L_}")
        plt.legend(); plt.title("Autocorrelation of traffic volume (strong daily/weekly cycle = real structure)"); sv("07_autocorrelation")
    else:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.2)); 
        for a, c in zip(ax, ["Traffic_Light_State", "Weather_Condition", "Accident_Report"]):
            pd.crosstab(raw[c], raw.Traffic_Condition, normalize="index")[classes].plot(kind="bar", stacked=True, color=list(PAL.values()), ax=a); a.set_title(f"Class by {c}"); a.tick_params(axis="x", rotation=0)
        sv("05_categorical_vs_class")
    # ---- feature tests
    ft = []
    for c in Xtr.columns:
        if Xtr[c].nunique() <= 2:
            ct = pd.crosstab(Xtr[c], ytr)
            if ct.shape[0] < 2: continue
            chi2, p, _, _ = stats.chi2_contingency(ct); ft.append((c, "Chi-square", chi2, p))
        else: F, p = stats.f_oneway(*[Xtr[c].values[ytr == k] for k in range(K) if (ytr == k).sum() > 1]); ft.append((c, "ANOVA F", F, p))
    ft = pd.DataFrame(ft, columns=["feature", "test", "statistic", "p_value"]); ft["p_BH_adjusted"] = stats.false_discovery_control(ft.p_value.values); ft["sig_after_FDR"] = ft.p_BH_adjusted < .05
    ft.sort_values("p_value").to_csv(f"{TAB}/05_feature_vs_target_tests.csv", index=False)
    # ---- corr filter, clusters, selection
    cm = Xtr[[c for c in Xtr.columns if Xtr[c].nunique() > 2]].corr().abs(); up = cm.where(np.triu(np.ones(cm.shape), 1).astype(bool)); dropc = [c for c in up.columns if (up[c] > B["corr_thr"]).any()]
    keep1 = [c for c in Xtr.columns if c not in dropc]; Xtr1, Xte1 = Xtr[keep1], Xte[keep1]; cl = [c for c in B["cl_cols"] if c in keep1] or keep1[:5]
    sc = StandardScaler().fit(Xtr1[cl]); Z = sc.transform(Xtr1[cl]); sub = np.random.default_rng(SEED).choice(len(Z), min(4000, len(Z)), replace=False)
    sil = {k: silhouette_score(Z[sub], KMeans(k, n_init=5, random_state=SEED).fit_predict(Z[sub])) for k in range(2, 8)}; kb = max(sil, key=sil.get)
    km = KMeans(kb, n_init=10, random_state=SEED).fit(Z); ctr, cte = km.predict(Z), km.predict(sc.transform(Xte1[cl]))
    pr = Xtr1[cl].assign(cluster=ctr).groupby("cluster").mean(); pr["size"] = np.bincount(ctr)
    for k in range(K): pr[f"P({classes[k]})"] = pd.Series(ytr == k).groupby(ctr).mean().values
    pr.round(3).to_csv(f"{TAB}/06_cluster_profile.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8)); ax[0].plot(list(sil), list(sil.values()), "o-", c="#264653"); ax[0].axvline(kb, ls="--", c="r"); ax[0].set_title(f"Silhouette vs k (best k={kb}, {max(sil.values()):.2f})")
    pc = PCA(2).fit_transform(Z[sub]); s_ = ax[1].scatter(pc[:, 0], pc[:, 1], c=ctr[sub], cmap="tab10", s=7, alpha=.6); ax[1].set_title("Clusters (PCA)"); ax[1].legend(*s_.legend_elements(), title="cluster"); sv("08_clustering")
    def addc(X, c):
        X = X.copy()
        for k in range(kb): X[f"cluster_{k}"] = (c == k).astype(float)
        return X
    Xtr2, Xte2 = addc(Xtr1, ctr), addc(Xte1, cte)
    rf0 = RandomForestClassifier(150 if B.get("fast") else 300, min_samples_leaf=2, n_jobs=-1, random_state=SEED).fit(Xtr2, ytr); imp = pd.Series(rf0.feature_importances_, Xtr2.columns).sort_values(ascending=False); cum = imp.cumsum()
    sel = list(imp.index[:int((cum < .95).sum()) + 1]); mi = pd.Series(mutual_info_classif(Xtr2, ytr, random_state=SEED), index=Xtr2.columns)
    pd.DataFrame({"rf_importance": imp, "cum_importance": cum, "selected": imp.index.isin(sel), "mutual_info": mi.reindex(imp.index)}).to_csv(f"{TAB}/07_feature_selection.csv")
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.5)); ax[0].barh(imp.index[::-1], imp.values[::-1], color=["#2a9d8f" if f in sel else "#bbb" for f in imp.index][::-1]); ax[0].set_title(f"RF importance (green selected {len(sel)}/{len(imp)})")
    ms = mi.sort_values(); ax[1].barh(ms.index, ms.values, color="#457b9d"); ax[1].set_title("Mutual information"); sv("09_feature_selection")
    Xtr3, Xte3 = Xtr2[sel], Xte2[sel]; print(f"[{tag}] features {Xtr.shape[1]} -> {len(keep1)} -> +cl {Xtr2.shape[1]} -> sel {len(sel)} [{time.time()-t0:.0f}s]")
    # ---- models
    models = M.get_models()
    if B.get("fast"):
        for m_ in models.values():
            try: m_.set_params(n_estimators=120)
            except Exception: pass
    res, cvs, preds, probas, fitted = [], {}, {}, {}, {}; cv = TimeSeriesSplit(5)
    for n, m in models.items():
        s = time.time(); f = [f1_score(ytr[b], clone(m).fit(Xtr3.iloc[a], ytr[a]).predict(Xtr3.iloc[b]), average="macro") for a, b in cv.split(Xtr3)]
        m.fit(Xtr3, ytr); fitted[n] = m; preds[n] = m.predict(Xte3); probas[n] = m.predict_proba(Xte3); cvs[n] = f
        r = metr(yte, preds[n], probas[n], K); lo, hi = M.boot_ci(yte, preds[n]); r.update(Model=n, Type="model", F1_CI_low=lo, F1_CI_high=hi, CV_F1_mean=np.mean(f), CV_F1_std=np.std(f), Time_s=time.time()-s); res.append(r)
        print(f"  {n:20s} F1={r['F1_macro']:.3f} acc={r['Accuracy']:.3f} auc={r['AUC_ROC']:.3f} [{r['Time_s']:.0f}s]")
    for nm, clf in [("BASELINE: Majority class", DummyClassifier(strategy="most_frequent")), ("BASELINE: Random (stratified)", DummyClassifier(strategy="stratified", random_state=SEED))]:
        clf.fit(Xtr3, ytr); p = clf.predict(Xte3); pp = np.clip(clf.predict_proba(Xte3), .01, .98); pp /= pp.sum(1, keepdims=True); r = metr(yte, p, pp, K); lo, hi = M.boot_ci(yte, p); r.update(Model=nm, Type="baseline", F1_CI_low=lo, F1_CI_high=hi); res.append(r)
    pp = .9*np.eye(K)[persist] + .1/K; r = metr(yte, persist, pp, K); lo, hi = M.boot_ci(yte, persist); r.update(Model="BASELINE: Persistence (next = current)", Type="baseline", F1_CI_low=lo, F1_CI_high=hi); res.append(r)
    R = pd.DataFrame(res).set_index("Model").sort_values("F1_macro", ascending=False); R.round(4).to_csv(f"{TAB}/08_model_metrics_test.csv"); names = list(models)
    best = R.loc[names].F1_macro.idxmax(); pd.DataFrame(cvs, index=[f"fold{i+1}" for i in range(5)]).round(4).to_csv(f"{TAB}/09_cv_f1_per_fold.csv"); print(f"[{tag}] BEST {best}")
    # ---- stats
    cvdf = pd.DataFrame(cvs); fr = stats.friedmanchisquare(*[cvdf[c] for c in cvdf]); maj = np.bincount(yte).max()/len(yte); k_ok = int((preds[best] == yte).sum()); bt = stats.binomtest(k_ok, len(yte), maj, alternative="greater")
    pe = (persist == yte); mb = (preds[best] == yte); n01, n10 = int((mb & ~pe).sum()), int((~mb & pe).sum()); mp = 1.0 if n01+n10 == 0 else stats.binomtest(n01, n01+n10, .5).pvalue
    pcl = clone(models[best])
    try: pcl.set_params(n_estimators=100)
    except Exception: pass
    npm = 15 if B.get("fast") else 60; Xp, yp = (Xtr3.iloc[-6000:], ytr[-6000:]) if B.get("fast") else (Xtr3, ytr)
    sc_, perm_scores, pval = permutation_test_score(pcl, Xp, yp, scoring="f1_macro", cv=TimeSeriesSplit(3 if B.get("fast") else 5), n_permutations=npm, random_state=SEED, n_jobs=1)
    pd.DataFrame([dict(test="Friedman across 8 models (CV macro-F1)", statistic=fr.statistic, p_value=fr.pvalue), dict(test=f"Exact binomial: {best} acc > majority rate ({maj:.3f})", statistic=k_ok/len(yte), p_value=bt.pvalue),
                  dict(test=f"McNemar: {best} vs persistence baseline", statistic=float(n01-n10), p_value=mp), dict(test=f"Label-permutation test ({npm} perms): {best} CV macro-F1", statistic=sc_, p_value=pval)]).round(6).to_csv(f"{TAB}/10_significance_tests.csv", index=False)
    pw = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names: pw.loc[a, b] = 1.0 if a == b else M.mcnemar_exact(yte, preds[a], preds[b])
    pw.round(5).to_csv(f"{TAB}/11_mcnemar_pairwise.csv"); rows = []
    for n in names:
        rp = classification_report(yte, preds[n], target_names=classes, output_dict=True, zero_division=0); rows += [(n, c, rp[c]["precision"], rp[c]["recall"], rp[c]["f1-score"], rp[c]["support"]) for c in classes]
    pcd = pd.DataFrame(rows, columns=["Model", "Class", "Precision", "Recall", "F1", "Support"]); pcd.round(4).to_csv(f"{TAB}/12_per_class_metrics.csv", index=False)
    pd.DataFrame(classification_report(yte, preds[best], target_names=classes, output_dict=True)).T.round(4).to_csv(f"{TAB}/13_classification_report_best.csv")
    pd.DataFrame(confusion_matrix(yte, preds[best]), index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes]).to_csv(f"{TAB}/14_confusion_matrix_best.csv")
    # ---- result figures
    mets = ["Accuracy", "Precision", "Recall", "F1_macro", "AUC_ROC"]; R[mets].plot(kind="bar", figsize=(15, 5.5), width=.8, colormap="viridis"); plt.axhline(1/K, c="r", ls="--", label="chance"); plt.ylim(0, 1.02); plt.title(f"{B['title']}: models vs baselines (test set)"); plt.xticks(rotation=30, ha="right"); plt.legend(ncol=6, fontsize=8, loc="lower right"); sv("10_model_comparison")
    fig, ax = plt.subplots(2, 4, figsize=(19, 9))
    for a, n in zip(ax.ravel(), names): sns.heatmap(confusion_matrix(yte, preds[n], normalize="true"), annot=True, fmt=".2f", cmap="Blues", cbar=False, xticklabels=classes, yticklabels=classes, ax=a, vmin=0, vmax=1); a.set_title(f"{n}\nacc={R.loc[n,'Accuracy']:.3f} F1={R.loc[n,'F1_macro']:.3f}"); a.set_xlabel("Predicted"); a.set_ylabel("True")
    sv("11_confusion_matrices_all")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5)); sns.heatmap(confusion_matrix(yte, preds[best]), annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax[0]); ax[0].set_title(f"{best}: counts")
    sns.heatmap(confusion_matrix(yte, preds[best], normalize="true"), annot=True, fmt=".1%", cmap="Greens", xticklabels=classes, yticklabels=classes, ax=ax[1]); ax[1].set_title("row-normalised (recall)")
    for a in ax: a.set_xlabel("Predicted"); a.set_ylabel("True")
    sv("12_confusion_best"); Yb = label_binarize(yte, classes=list(range(K))); fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for k, c in enumerate(classes):
        f_, t_, _ = roc_curve(Yb[:, k], probas[best][:, k]); ax[0].plot(f_, t_, c=PAL[c], lw=2, label=f"{c} (AUC={auc(f_, t_):.3f})"); p_, r_, _ = precision_recall_curve(Yb[:, k], probas[best][:, k]); ax[1].plot(r_, p_, c=PAL[c], lw=2, label=c)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title(f"{best}: ROC (OvR)"); ax[0].legend(); ax[1].set_title("Precision-Recall"); ax[1].legend()
    for n in names: g = np.linspace(0, 1, 200); ax[2].plot(g, np.mean([np.interp(g, *roc_curve(Yb[:, k], probas[n][:, k])[:2]) for k in range(K)], 0), label=f"{n} ({R.loc[n,'AUC_ROC']:.3f})")
    ax[2].plot([0, 1], [0, 1], "k--"); ax[2].set_title("Macro ROC, all models"); ax[2].legend(fontsize=7); sv("13_roc_pr_curves")
    plt.figure(figsize=(11, 5)); cvdf.plot(kind="box", ax=plt.gca(), rot=30); plt.axhline(1/K, c="r", ls="--"); plt.ylabel("macro-F1"); plt.title("Time-series CV macro-F1 (red = chance)"); sv("14_cv_boxplot")
    ang = np.linspace(0, 2*np.pi, len(mets), endpoint=False).tolist(); ang += ang[:1]; plt.figure(figsize=(8, 8)); ax = plt.subplot(111, polar=True)
    for n in names: v = R.loc[n, mets].tolist(); v += v[:1]; ax.plot(ang, v, lw=1.8, label=n); ax.fill(ang, v, alpha=.04)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(mets); ax.set_ylim(max(0, R.loc[names, mets].min().min()-.05), 1); ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8); ax.set_title("Radar", y=1.08); sv("15_radar")
    plt.figure(figsize=(8, 6.5)); sns.heatmap(pw.astype(float), annot=True, fmt=".2f", cmap="RdYlGn_r", vmin=0, vmax=.2); plt.title("Pairwise McNemar p-values (low = different)"); sv("16_mcnemar_heatmap")
    plt.figure(figsize=(7, 5)); sns.heatmap(pcd.pivot(index="Model", columns="Class", values="F1")[classes], annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1); plt.title("Per-class F1"); sv("17_per_class_f1")
    fig, ax = plt.subplots(1, K, figsize=(4.6*K, 4.6))
    for k, c in enumerate(classes):
        try: fo, mp_ = calibration_curve(Yb[:, k], probas[best][:, k], n_bins=8, strategy="quantile"); ax[k].plot(mp_, fo, "o-", c=PAL[c])
        except Exception: pass
        ax[k].plot([0, 1], [0, 1], "k--"); ax[k].set_title(f"Calibration - {c}")
    sv("18_calibration")
    tsz, trs, vas = learning_curve(clone(models[best]), Xtr3, ytr, cv=TimeSeriesSplit(3), scoring="f1_macro", train_sizes=np.linspace(.3, 1, 5)); plt.figure(figsize=(7, 5)); plt.plot(tsz, trs.mean(1), "o-", label="train"); plt.plot(tsz, vas.mean(1), "s-", label="validation"); plt.axhline(1/K, c="r", ls="--", label="chance"); plt.legend(); plt.title(f"Learning curve - {best}"); sv("19_learning_curve")
    pi = permutation_importance(fitted[best], Xte3.iloc[:4000], yte[:4000], scoring="f1_macro", n_repeats=5, random_state=SEED); pim = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, index=Xte3.columns).sort_values("mean", ascending=False); pim.round(5).to_csv(f"{TAB}/15_permutation_importance.csv")
    plt.figure(figsize=(8, 6)); t = pim.head(15)[::-1]; plt.barh(t.index, t["mean"], xerr=t["std"], color="#e76f51"); plt.title(f"Permutation importance - {best}"); sv("20_permutation_importance")
    plt.figure(figsize=(8, 5)); plt.hist(perm_scores, bins=15, color="#adb5bd", label="shuffled labels"); plt.axvline(sc_, c="r", lw=2, label=f"real ({sc_:.3f}), p={pval:.3f}"); plt.legend(); plt.xlabel("CV macro-F1"); plt.title(f"Permutation test - {best}"); sv("21_permutation_test")
    n_ = min(300, te.sum()); plt.figure(figsize=(15, 4)); plt.step(range(n_), yte[:n_], where="mid", lw=2.5, c="#264653", label="actual (t+1)"); plt.step(range(n_), preds[best][:n_], where="mid", ls="--", lw=1.6, c="#e63946", label=f"{best}"); plt.yticks(range(K), classes); plt.legend(); plt.title(f"First {n_} test steps: actual vs predicted"); sv("22_timeseries_actual_vs_pred")
    # ---- ablation + control
    low = lambda s: s.lower(); ab = []
    lagc = [c for c in Xtr.columns if any(k in c for k in B["lag_key"])]; clc = [c for c in Xtr3.columns if c.startswith("cluster_")]
    sets = {"Main (selected + clusters)": (Xtr3, Xte3), "Without clustering": (Xtr3.drop(columns=clc), Xte3.drop(columns=clc)), "All features (no selection/cluster)": (Xtr, Xte),
            "Without lag/rolling/yesterday": (Xtr.drop(columns=lagc), Xte.drop(columns=lagc)), "Time features only": (Xtr[[c for c in B["time_only"] if c in Xtr]], Xte[[c for c in B["time_only"] if c in Xte]])}
    wcols = [c for c in Xtr.columns if c.startswith("weather_main_") or c in ["temp_c", "rain_1h", "snow_1h", "clouds_all", "holiday_flag"]]
    if wcols: sets["Without weather & holiday"] = (Xtr.drop(columns=wcols), Xte.drop(columns=wcols)); sets["Weather & holiday + time only (no traffic lags)"] = (Xtr[[c for c in Xtr.columns if c in wcols or c in B["time_only"]]], Xte[[c for c in Xte.columns if c in wcols or c in B["time_only"]]])
    for nm in ["LightGBM", "Random Forest"]:
        for lab, (a, b) in sets.items():
            m = clone(models[nm]).fit(a, ytr); p = m.predict(b); ab.append((lab, nm, f1_score(yte, p, average="macro"), accuracy_score(yte, p), roc_auc_score(yte, m.predict_proba(b), multi_class="ovr")))
    AB = pd.DataFrame(ab, columns=["Setting", "Model", "F1_macro", "Accuracy", "AUC_ROC"]); AB.round(4).to_csv(f"{TAB}/16_ablation.csv", index=False)
    plt.figure(figsize=(11, 5)); sns.barplot(data=AB, y="Setting", x="Accuracy", hue="Model"); plt.axvline(R.loc["BASELINE: Persistence (next = current)", "Accuracy"], c="k", ls="--", label="persistence"); plt.axvline(R.loc["BASELINE: Majority class", "Accuracy"], c="r", ls=":", label="majority"); plt.legend(); plt.xlim(0, 1); plt.title("Ablation (accuracy): what actually drives performance?"); sv("23_ablation")
    ex = [c for c in X_all.columns if any(k in c.lower() for k in B["rule_ex"])]; res2 = []; Xa = X_all
    for lab, cols, tg in [("A. FORECAST next step (all features)", list(Xa.columns), y), ("B. NOWCAST current class, label-defining cols REMOVED", [c for c in Xa.columns if c not in ex], ycur), ("C. NOWCAST current class, label-defining cols INCLUDED (rule)", [c for c in Xa.columns if "cur_level" not in c], ycur)]:
        for nm in ["Logistic Regression", "Random Forest", "XGBoost"]:
            m = clone(models[nm]).fit(Xa.loc[tr, cols], tg[tr]); p = m.predict(Xa.loc[te, cols]); res2.append((lab, nm, f1_score(tg[te], p, average="macro"), accuracy_score(tg[te], p), roc_auc_score(tg[te], m.predict_proba(Xa.loc[te, cols]), multi_class="ovr")))
    C = pd.DataFrame(res2, columns=["Experiment", "Model", "F1_macro", "Accuracy", "AUC_ROC"]); C.round(4).to_csv(f"{TAB}/17_control_experiments.csv", index=False)
    plt.figure(figsize=(11, 4.8)); sns.barplot(data=C, y="Experiment", x="Accuracy", hue="Model"); plt.axvline(1/K, c="r", ls="--"); plt.xlim(0, 1.02); plt.title("Forecast vs nowcast-with/without label-defining columns"); sv("24_control_experiments")
    print(R[["Accuracy", "Precision", "Recall", "F1_macro", "AUC_ROC", "MCC"]].round(3).to_string()); print(C.round(3).to_string()); print(AB.round(3).to_string())
    print(f"[{tag}] perm p={pval:.3f} binom p={bt.pvalue:.4f} vs-persistence McNemar p={mp:.4f} friedman p={fr.pvalue:.4f}  done {time.time()-t0:.0f}s")

# =========================================================== COMPARISON
def compare():
    os.makedirs("results_comparison", exist_ok=True); rows = []
    for tag, nm in [("ds3", "smart_mobility_dataset"), ("ds4a", "Traffic.csv (31 d)"), ("ds4b", "TrafficTwoMonth.csv (62 d)")] + ([("ds5", "Metro Interstate (UCI, hourly)")] if os.path.exists("results_ds5/tables/17_control_experiments.csv") else []):
        R = pd.read_csv(f"results_{tag}/tables/08_model_metrics_test.csv", index_col=0); S = pd.read_csv(f"results_{tag}/tables/10_significance_tests.csv"); C = pd.read_csv(f"results_{tag}/tables/17_control_experiments.csv")
        mods = R[R.Type == "model"]; b = mods.F1_macro.idxmax(); ba = mods.Accuracy.idxmax(); pers, majr = R.loc["BASELINE: Persistence (next = current)"], R.loc["BASELINE: Majority class"]
        rows.append(dict(Dataset=nm, Task="FORECAST next step", Best_model=b, Accuracy=mods.loc[b, "Accuracy"], Precision=mods.loc[b, "Precision"], Recall=mods.loc[b, "Recall"], F1_macro=mods.loc[b, "F1_macro"], F1_CI=f"{mods.loc[b,'F1_CI_low']:.3f}-{mods.loc[b,'F1_CI_high']:.3f}",
                         AUC_ROC=mods.loc[b, "AUC_ROC"], MCC=mods.loc[b, "MCC"], Persistence_Acc=pers.Accuracy, Persistence_F1=pers.F1_macro, Majority_Acc=majr.Accuracy, Gain_over_persistence_F1=mods.loc[b, "F1_macro"]-pers.F1_macro,
                         Perm_test_p=S.p_value.iloc[3], McNemar_vs_persistence_p=S.p_value.iloc[2], Nowcast_with_rule_cols_best_acc=C[C.Experiment.str.startswith("C")].Accuracy.max(), Nowcast_without_rule_cols_best_acc=C[C.Experiment.str.startswith("B")].Accuracy.max()))
    T = pd.DataFrame(rows); T.round(4).to_csv("results_comparison/dataset_comparison.csv", index=False); print(T.round(3).T.to_string())
    fig, ax = plt.subplots(1, 3, figsize=(18, 5)); nD = len(T); x = np.arange(nD); w = .27; lab = ["smart_mobility", "Traffic.csv", "TrafficTwoMonth", "Metro (UCI)"][:nD]
    ax[0].bar(x-w, T.Accuracy, w, label="Best ML model", color="#2a9d8f"); ax[0].bar(x, T.Persistence_Acc, w, label="Persistence", color="#adb5bd"); ax[0].bar(x+w, T.Majority_Acc, w, label="Majority class", color="#e9c46a")
    ax[0].set_xticks(x); ax[0].set_xticklabels(lab); ax[0].set_ylim(0, 1); ax[0].legend(); ax[0].set_title("Forecast accuracy vs baselines")
    ax[1].bar(x-w/2, T.F1_macro, w, label="Best ML macro-F1", color="#2a9d8f"); ax[1].bar(x+w/2, T.AUC_ROC, w, label="AUC-ROC", color="#457b9d"); ax[1].set_xticks(x); ax[1].set_xticklabels(lab); ax[1].set_ylim(0, 1); ax[1].legend(); ax[1].set_title("Forecast macro-F1 and AUC")
    ax[2].bar(x-w/2, T.Nowcast_without_rule_cols_best_acc, w, label="Nowcast WITHOUT label cols", color="#e76f51"); ax[2].bar(x+w/2, T.Nowcast_with_rule_cols_best_acc, w, label="Nowcast WITH label cols (rule)", color="#9d4edd"); ax[2].set_xticks(x); ax[2].set_xticklabels(lab); ax[2].set_ylim(0, 1.05); ax[2].legend(fontsize=8); ax[2].set_title("Controls: nowcast accuracy")
    plt.suptitle("Which dataset works? Cross-dataset comparison", fontweight="bold"); plt.tight_layout(); plt.savefig("results_comparison/dataset_comparison.png", dpi=200, bbox_inches="tight"); plt.close()

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "ds3": pipeline(build_ds3())
    elif a == "ds4a": pipeline(build_ds4("data/Traffic.csv", "ds4a"))
    elif a == "ds5": pipeline(build_metro())
    elif a == "ds4b": pipeline(build_ds4("data/TrafficTwoMonth.csv", "ds4b"))
    else: compare()
