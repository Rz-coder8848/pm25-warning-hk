# -*- coding: utf-8 -*-
"""生成开题报告所需的探索性与模型评估图表。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve,
                             roc_curve)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"

C_MAIN = "#1f4e79"
C_ACCENT = "#c0504d"
C_GREEN = "#4f81bd"
C_ORANGE = "#e36c0a"


def save(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def eda_figures():
    df = pd.read_csv(PROCESSED / "model_dataset.csv", parse_dates=["date"])
    audit = json.loads((PROCESSED / "data_audit.json").read_text(encoding="utf-8"))

    daily = df.groupby("date")["pm25"].mean()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(daily.index, daily.values, color="#9dc3e6", linewidth=0.8, label="日均值")
    ax.plot(daily.index, daily.rolling(30, min_periods=7).mean(),
            color=C_MAIN, linewidth=2.0, label="30 日滑动平均")
    ax.axhline(25, color=C_ACCENT, linestyle="--", linewidth=1.2, label="25 μg/m³ 阈值")
    ax.axvspan(pd.Timestamp("2025-01-01"), daily.index.max(),
               color=C_ORANGE, alpha=0.08, label="测试期")
    ax.set_ylabel("PM2.5 (μg/m³)")
    ax.set_title("香港 18 个监测站日均 PM2.5 变化（2019-01 至 2026-05）", fontsize=13)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    ax.grid(alpha=0.25)
    save(fig, "fig1_pm25_timeseries.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    months = list(range(1, 13))
    data = [df.loc[df["date"].dt.month == m, "pm25"].dropna().values for m in months]
    bp = ax.boxplot(data, labels=["%d月" % m for m in months], patch_artist=True,
                    showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#9dc3e6")
        patch.set_alpha(0.8)
    ax.set_ylabel("PM2.5 (μg/m³)")
    ax.set_title("PM2.5 浓度的季节分布（全部站点-日）", fontsize=13)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "fig2_monthly_box.png")

    st = df.groupby(["station", "station_type"])["pm25"].mean().reset_index()
    st = st.sort_values("pm25")
    colors = [C_ACCENT if t == "roadside" else C_GREEN for t in st["station_type"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(st["station"], st["pm25"], color=colors)
    ax.set_xlabel("平均 PM2.5 (μg/m³)")
    ax.set_title("各监测站平均 PM2.5（红色为路边站）", fontsize=13)
    ax.grid(axis="x", alpha=0.25)
    save(fig, "fig3_station_pm25.png")

    monthly = df.groupby(df["date"].dt.to_period("M"))["target"].mean()
    monthly.index = monthly.index.to_timestamp()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(monthly.index, monthly.values, marker="o", markersize=3,
                 color=C_MAIN, linewidth=1.2)
    axes[0].set_title("逐月次日超标正例率", fontsize=12)
    axes[0].set_ylabel("正例率")
    axes[0].grid(alpha=0.25)
    sr = df.groupby("station")["target"].mean().sort_values()
    axes[1].barh(sr.index, sr.values, color=C_GREEN)
    axes[1].set_title("各站点次日超标正例率", fontsize=12)
    axes[1].set_xlabel("正例率")
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig4_target_rate.png")

    miss = audit["missing_rate_pct"]
    keys = ["pm25", "pm10", "no2", "nox", "o3", "so2", "co",
            "era5_blh_mean", "era5_precip_sum", "nasa_aod55", "cams_pm2_5"]
    vals = [miss.get(k, 0) for k in keys]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bars = ax.bar(keys, vals, color=[C_ACCENT if v > 20 else C_GREEN for v in vals])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, "%.1f%%" % v,
                ha="center", fontsize=8)
    ax.set_ylabel("缺失率 (%)")
    ax.set_title("关键变量缺失率", fontsize=13)
    plt.xticks(rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "fig5_missingness.png")

    cams = df.dropna(subset=["cams_pm2_5"])
    obs_daily = df.groupby("date")["pm25"].mean().rename("obs")
    cams_daily = cams.groupby("date")["cams_pm2_5"].mean()
    cmp = pd.concat([obs_daily, cams_daily], axis=1).dropna()
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.scatter(cmp["obs"], cmp["cams_pm2_5"], s=8, alpha=0.28, color=C_MAIN)
    lim = [0, max(cmp["obs"].max(), cmp["cams_pm2_5"].max()) * 1.05]
    ax.plot(lim, lim, color=C_ACCENT, linestyle="--", linewidth=1)
    r = cmp["obs"].corr(cmp["cams_pm2_5"])
    mae = (cmp["obs"] - cmp["cams_pm2_5"]).abs().mean()
    ax.set_xlabel("EPD 观测日均 PM2.5 (μg/m³)")
    ax.set_ylabel("CAMS 再分析 PM2.5 (μg/m³)")
    ax.set_title("CAMS 与地面观测一致性\nr=%.3f, MAE=%.1f" % (r, mae), fontsize=11)
    ax.grid(alpha=0.25)
    save(fig, "fig6_cams_vs_obs.png")

    era5 = pd.read_csv(ROOT / "data/raw/era5_hourly.csv", parse_dates=["time"])
    era5["date"] = era5["time"].dt.floor("D")
    era5d = era5.groupby("date").agg(
        t=("temperature_2m", "mean"), rh=("relative_humidity_2m", "mean"),
        ws=("wind_speed_10m", "mean")).reset_index()
    era5d["ws"] = era5d["ws"] / 3.6
    nasa = pd.read_csv(ROOT / "data/raw/nasa_power_daily.csv", parse_dates=["date"])
    cmpw = era5d.merge(nasa[["date", "nasa_t2m", "nasa_rh2m", "nasa_ws2m"]], on="date")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].scatter(cmpw["nasa_t2m"], cmpw["t"], s=6, alpha=0.3, color=C_MAIN)
    axes[0].plot([cmpw["nasa_t2m"].min(), cmpw["nasa_t2m"].max()],
                 [cmpw["nasa_t2m"].min(), cmpw["nasa_t2m"].max()],
                 color=C_ACCENT, linestyle="--", linewidth=1)
    axes[0].set_xlabel("NASA POWER 2m 气温 (°C)")
    axes[0].set_ylabel("ERA5 2m 气温 (°C)")
    axes[0].set_title("ERA5 vs MERRA-2 气温 (r=%.3f)" %
                      cmpw["t"].corr(cmpw["nasa_t2m"]), fontsize=11)
    axes[0].grid(alpha=0.25)
    axes[1].scatter(cmpw["nasa_ws2m"], cmpw["ws"], s=6, alpha=0.3, color=C_GREEN)
    lim = [0, max(cmpw["ws"].max(), cmpw["nasa_ws2m"].max()) * 1.05]
    axes[1].plot(lim, lim, color=C_ACCENT, linestyle="--", linewidth=1)
    axes[1].set_xlabel("NASA POWER 2m 风速 (m/s)")
    axes[1].set_ylabel("ERA5 10m 风速 (m/s)")
    axes[1].set_title("ERA5 vs MERRA-2 风速 (r=%.3f)" %
                      cmpw["ws"].corr(cmpw["nasa_ws2m"]), fontsize=11)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "fig7_era5_vs_nasa.png")

    feat = pd.read_csv(PROCESSED / "features.csv.gz")
    cols = ["pm25", "pm25_lag1", "pm25_roll3", "pm10", "no2", "o3", "co",
            "era5_t2m_mean", "era5_rh_mean", "era5_wind_mean", "era5_blh_mean",
            "era5_precip_sum", "nasa_aod55", "nasa_ws2m", "nasa_rh2m"]
    corr = feat[cols].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, "%.2f" % corr.values[i, j], ha="center", va="center",
                    fontsize=6, color="white" if abs(corr.values[i, j]) > 0.55 else "black")
    ax.set_title("关键特征相关系数矩阵", fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "fig8_correlation.png")


def model_figures():
    metrics = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(MODELS / "model_comparison.csv")
    val = comp[comp["split"] == "val"].set_index("model")
    test = comp[comp["split"] == "test"].set_index("model")
    order = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"]
    order = [m for m in order if m in val.index]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(order))
    axes[0].bar(x - 0.2, [val.loc[m, "pr_auc"] for m in order], width=0.4,
                label="验证集", color=C_GREEN)
    axes[0].bar(x + 0.2, [test.loc[m, "pr_auc"] for m in order], width=0.4,
                label="测试集", color=C_MAIN)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["LR", "RF", "ET", "GBDT"][:len(order)])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_title("模型 PR-AUC 对比", fontsize=12)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x - 0.2, [val.loc[m, "f1"] for m in order], width=0.4,
                label="验证集", color=C_GREEN)
    axes[1].bar(x + 0.2, [test.loc[m, "f1"] for m in order], width=0.4,
                label="测试集", color=C_MAIN)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["LR", "RF", "ET", "GBDT"][:len(order)])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("F1")
    axes[1].set_title("模型 F1 对比（F1 最优阈值）", fontsize=12)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig9_model_comparison.png")

    pv = pd.read_csv(MODELS / "predictions_val_best.csv", parse_dates=["date"])
    pt = pd.read_csv(MODELS / "predictions_test_best.csv", parse_dates=["date"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for label, d, color in [("验证集 2024", pv, C_GREEN), ("测试集 2025-2026", pt, C_MAIN)]:
        fpr, tpr, _ = roc_curve(d["target"], d["prob"])
        axes[0].plot(fpr, tpr, color=color, linewidth=1.8,
                     label="%s (AUC=%.3f)" % (label, auc(fpr, tpr)))
        prec, rec, _ = precision_recall_curve(d["target"], d["prob"])
        axes[1].plot(rec, prec, color=color, linewidth=1.8,
                     label="%s (AP=%.3f)" % (label, auc(rec, prec)))
    axes[0].plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    axes[0].set_xlabel("假正率")
    axes[0].set_ylabel("真正率")
    axes[0].set_title("ROC 曲线", fontsize=12)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("召回率")
    axes[1].set_ylabel("精确率")
    axes[1].set_title("PR 曲线", fontsize=12)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "fig10_roc_pr.png")

    best = metrics["selected_model"]
    cm = confusion_matrix(pt["target"], pt["pred_f1_thr"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["未超标", "超标"])
    ax.set_yticklabels(["未超标", "超标"])
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title("测试集混淆矩阵（%s）" % best, fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "fig11_confusion.png")

    prec, rec, thr = precision_recall_curve(pv["target"], pv["prob"])
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thr, prec[:-1], label="精确率", color=C_MAIN)
    ax.plot(thr, rec[:-1], label="召回率", color=C_ACCENT)
    ax.plot(thr, f1, label="F1", color=C_ORANGE)
    ax.axvline(metrics["thresholds"]["f1_optimal"], color="grey", linestyle="--",
               linewidth=1, label="F1 最优阈值")
    ax.set_xlabel("判定阈值")
    ax.set_ylabel("指标值")
    ax.set_title("验证集阈值-指标曲线（最佳模型）", fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    save(fig, "fig12_threshold.png")

    imp_path = MODELS / "feature_importance.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path).head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(imp["feature"], imp["importance"], color=C_GREEN)
        ax.set_xlabel("随机森林特征重要性")
        ax.set_title("特征重要性 Top 20", fontsize=13)
        ax.grid(axis="x", alpha=0.25)
        save(fig, "fig13_feature_importance.png")

    abl = pd.read_csv(MODELS / "ablation.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(abl))
    ax.bar(x - 0.2, abl["test_pr_auc"], width=0.4, label="PR-AUC", color=C_MAIN)
    ax.bar(x + 0.2, abl["test_f1"], width=0.4, label="F1", color=C_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(["仅 EPD", "+ERA5", "+NASA POWER"], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("数据源消融实验（测试集）", fontsize=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig14_ablation.png")


if __name__ == "__main__":
    eda_figures()
    model_figures()
