# -*- coding: utf-8 -*-
"""
预测 CLI：加载已训练模型，对指定站点/日期或最新可用日期输出次日超标概率。

示例：
  python src/predict.py --station "CAUSEWAY BAY" --date 2026-05-30
  python src/predict.py --latest
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
PROCESSED = ROOT / "data" / "processed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--station", type=str, help="站点名称，如 CAUSEWAY BAY")
    parser.add_argument("--date", type=str, help="特征日期 YYYY-MM-DD（预测其次日）")
    parser.add_argument("--latest", action="store_true", help="对最新可用日期所有站点批量打分")
    parser.add_argument("--out", type=str, default=str(PROCESSED / "latest_alerts.csv"))
    args = parser.parse_args()

    artifact = joblib.load(MODELS / "best_model.joblib")
    model = artifact["model"]
    feats = artifact["features"]
    thr_f1 = artifact["threshold_f1"]
    thr_r75 = artifact["threshold_recall75"]

    df = pd.read_csv(PROCESSED / "features.csv.gz", parse_dates=["date"])

    if args.latest:
        latest = df["date"].max()
        sub = df[df["date"] == latest].copy()
        probs = model.predict_proba(sub[feats].values.astype(float))[:, 1]
        out = sub[["date", "station", "pm25"]].copy()
        out["target_date"] = latest + pd.Timedelta(days=1)
        out["prob_exceed"] = probs
        out["alert_f1_threshold"] = (probs >= thr_f1).astype(int)
        out["alert_recall75_threshold"] = (probs >= thr_r75).astype(int)
        out = out.sort_values("prob_exceed", ascending=False)
        out.to_csv(args.out, index=False, encoding="utf-8-sig")
        print("已对 %s 的 %d 个站点打分，结果保存到 %s" %
              (latest.date(), len(out), args.out))
        print(out.head(10).to_string(index=False))
        return

    if not args.station or not args.date:
        parser.error("需要同时提供 --station 与 --date，或使用 --latest")

    date = pd.Timestamp(args.date)
    sub = df[(df["station"] == args.station) & (df["date"] == date)]
    if sub.empty:
        raise SystemExit("未找到该站点/日期；可用日期范围 %s ~ %s" %
                         (df["date"].min().date(), df["date"].max().date()))
    row = sub.iloc[0]
    prob = float(model.predict_proba(sub[feats].values.astype(float))[0, 1])
    result = {
        "model": artifact["model_name"],
        "station": args.station,
        "feature_date": str(date.date()),
        "target_date": str((date + pd.Timedelta(days=1)).date()),
        "pm25_today": None if pd.isna(row["pm25"]) else float(row["pm25"]),
        "prob_exceed_25": round(prob, 4),
        "threshold_f1": round(float(thr_f1), 4),
        "threshold_recall75": round(float(thr_r75), 4),
        "alert_f1": bool(prob >= thr_f1),
        "alert_recall75": bool(prob >= thr_r75),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
