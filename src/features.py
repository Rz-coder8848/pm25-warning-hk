# -*- coding: utf-8 -*-
"""
特征工程：由站点-日面板构造滞后、滑动、气象、气溶胶、日历与站点特征。

严格避免未来信息：预测目标为 t+1 日 PM2.5 超标，所有特征仅使用 t 日及以前的数据。
中位数填补参数仅在训练集（2019-2023）上估计。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

OBS = ["pm25", "pm10", "no2", "nox", "o3", "so2", "co"]
LAG_COLS = ["pm25", "pm10", "no2", "o3", "co"]
ERA5_CORE = ["era5_t2m_mean", "era5_rh_mean", "era5_dew_mean",
             "era5_pressure_mean", "era5_wind_mean", "era5_blh_mean",
             "era5_precip_sum"]
NASA_CORE = ["nasa_t2m", "nasa_t2m_max", "nasa_t2m_min", "nasa_rh2m",
             "nasa_ws2m", "nasa_precip", "nasa_ps_hpa", "nasa_aod55"]


def add_lag_roll(df):
    g = df.groupby("station")
    for col in LAG_COLS:
        for lag in [1, 2, 3, 7]:
            df["%s_lag%d" % (col, lag)] = g[col].shift(lag)
        for win in [3, 7]:
            df["%s_roll%d" % (col, win)] = g[col].transform(
                lambda s, w=win: s.rolling(w, min_periods=1).mean())
    df["pm25_std7"] = g["pm25"].transform(
        lambda s: s.rolling(7, min_periods=2).std())
    df["pm25_max3"] = g["pm25"].transform(
        lambda s: s.rolling(3, min_periods=1).max())
    df["pm25_diff1"] = df["pm25"] - df["pm25_lag1"]
    df["pm25_roll3_minus_roll7"] = df["pm25_roll3"] - df["pm25_roll7"]
    return df


def add_exogenous(df):
    g = df.groupby("station")
    for col in ERA5_CORE:
        df[col + "_lag1"] = g[col].shift(1)
        df[col + "_lag2"] = g[col].shift(2)
        df[col + "_roll3"] = g[col].transform(
            lambda s: s.rolling(3, min_periods=1).mean())
    for col in ["era5_radiation_mean", "era5_cloud_mean",
                "era5_wind_sin", "era5_wind_cos", "era5_wind_max",
                "era5_gust_max"]:
        df[col + "_lag1"] = g[col].shift(1)

    for col in NASA_CORE:
        df[col + "_lag1"] = g[col].shift(1)
    for col in ["nasa_wind_sin", "nasa_wind_cos"]:
        df[col + "_lag1"] = g[col].shift(1)

    # 两个独立气象来源的差异，作为“来源不一致”特征
    df["diff_t2m_era5_nasa"] = df["era5_t2m_mean"] - df["nasa_t2m"]
    df["diff_rh_era5_nasa"] = df["era5_rh_mean"] - df["nasa_rh2m"]
    df["diff_wind_era5_nasa"] = df["era5_wind_mean"] - df["nasa_ws2m"]
    df["diff_pressure_era5_nasa"] = df["era5_pressure_mean"] - df["nasa_ps_hpa"]
    df["diff_precip_era5_nasa"] = df["era5_precip_sum"] - df["nasa_precip"]

    # CAMS 仅用于近年交叉核验与小样本补充实验，不进入主特征集
    df["diff_cams_obs_pm25"] = df["cams_pm2_5"] - df["pm25"]
    df["diff_cams_obs_pm10"] = df["cams_pm10"] - df["pm10"]
    return df


def add_calendar_station(df):
    d = df["date"].dt
    df["month"] = d.month
    df["weekday"] = d.weekday
    df["is_weekend"] = (d.weekday >= 5).astype(int)
    df["quarter"] = d.quarter
    df["doy_sin"] = np.sin(2 * np.pi * d.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * d.dayofyear / 365.25)
    df["station_type_roadside"] = (df["station_type"] == "roadside").astype(int)
    dummies = pd.get_dummies(df["station"], prefix="st")
    for c in dummies.columns:
        df[c] = dummies[c].astype(int)
    return df


def main():
    df = pd.read_csv(PROCESSED / "model_dataset.csv", parse_dates=["date"])
    df = df.sort_values(["station", "date"]).reset_index(drop=True)

    # 缺失指示器必须在填补前生成
    missing_cols = ["pm25", "pm10", "no2", "nox", "o3", "so2", "co", "era5_blh_mean"]
    for c in missing_cols:
        df[c + "_missing"] = df[c].isna().astype(int)

    df = add_lag_roll(df)
    df = add_exogenous(df)
    df = add_calendar_station(df)

    station_cols = [c for c in df.columns if c.startswith("st_")]
    obs_cols = []
    for c in OBS:
        obs_cols.append(c)
    for c in LAG_COLS:
        obs_cols += ["%s_lag%d" % (c, k) for k in [1, 2, 3, 7]]
        obs_cols += ["%s_roll%d" % (c, k) for k in [3, 7]]
    obs_cols += ["pm25_std7", "pm25_max3", "pm25_diff1",
                 "pm25_roll3_minus_roll7"] + [c + "_missing" for c in missing_cols]

    era5_cols = []
    for c in ERA5_CORE:
        era5_cols += [c, c + "_lag1", c + "_lag2", c + "_roll3"]
    for c in ["era5_radiation_mean", "era5_cloud_mean", "era5_wind_sin",
              "era5_wind_cos", "era5_wind_max", "era5_gust_max"]:
        era5_cols += [c, c + "_lag1"]

    nasa_cols = []
    for c in NASA_CORE:
        nasa_cols += [c, c + "_lag1"]
    for c in ["nasa_wind_sin", "nasa_wind_cos"]:
        nasa_cols += [c, c + "_lag1"]

    diff_cols = ["diff_t2m_era5_nasa", "diff_rh_era5_nasa", "diff_wind_era5_nasa",
                 "diff_pressure_era5_nasa", "diff_precip_era5_nasa"]
    calendar_cols = ["month", "weekday", "is_weekend", "quarter", "doy_sin", "doy_cos"]
    station_meta_cols = ["station_type_roadside"] + station_cols
    cams_cols = ["cams_pm2_5", "cams_pm10", "cams_ozone", "cams_nitrogen_dioxide",
                 "cams_sulphur_dioxide", "cams_carbon_monoxide", "cams_dust",
                 "cams_aerosol_optical_depth", "cams_available",
                 "diff_cams_obs_pm25", "diff_cams_obs_pm10"]

    feature_groups = {
        "obs": obs_cols,
        "era5": era5_cols,
        "nasa": nasa_cols + diff_cols,
        "calendar": calendar_cols,
        "station": station_meta_cols,
        "cams": cams_cols,
    }
    main_features = (obs_cols + era5_cols + nasa_cols + diff_cols +
                     calendar_cols + station_meta_cols)

    # 训练集中位数填补
    train = df[df["split"] == "train"]
    impute = {}
    for c in main_features + cams_cols:
        s = pd.to_numeric(train[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        med = s.median()
        impute[c] = 0.0 if pd.isna(med) else float(med)
    for c in main_features:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        df[c] = df[c].fillna(impute[c])

    meta_cols = ["date", "station", "split", "target", "target_35",
                 "pm25", "pm25_next", "cams_available"]
    keep = meta_cols + [c for c in main_features if c not in meta_cols]
    keep += [c for c in cams_cols if c not in keep]
    out = df[keep].copy()

    out.to_csv(PROCESSED / "features.csv.gz", index=False, compression="gzip",
               encoding="utf-8-sig")
    out.head(300).to_csv(PROCESSED / "features_sample.csv", index=False,
                         encoding="utf-8-sig")

    meta = {
        "target": "next-day station mean PM2.5 > 25 ug/m3",
        "n_rows": int(len(out)),
        "n_features": len(main_features),
        "main_features": main_features,
        "feature_groups": feature_groups,
        "impute_values": impute,
        "train_end": "2023-12-31",
        "val_period": ["2024-01-01", "2024-12-31"],
        "test_period": ["2025-01-01", "2026-05-31"],
    }
    (PROCESSED / "feature_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("特征矩阵:", out.shape, "主特征数:", len(main_features))
    print("特征组:", {k: len(v) for k, v in feature_groups.items()})
    print("切分:", out.groupby("split").size().to_dict())


if __name__ == "__main__":
    main()
