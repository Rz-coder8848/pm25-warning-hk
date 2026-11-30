# -*- coding: utf-8 -*-
"""
构建建模数据集：将四个来源整理为“站点-日”面板。

输入：
  data/raw/epd_air_daily.csv            香港环保署地面观测（目标与滞后特征）
  data/raw/cams_hourly.csv              Open-Meteo / CAMS 空气质量再分析
  data/raw/era5_hourly.csv              Open-Meteo / ERA5 气象再分析
  data/raw/nasa_power_daily.csv         NASA POWER / MERRA-2 日气象与 AOD

输出：
  data/processed/model_dataset.csv      站点-日面板（含目标与切分标记）
  data/processed/data_audit.json        数据审计与多源一致性统计
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

START, END = "2019-01-01", "2026-05-31"
TARGET_THRESHOLD = 25.0


def load_epd():
    df = pd.read_csv(RAW / "epd_air_daily.csv", parse_dates=["date"])
    df = df.sort_values(["station", "date"]).reset_index(drop=True)
    # 将每个站点补齐为完整日历年历，保证 shift(-1) 指向真正的“次日”
    dates = pd.date_range(START, END, freq="D")
    frames = []
    for station, g in df.groupby("station"):
        g = g.set_index("date").reindex(dates)
        g.index.name = "date"
        g["station"] = station
        g["station_type"] = df.loc[df["station"] == station, "station_type"].iloc[0]
        frames.append(g.reset_index())
    panel = pd.concat(frames, ignore_index=True)
    return panel


def load_era5_daily():
    df = pd.read_csv(RAW / "era5_hourly.csv", parse_dates=["time"])
    df["date"] = df["time"].dt.floor("D")
    # Open-Meteo 默认风速单位为 km/h；统一换算为 m/s，便于与 NASA POWER 对齐
    df["wind_speed_10m"] = df["wind_speed_10m"] / 3.6
    df["wind_gusts_10m"] = df["wind_gusts_10m"] / 3.6
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_sin"] = np.sin(rad)
    df["wind_cos"] = np.cos(rad)
    agg = df.groupby("date").agg({
        "temperature_2m": ["mean", "max", "min"],
        "relative_humidity_2m": "mean",
        "dew_point_2m": "mean",
        "precipitation": "sum",
        "surface_pressure": "mean",
        "wind_speed_10m": ["mean", "max"],
        "wind_sin": "mean",
        "wind_cos": "mean",
        "cloud_cover": "mean",
        "shortwave_radiation": "mean",
        "boundary_layer_height": ["mean", "max"],
        "wind_gusts_10m": "max",
    })
    agg.columns = [
        "era5_t2m_mean", "era5_t2m_max", "era5_t2m_min",
        "era5_rh_mean", "era5_dew_mean", "era5_precip_sum",
        "era5_pressure_mean", "era5_wind_mean", "era5_wind_max",
        "era5_wind_sin", "era5_wind_cos", "era5_cloud_mean",
        "era5_radiation_mean", "era5_blh_mean", "era5_blh_max",
        "era5_gust_max",
    ]
    return agg.reset_index()


def load_cams_daily():
    df = pd.read_csv(RAW / "cams_hourly.csv", parse_dates=["time"])
    df["date"] = df["time"].dt.floor("D")
    agg = df.groupby("date").mean()
    agg.columns = ["cams_" + c for c in agg.columns]
    agg["cams_available"] = agg["cams_pm2_5"].notna().astype(int)
    return agg.reset_index()


def load_nasa_daily():
    df = pd.read_csv(RAW / "nasa_power_daily.csv", parse_dates=["date"])
    df = df.set_index("date")
    df["nasa_ps_hpa"] = df["nasa_ps"] * 10.0  # kPa -> hPa
    rad = np.deg2rad(df["nasa_wd2m"])
    df["nasa_wind_sin"] = np.sin(rad)
    df["nasa_wind_cos"] = np.cos(rad)
    return df.reset_index()


def audit(panel, era5, nasa, cams):
    out = {}
    out["rows"] = int(len(panel))
    out["stations"] = int(panel["station"].nunique())
    out["date_min"] = str(panel["date"].min().date())
    out["date_max"] = str(panel["date"].max().date())
    out["target_threshold"] = TARGET_THRESHOLD
    out["target_rate_overall"] = round(float(panel["target"].mean()), 4)
    out["target_rate_by_split"] = {
        k: round(float(v), 4) for k, v in panel.groupby("split")["target"].mean().items()
    }
    out["rows_by_split"] = {k: int(v) for k, v in panel.groupby("split").size().items()}
    out["target_rate_by_station"] = {
        k: round(float(v), 4) for k, v in panel.groupby("station")["target"].mean().items()
    }
    out["missing_rate_pct"] = {
        c: round(float(panel[c].isna().mean() * 100), 2)
        for c in ["pm25", "pm10", "no2", "nox", "o3", "so2", "co",
                  "era5_t2m_mean", "era5_rh_mean", "era5_wind_mean",
                  "era5_blh_mean", "era5_precip_sum",
                  "nasa_t2m", "nasa_rh2m", "nasa_ws2m", "nasa_aod55",
                  "cams_pm2_5"]
    }

    # 多源一致性：站点日均 PM2.5 vs CAMS（CAMS 可用时段）
    obs_daily = panel.groupby("date")["pm25"].mean().reset_index()
    cmp_cams = obs_daily.merge(cams[["date", "cams_pm2_5"]], on="date", how="inner")
    cmp_cams = cmp_cams.dropna()
    if len(cmp_cams) > 10:
        out["cams_vs_epd"] = {
            "n_days": int(len(cmp_cams)),
            "pearson_r": round(float(cmp_cams["pm25"].corr(cmp_cams["cams_pm2_5"])), 4),
            "mae": round(float((cmp_cams["pm25"] - cmp_cams["cams_pm2_5"]).abs().mean()), 2),
            "bias_obs_minus_cams": round(float((cmp_cams["pm25"] - cmp_cams["cams_pm2_5"]).mean()), 2),
            "period": [str(cmp_cams["date"].min().date()), str(cmp_cams["date"].max().date())],
        }

    # 多源一致性：ERA5 vs NASA POWER
    cmp_w = era5.merge(nasa, on="date", how="inner")
    out["era5_vs_nasa"] = {}
    for name, a, b in [
        ("temperature", "era5_t2m_mean", "nasa_t2m"),
        ("relative_humidity", "era5_rh_mean", "nasa_rh2m"),
        ("wind_speed", "era5_wind_mean", "nasa_ws2m"),
        ("pressure", "era5_pressure_mean", "nasa_ps_hpa"),
    ]:
        sub = cmp_w[[a, b]].dropna()
        out["era5_vs_nasa"][name] = {
            "n": int(len(sub)),
            "pearson_r": round(float(sub[a].corr(sub[b])), 4),
            "mae": round(float((sub[a] - sub[b]).abs().mean()), 2),
            "bias_era5_minus_nasa": round(float((sub[a] - sub[b]).mean()), 2),
        }
    return out


def main():
    epd = load_epd()
    era5 = load_era5_daily()
    cams = load_cams_daily()
    nasa = load_nasa_daily()

    panel = epd.merge(era5, on="date", how="left") \
               .merge(nasa, on="date", how="left") \
               .merge(cams, on="date", how="left")
    panel = panel.sort_values(["station", "date"]).reset_index(drop=True)

    panel["pm25_next"] = panel.groupby("station")["pm25"].shift(-1)
    panel["target"] = np.where(panel["pm25_next"].notna(),
                               (panel["pm25_next"] > TARGET_THRESHOLD).astype(float), np.nan)
    panel["target_35"] = np.where(panel["pm25_next"].notna(),
                                  (panel["pm25_next"] > 35.0).astype(float), np.nan)

    panel = panel[panel["target"].notna()].copy()
    panel["target"] = panel["target"].astype(int)
    panel["split"] = np.where(panel["date"] <= "2023-12-31", "train",
                              np.where(panel["date"] <= "2024-12-31", "val", "test"))

    # 统一列顺序
    first = ["date", "station", "station_type", "split", "target", "target_35",
             "pm25", "pm25_next", "pm10", "no2", "nox", "o3", "so2", "co"]
    cols = first + [c for c in panel.columns if c not in first]
    panel = panel[cols]

    out_path = PROCESSED / "model_dataset.csv"
    panel.to_csv(out_path, index=False, encoding="utf-8-sig")
    audit_out = audit(panel, era5, nasa, cams)
    (PROCESSED / "data_audit.json").write_text(
        json.dumps(audit_out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("数据集:", panel.shape, "->", out_path)
    print("切分:", panel.groupby("split").size().to_dict())
    print("目标正例率:", round(float(panel["target"].mean()), 4))
    print(json.dumps(audit_out["cams_vs_epd"], ensure_ascii=False, indent=2))
    print(json.dumps(audit_out["era5_vs_nasa"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
