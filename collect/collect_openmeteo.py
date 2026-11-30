# -*- coding: utf-8 -*-
"""
采集 Open-Meteo 的两类再分析数据（香港城市尺度，2019-01-01 至 2026-05-31）：

1) Air Quality API：CAMS 全球大气成分再分析，小时尺度。
2) Historical Weather API：ERA5 再分析，小时尺度。

两个接口均无需密钥；脚本保存原始 JSON 与整理后的 CSV。
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

LAT, LON = 22.32, 114.17
START, END = "2019-01-01", "2026-05-31"
TZ = "Asia/Hong_Kong"

AQ_VARS = [
    "pm2_5", "pm10", "ozone", "nitrogen_dioxide",
    "sulphur_dioxide", "carbon_monoxide", "dust", "aerosol_optical_depth",
]
WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "precipitation", "surface_pressure", "wind_speed_10m",
    "wind_direction_10m", "cloud_cover", "shortwave_radiation",
    "boundary_layer_height", "wind_gusts_10m",
]


def get_json(url, params, timeout=180, attempts=4):
    last = None
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, timeout=timeout,
                             headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last = exc
            wait = 3 * (i + 1)
            print("请求失败（%s），%ss 后重试：%s" % (i + 1, wait, exc))
            time.sleep(wait)
    raise RuntimeError("请求多次失败: %s" % last)


def hourly_to_csv(payload, out_path):
    hourly = payload.get("hourly", {})
    if not hourly or "time" not in hourly:
        raise ValueError("响应中没有 hourly.time 字段")
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return df


def main():
    aq_params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": START,
        "end_date": END,
        "hourly": ",".join(AQ_VARS),
        "timezone": TZ,
    }
    weather_params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": START,
        "end_date": END,
        "hourly": ",".join(WEATHER_VARS),
        "timezone": TZ,
    }

    print("采集 CAMS 空气质量再分析 ...")
    aq = get_json("https://air-quality-api.open-meteo.com/v1/air-quality", aq_params)
    (RAW / "openmeteo_cams_raw.json").write_text(
        json.dumps(aq, ensure_ascii=False), encoding="utf-8")
    aq_df = hourly_to_csv(aq, RAW / "cams_hourly.csv")

    print("采集 ERA5 气象再分析 ...")
    wx = get_json("https://archive-api.open-meteo.com/v1/archive", weather_params)
    (RAW / "openmeteo_era5_raw.json").write_text(
        json.dumps(wx, ensure_ascii=False), encoding="utf-8")
    wx_df = hourly_to_csv(wx, RAW / "era5_hourly.csv")

    log = {
        "source": "Open-Meteo (CAMS + ERA5)",
        "location": {"lat": LAT, "lon": LON, "timezone": TZ},
        "start": START,
        "end": END,
        "cams": {
            "url": "https://air-quality-api.open-meteo.com/v1/air-quality",
            "variables": AQ_VARS,
            "rows": int(len(aq_df)),
            "time_min": str(aq_df["time"].min()),
            "time_max": str(aq_df["time"].max()),
            "missing_rate_pct": {c: round(float(aq_df[c].isna().mean() * 100), 2)
                                 for c in AQ_VARS},
        },
        "era5": {
            "url": "https://archive-api.open-meteo.com/v1/archive",
            "variables": WEATHER_VARS,
            "rows": int(len(wx_df)),
            "time_min": str(wx_df["time"].min()),
            "time_max": str(wx_df["time"].max()),
            "missing_rate_pct": {c: round(float(wx_df[c].isna().mean() * 100), 2)
                                 for c in WEATHER_VARS},
        },
    }
    (RAW / "collection_log_openmeteo.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
