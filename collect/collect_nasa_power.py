# -*- coding: utf-8 -*-
"""
采集 NASA POWER（MERRA-2 再分析）日尺度气象数据（香港，2019-01-01 至 2026-05-31）。

入口：https://power.larc.nasa.gov/api/temporal/daily/point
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
START, END = "20190101", "20260531"
PARAMS = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M", "WD2M",
          "PRECTOTCORR", "PS", "AOD_55"]

URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def main():
    params = {
        "parameters": ",".join(PARAMS),
        "community": "RE",
        "longitude": LON,
        "latitude": LAT,
        "start": START,
        "end": END,
        "format": "JSON",
    }
    last = None
    payload = None
    for i in range(4):
        try:
            r = requests.get(URL, params=params, timeout=180,
                             headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            payload = r.json()
            break
        except Exception as exc:
            last = exc
            wait = 3 * (i + 1)
            print("请求失败（%s），%ss 后重试：%s" % (i + 1, wait, exc))
            time.sleep(wait)
    if payload is None:
        raise RuntimeError("NASA POWER 请求失败: %s" % last)

    (RAW / "nasa_power_raw.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    param_data = payload["properties"]["parameter"]
    df = pd.DataFrame(param_data)
    df.index.name = "date_raw"
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date_raw"], format="%Y%m%d")
    df = df.drop(columns=["date_raw"])
    df = df.sort_values("date").reset_index(drop=True)
    for c in PARAMS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.rename(columns={
        "T2M": "nasa_t2m", "T2M_MAX": "nasa_t2m_max", "T2M_MIN": "nasa_t2m_min",
        "RH2M": "nasa_rh2m", "WS2M": "nasa_ws2m", "WD2M": "nasa_wd2m",
        "PRECTOTCORR": "nasa_precip", "PS": "nasa_ps", "AOD_55": "nasa_aod55",
    })
    df.to_csv(RAW / "nasa_power_daily.csv", index=False, encoding="utf-8-sig")

    log = {
        "source": "NASA POWER / MERRA-2",
        "url": URL,
        "location": {"lat": LAT, "lon": LON},
        "start": START,
        "end": END,
        "variables": PARAMS,
        "rows": int(len(df)),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "missing_rate_pct": {c: round(float(df[c].isna().mean() * 100), 2)
                             for c in df.columns if c != "date"},
    }
    (RAW / "collection_log_nasa.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
