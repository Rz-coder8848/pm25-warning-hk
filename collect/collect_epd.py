# -*- coding: utf-8 -*-
"""
采集香港环境保护署（EPD）空气质量监测网络日数据。

入口：https://cd.epic.epd.gov.hk/EPICDI/air/station/?lang=en
方式：GET 打开查询页，解析 JSF ViewState，再 POST 表单下载 CSV。
范围：全部 15 个一般站 + 3 个路边站，2019-01-01 至 2026-05-31，日尺度。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

URL = "https://cd.epic.epd.gov.hk/EPICDI/air/station/?lang=en"
START = "2019/01/01"
END = "2026/05/31"

# 站点坐标用于绘图与空间描述（近似坐标，模型中外生变量按香港城市尺度对齐）
STATIONS = {
    "CENTRAL/WESTERN": ("general", 22.2850, 114.1500),
    "EASTERN": ("general", 22.2820, 114.2220),
    "KWAI CHUNG": ("general", 22.3570, 114.1300),
    "KWUN TONG": ("general", 22.3180, 114.2230),
    "NORTH": ("general", 22.5010, 114.1280),
    "SHAM SHUI PO": ("general", 22.3300, 114.1600),
    "SHATIN": ("general", 22.3770, 114.1850),
    "SOUTHERN": ("general", 22.2450, 114.1600),
    "TAI PO": ("general", 22.4500, 114.1700),
    "TAP MUN": ("general", 22.4710, 114.3600),
    "TSEUNG KWAN O": ("general", 22.3070, 114.2600),
    "TSUEN WAN": ("general", 22.3720, 114.1150),
    "TUEN MUN": ("general", 22.3910, 113.9760),
    "TUNG CHUNG": ("general", 22.2890, 113.9430),
    "YUEN LONG": ("general", 22.4450, 114.0350),
    "CAUSEWAY BAY": ("roadside", 22.2800, 114.1850),
    "CENTRAL": ("roadside", 22.2820, 114.1580),
    "MONG KOK": ("roadside", 22.3190, 114.1690),
}

PARAM_NAMES = {
    "CARBON MONOXIDE": "co",
    "FINE SUSPENDED PARTICULATES": "pm25",
    "NITROGEN DIOXIDE": "no2",
    "NITROGEN OXIDES": "nox",
    "OZONE": "o3",
    "RESPIRABLE SUSPENDED PARTICULATES": "pm10",
    "SULPHUR DIOXIDE": "so2",
}




def make_session():
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    retry = Retry(total=3, backoff_factor=3, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s


def parse_checkboxes(html, suffix):
    """返回 {控件名: 标签文本}。标签通常在 input 前或后的 250 字符内。"""
    result = {}
    pattern = r'<input[^>]*name="([^"]*%s)"[^>]*>' % re.escape(suffix)
    for m in re.finditer(pattern, html):
        name = m.group(1)
        ctx = html[max(0, m.start() - 260): m.end() + 320]
        text = re.sub(r"<[^>]+>", " ", ctx)
        text = re.sub(r"\s+", " ", text).strip().upper()
        result[name] = text
    return result


def main():
    s = make_session()
    r = s.get(URL, timeout=60)
    r.raise_for_status()
    html = r.text

    vs = re.search(r'name="jakarta\.faces\.ViewState" value="([^"]*)"', html)
    if not vs:
        raise RuntimeError("未找到 JSF ViewState，页面结构可能已变化")
    view_state = vs.group(1)

    param_boxes = parse_checkboxes(html, ":parameters")
    station_boxes = parse_checkboxes(html, ":stations")
    if not param_boxes or not station_boxes:
        raise RuntimeError("未解析到参数或站点复选框")

    payload = {
        "form_SUBMIT": "1",
        "jakarta.faces.ViewState": view_state,
        "downloadToken": "",
        "requestType": "download",
        "timerange": "daily",
        "dailyFromDate": START,
        "dailyToDate": END,
        "excel_by_station": "Download CSV (By Station)",
    }

    # 直接勾选全部参数与全部站点，避免页面标签关联变化导致漏选
    for name in param_boxes:
        payload[name] = "true"
    for name in station_boxes:
        payload[name] = "true"

    print("参数复选框:", len(param_boxes), "站点复选框:", len(station_boxes))

    resp = s.post(URL, data=payload, timeout=300)
    resp.raise_for_status()
    disposition = resp.headers.get("Content-Disposition", "")
    if "attachment" not in disposition:
        raise RuntimeError("未返回 CSV，可能表单参数失效；Content-Type=%s" % resp.headers.get("Content-Type"))

    raw_path = RAW / "epd_air_daily_raw.csv"
    raw_path.write_bytes(resp.content)
    print("原始 CSV 已保存:", raw_path, len(resp.content), "bytes")

    # 跳过前导说明，定位表头
    text = resp.content.decode("utf-8-sig")
    lines = text.splitlines()
    header_idx = next(i for i, line in enumerate(lines) if line.startswith("DATE,"))
    df = pd.read_csv(raw_path, skiprows=header_idx, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={
        "DATE": "date_raw", "STATION": "station",
        "SO2": "so2", "NOX": "nox", "NO2": "no2", "CO": "co",
        "RSP": "pm10", "O3": "o3", "FSP": "pm25",
    })
    df["date"] = pd.to_datetime(df["date_raw"], format="%d-%m-%Y", errors="coerce")
    df = df.drop(columns=["date_raw"])

    for col in ["so2", "nox", "no2", "co", "pm10", "o3", "pm25"]:
        df[col] = pd.to_numeric(df[col].replace("N.A.", np.nan), errors="coerce")
    # EPD 说明：CO 单位为 10 μg/m³，其余为 μg/m³
    df["co"] = df["co"] * 10.0

    df = df.dropna(subset=["date", "station"])
    df = df.sort_values(["station", "date"]).reset_index(drop=True)
    df["station_type"] = df["station"].map(lambda x: STATIONS.get(x, ("unknown", None, None))[0])
    df = df[["date", "station", "station_type", "so2", "nox", "no2", "co", "pm10", "o3", "pm25"]]

    out_path = RAW / "epd_air_daily.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    stations = pd.DataFrame([
        {"station": k, "station_type": v[0], "lat": v[1], "lon": v[2]}
        for k, v in STATIONS.items()
    ])
    stations.to_csv(RAW / "epd_stations.csv", index=False, encoding="utf-8-sig")

    log = {
        "source": "Hong Kong EPD Air Quality Monitoring Network",
        "url": URL,
        "method": "HTTP GET form + POST CSV download",
        "start": START,
        "end": END,
        "rows": int(len(df)),
        "stations": int(df["station"].nunique()),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "missing_rate_pct": {c: round(float(df[c].isna().mean() * 100), 2)
                             for c in ["so2", "nox", "no2", "co", "pm10", "o3", "pm25"]},
        "parameters": ["so2", "nox", "no2", "co", "pm10", "o3", "pm25"],
        "note": "CO 原始单位为 10 μg/m³，已换算为 μg/m³；N.A. 转为空值。",
    }
    (RAW / "collection_log_epd.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
