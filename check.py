# -*- coding: utf-8 -*-
"""เช็กสถานะหุ้นรายตัวแบบเดียวกับในเว็บ: python check.py ANET [QNT ...]"""
import json
import sys

import scanner_core as C
import scan as S

ts = sys.argv[1:] or ["ANET"]
daily = C.download_prices(ts)
hourly = C.download_hourly(ts, period="730d")
for t in ts:
    df = daily.get(t)
    if df is None:
        print("CHK|" + json.dumps({"t": t, "err": "no daily"})); continue
    ind = C.indicators(df)
    last = df.iloc[-1]
    out = {"t": t, "date": str(df.index[-1].date()), "c": round(float(last["Close"]), 2),
           "chg": round(float(df["Close"].iloc[-1] / df["Close"].iloc[-2] * 100 - 100), 2),
           "rsi": round(float(ind["rsi"].iloc[-1]), 1), "rsima": round(float(ind["rsima"].iloc[-1]), 1),
           "macd": round(float(ind["macd"].iloc[-1]), 3), "msig": round(float(ind["msig"].iloc[-1]), 3),
           **{f"e{n}": round(float(ind[f"ema{n}"].iloc[-1]), 2) for n in C.EMA_LENS},
           **S.breakout_fields(df, ind)}
    h = hourly.get(t)
    if h is not None and len(h):
        out.update(S.hourly_fields(h))
        out["h_last"] = str(h.index[-1]); out["h_close"] = round(float(h["Close"].iloc[-1]), 2)
    print("CHK|" + json.dumps(out, ensure_ascii=False, default=str))
