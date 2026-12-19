# -*- coding: utf-8 -*-
"""
Backtest รอบ 17: รายการเทรดทีละไม้ (เพื่อจำลองพอร์ต) 3 วิธีขาย, สัญญาณเบรกเอาต์ K2 + ตั้งซื้อที่ราคาปิดวันเบรก
  T10   เป้า +10% ตัด −10% (≤400 แท่ง)
  X800  ถือจนราคาปิด 1 ชม. หลุด EMA800 (1 ชม.)  (ตอนเข้าต้องอยู่เหนือเส้น; ≤1600 แท่ง)
  MIX   ขาย 90% ที่ +10% ที่เหลือถือจนหลุด EMA800 (ถ้าหลุดเส้นก่อนถึง +10% ขายหมด)
บรรทัด "BT17|" = [วิธี, ticker, ภูมิภาค, เวลาเข้า, [[น้ำหนัก, เวลาออก, ผลตอบแทน], ...]]
"""
import json

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS
from backtest4 import entries

CAP = 1600


def line_exit(e, px, l, c, line, n):
    last = min(n - 1, e + CAP)
    for j in range(e, last + 1):
        if c[j] < line[j]:
            return j, c[j] / px - 1
    return last, c[last] / px - 1


def main():
    markets = {}
    for key in MARKETS:
        try:
            for t in C.get_universe(key):
                markets.setdefault(t, set()).add(key)
        except Exception as e:
            print(key, e)
    hts = [t for t, ks in markets.items() if ks & HOURLY_MKTS and not t.startswith("^")]
    daily = C.download_prices(hts)
    sigs = {t: B3.k2_days(df) for t, df in daily.items() if len(df) >= 300}
    hourly = C.download_hourly([t for t in sigs if sigs[t]], period="730d")
    B3.TARGET, B3.MAX_H = 0.10, 400
    for t, hdf in hourly.items():
        if len(hdf) < 900:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        n = len(c)
        idx = hdf.index
        ts = lambda j: idx[j].strftime("%Y-%m-%d %H:%M")
        hd = idx.tz_convert(None).normalize().values
        day_list = np.unique(hd)
        line = C.ema(hdf["Close"], 800).values.copy()
        line[:800] = np.nan
        rg = region(t)
        busy = {}
        for d, cb in sigs[t]:
            got = entries(np.datetime64(pd.Timestamp(d).normalize()), cb, hd, day_list, o, l, c).get("L0")
            if not got or got[0] < 1:
                continue
            e, px = got[0], got[1]
            out = {}
            r = B3.run_trade(e, px, o, h, l, c, 0.10, True)
            if r is None:
                r = (c[-1] / px - 1, n - e, "O", n - 1)
            out["T10"] = [[1.0, ts(r[3]), round(float(r[0]), 4)]]
            if np.isfinite(line[e - 1]) and c[e - 1] > line[e - 1]:
                j, rr = line_exit(e, px, l, c, line, n)
                out["X800"] = [[1.0, ts(j), round(float(rr), 4)]]
                out["T10L"] = out["T10"]            # เป้า 10% เฉพาะสัญญาณที่อยู่เหนือเส้น (เทียบกันตรงๆ)
                hit = next((k for k in range(e + 1, j + 1) if h[k] >= px * 1.10), None)
                if hit is None:
                    out["MIX"] = [[1.0, ts(j), round(float(rr), 4)]]
                else:
                    j2, r2 = line_exit(hit, px, l, c, line, n)
                    out["MIX"] = [[0.9, ts(hit), 0.10], [0.1, ts(j2), round(float(r2), 4)]]
            for m, legs in out.items():
                if e <= busy.get(m, -1):
                    continue
                main_exit = legs[0][1]
                busy[m] = int(np.searchsorted(idx.strftime("%Y-%m-%d %H:%M").values, main_exit))
                print("BT17|" + json.dumps([m, t, rg, ts(e), legs], ensure_ascii=False))


if __name__ == "__main__":
    main()
