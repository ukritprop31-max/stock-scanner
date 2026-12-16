# -*- coding: utf-8 -*-
"""
Backtest รอบ 5: เป้ากำไร 10% / 15% / 20% แบบไหนคุ้มกว่า (สัญญาณเบรกเอาต์ K2, ภายใน 5 วันหลังวันเบรก)
วิธีเข้า: D = ซื้อทันทีวันรุ่งขึ้น, L0 = ตั้งซื้อที่ราคาปิดวันเบรก, L4 = ตั้งซื้อต่ำกว่า 4%
ตัดขาดทุน 10% / 15% · ถือไม่เกิน 400 แท่งชม. (≈60 วันทำการ) หรือ 800 แท่ง (≈120 วัน)
ผลพิมพ์ใน log บรรทัดขึ้นต้น "BT5|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS
from backtest4 import entries

TARGETS = [0.10, 0.15, 0.20]
STOPS = [0.10, 0.15]
HOLDS = [400, 800]
METHODS = ["D", "L0", "L4"]


def main():
    t0 = time.time()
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
    print(f"รายชั่วโมง {len(hourly)} ตัว ({time.time() - t0:.0f}s)")
    prep = []
    for t, hdf in hourly.items():
        if len(hdf) < 200:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        hdates = hdf.index.tz_convert(None).normalize().values
        day_list = np.unique(hdates)
        first_day = day_list[0] + np.timedelta64(30, "D")
        ents = []
        for d, cb in sigs[t]:
            d64 = np.datetime64(pd.Timestamp(d).normalize())
            if d64 < first_day:
                continue
            e = entries(d64, cb, hdates, day_list, o, l, c)
            if "D" in e:
                ents.append(("ปีแรก" if pd.Timestamp(d) < B3.SPLIT else "ปีหลัง", e))
        prep.append((region(t), o, h, l, c, ents))
    acc = {}
    for tg in TARGETS:
        B3.TARGET = tg
        for hold in HOLDS:
            B3.MAX_H = hold
            for sl in STOPS:
                for rg, o, h, l, c, ents in prep:
                    busy = {k: -1 for k in METHODS}
                    for per, e in ents:
                        for m in METHODS:
                            got = e.get(m)
                            if not got or got[0] <= busy[m]:
                                continue
                            res = B3.run_trade(got[0], got[1], o, h, l, c, sl, got[2])
                            if res is None:
                                continue
                            busy[m] = res[3]
                            for g in ("ทั้งหมด", rg):
                                for p in ("รวม", per):
                                    acc.setdefault((tg, hold, sl, m, g, p), []).append(res)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for (tg, hold, sl, m, g, p), tr in sorted(acc.items()):
        a = np.array([x[0] for x in tr]); oc = np.array([x[2] for x in tr]); b = np.array([x[1] for x in tr])
        print("BT5|" + json.dumps({"tg": tg, "hold": hold, "stop": sl, "m": m, "reg": g, "per": p, "n": len(tr),
                                   "win": round(float((oc == "W").mean() * 100), 1),
                                   "loss": round(float((oc == "L").mean() * 100), 1),
                                   "avg": round(float(a.mean() * 100), 2),
                                   "bars": round(float(b.mean()), 0),
                                   "med_win_bars": int(np.median(b[oc == "W"])) if (oc == "W").any() else None},
                                  ensure_ascii=False))


if __name__ == "__main__":
    main()
