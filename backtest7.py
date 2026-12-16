# -*- coding: utf-8 -*-
"""
Backtest รอบ 7: พิมพ์รายการเทรดทีละไม้ (เบรกเอาต์ K2 + ตั้งซื้อที่ราคาปิดวันเบรก L0, เป้า +10%, ตัด −10%)
เพื่อนำไปจำลองพอร์ตจริง (เงินก้อนเดียว แบ่งถือพร้อมกัน N ตัว)
บรรทัด "BT7|" = ticker, region, เวลาเข้า (UTC), เวลาออก (UTC), ผลตอบแทน, ผล
"""
import json

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS
from backtest4 import entries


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
    n = 0
    for t, hdf in hourly.items():
        if len(hdf) < 200:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        hdates = hdf.index.tz_convert(None).normalize().values
        day_list = np.unique(hdates)
        first_day = day_list[0] + np.timedelta64(30, "D")
        busy = -1
        for d, cb in sigs[t]:
            d64 = np.datetime64(pd.Timestamp(d).normalize())
            if d64 < first_day:
                continue
            got = entries(d64, cb, hdates, day_list, o, l, c).get("L0")
            if not got or got[0] <= busy:
                continue
            res = B3.run_trade(got[0], got[1], o, h, l, c, 0.10, True)
            if res is None:
                # ยังถืออยู่ตอนข้อมูลหมด: ปิดที่ราคาล่าสุด (กันพลาดไม้ล่าสุด)
                res = (c[-1] / got[1] - 1, len(c) - got[0], "O", len(c) - 1)
            busy = res[3]
            print("BT7|" + json.dumps([t, region(t), hdf.index[got[0]].strftime("%Y-%m-%d %H:%M"),
                                       hdf.index[res[3]].strftime("%Y-%m-%d %H:%M"), round(float(res[0]), 4), res[2]],
                                      ensure_ascii=False))
            n += 1
    print("รวม", n, "ไม้")


if __name__ == "__main__":
    main()
