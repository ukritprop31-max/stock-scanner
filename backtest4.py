# -*- coding: utf-8 -*-
"""
Backtest รอบ 4: หลังเบรกเอาต์ (K2) ถ้าราคาย่อลงไป "ต่ำกว่า" ราคาปิดวันเบรก แล้วค่อยซื้อ ผลเป็นยังไง
ภายใน 5 วันทำการหลังวันเบรก:
  Lx   ตั้งซื้อต่ำกว่าราคาปิดวันเบรก x% (x = 0, 2, 4, 6, 8, 10)  -> ซื้อเมื่อราคาลงมาถึง
  Cx   รอให้ "ราคาปิดรายวัน" ต่ำกว่าราคาปิดวันเบรก x% แล้วซื้อราคาเปิดชั่วโมงแรกของวันถัดไป (x = 0, 3, 5)
ทุกแบบจำลองบนแท่งชั่วโมง เป้า +10% ตัดขาดทุน 7%/10% จากราคาซื้อ ถือไม่เกิน 400 แท่ง
ผลพิมพ์ใน log บรรทัดขึ้นต้น "BT4|" (reach = % ของสัญญาณที่ราคาลงไปถึงจุดนั้น)
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS, HOURLY_MKTS
from backtest3 import k2_days, run_trade, STOPS, SPLIT

LIMITS = [0, 2, 4, 6, 8, 10]
CLOSES = [0, 3, 5]
METHODS = ["D"] + [f"L{x}" for x in LIMITS] + [f"C{x}" for x in CLOSES]


def entries(d64, cb, hdates, day_list, o, l, c):
    start = np.searchsorted(hdates, d64, side="right")
    if start >= len(o):
        return {}
    di = np.searchsorted(day_list, d64, side="right")
    k = di + 5
    end = len(o) if k >= len(day_list) else np.searchsorted(hdates, day_list[k], side="left")
    out = {"D": (start, o[start], False)}
    for x in LIMITS:
        lim = cb * (1 - x / 100)
        for j in range(start, end):
            if l[j] <= lim:
                out[f"L{x}"] = (j, min(o[j], lim), True)
                break
    # ราคาปิดรายวัน = ราคาปิดแท่งชั่วโมงสุดท้ายของวัน
    for x in CLOSES:
        lim = cb * (1 - x / 100)
        for dd in range(di, min(di + 5, len(day_list))):
            a = np.searchsorted(hdates, day_list[dd], side="left")
            b = np.searchsorted(hdates, day_list[dd], side="right")
            if b <= a or b >= len(o):
                break
            if c[b - 1] <= lim:
                out[f"C{x}"] = (b, o[b], False)
                break
    return out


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
    sigs = {}
    for t, df in daily.items():
        if len(df) < 300:
            continue
        try:
            sigs[t] = k2_days(df)
        except Exception as e:
            print("ข้าม", t, e)
    hourly = C.download_hourly([t for t in sigs if sigs[t]], period="730d")
    print(f"รายวัน {len(daily)} · รายชั่วโมง {len(hourly)} ตัว ({time.time() - t0:.0f}s)")
    acc, cnt = {}, {}
    for t, hdf in hourly.items():
        if len(hdf) < 200:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        hdates = hdf.index.tz_convert(None).normalize().values
        day_list = np.unique(hdates)
        first_day = day_list[0] + np.timedelta64(30, "D")
        rg = region(t)
        for sl in STOPS:
            busy = {k: -1 for k in METHODS}
            for d, cb in sigs[t]:
                d64 = np.datetime64(pd.Timestamp(d).normalize())
                if d64 < first_day:
                    continue
                ent = entries(d64, cb, hdates, day_list, o, l, c)
                if "D" not in ent:
                    continue
                per = "ปีแรก" if pd.Timestamp(d) < SPLIT else "ปีหลัง"
                for g in ("ทั้งหมด", rg):
                    cnt[(sl, g)] = cnt.get((sl, g), 0) + 1
                for meth in METHODS:
                    got = ent.get(meth)
                    if got:
                        for g in ("ทั้งหมด", rg):
                            cnt[(meth, sl, g)] = cnt.get((meth, sl, g), 0) + 1
                    if not got or got[0] <= busy[meth]:
                        continue
                    res = run_trade(got[0], got[1], o, h, l, c, sl, got[2])
                    if res is None:
                        continue
                    busy[meth] = res[3]
                    for g in ("ทั้งหมด", rg):
                        for p in ("รวม", per):
                            acc.setdefault((meth, sl, g, p), []).append(res)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for (meth, sl, g, p), tr in sorted(acc.items()):
        a = np.array([x[0] for x in tr]); oc = np.array([x[2] for x in tr]); b = np.array([x[1] for x in tr])
        rec = {"m": meth, "stop": sl, "reg": g, "per": p, "n": len(tr), "win": round(float((oc == "W").mean() * 100), 1),
               "loss": round(float((oc == "L").mean() * 100), 1), "avg": round(float(a.mean() * 100), 2),
               "sum": round(float(a.sum() * 100), 1),
               "med_win_bars": int(np.median(b[oc == "W"])) if (oc == "W").any() else None}
        if p == "รวม":
            rec["reach"] = round(cnt.get((meth, sl, g), 0) / cnt[(sl, g)] * 100, 1)
        print("BT4|" + json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
