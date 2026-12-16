# -*- coding: utf-8 -*-
"""
Backtest รอบ 6: กำไรครบ +10% แล้ว ขายคืนทุน + กำไร 5% ที่เหลือ (มูลค่า ~5% ของทุน ≈ 4.5% ของหุ้น) ห้อยไว้
กำไรรวมต่อไม้ที่ชนะ = 5% + 5% × R  (R = ราคาขายส่วนที่ห้อย / ราคาตอนถึง +10%)  เทียบกับขายหมดที่ 10% = 10%
วิธีออกของส่วนที่ห้อย:
  H60/H120/H250  ถือต่อ ~60/120/250 วันทำการ (400/800/1600 แท่งชม.) แล้วขาย
  TS15/TS20/TS30  ขายเมื่อราคาลงจากจุดสูงสุดหลังถึงเป้า 15/20/30% (ถือไม่เกิน 1600 แท่ง)
  E50  ขายเมื่อราคาปิดรายวันหลุด EMA50 (ถือไม่เกิน 1600 แท่ง)
ถ้าข้อมูลหมดก่อน = ขายที่ราคาล่าสุด (นับแยกว่า 'ยังถืออยู่')
เข้าซื้อ: ตั้งซื้อที่ราคาปิดวันเบรก (L0) ภายใน 5 วัน, ตัดขาดทุน −10%
ผลพิมพ์ใน log บรรทัดขึ้นต้น "BT6|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS
from backtest4 import entries

RULES = ["H60", "H120", "H250", "TS15", "TS20", "TS30", "E50"]
CAP = 1600


def runner(j0, h, l, c, e50, rule):
    """j0 = แท่งที่ถึงเป้า, ราคาอ้างอิง = c ตอนถึงเป้า (ใช้ราคาเป้าที่ส่งเข้ามาแทน) คืน (ราคาขาย, ยังถืออยู่?)"""
    n = len(c)
    if rule.startswith("H"):
        k = {"H60": 400, "H120": 800, "H250": 1600}[rule]
        e = j0 + k
        return (c[e], False) if e < n else (c[-1], True)
    last = min(n - 1, j0 + CAP)
    if rule.startswith("TS"):
        dd = int(rule[2:]) / 100
        peak = h[j0]
        for j in range(j0 + 1, last + 1):
            if l[j] <= peak * (1 - dd):
                return peak * (1 - dd), False
            peak = max(peak, h[j])
    else:
        for j in range(j0 + 1, last + 1):
            if e50[j] and c[j] < e50[j]:
                return c[j], False
    return c[last], last == n - 1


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
    B3.TARGET, B3.MAX_H = 0.10, 400
    base, rr = {}, {}
    for t, hdf in hourly.items():
        if len(hdf) < 200:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        hdates = hdf.index.tz_convert(None).normalize().values
        day_list = np.unique(hdates)
        first_day = day_list[0] + np.timedelta64(30, "D")
        # EMA50 รายวันของ "วันก่อนหน้า" วางลงแท่งชั่วโมง (ไม่ดูอนาคต)
        dfd = daily[t]
        e50d = C.ema(dfd["Close"], 50).shift(1)
        e50d.index = e50d.index.normalize()
        e50 = e50d.reindex(pd.DatetimeIndex(hdates), method="ffill").values
        rg = region(t)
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
                continue
            busy = res[3]
            per = "ปีแรก" if pd.Timestamp(d) < B3.SPLIT else "ปีหลัง"
            for g in ("ทั้งหมด", rg):
                for p in ("รวม", per):
                    base.setdefault((g, p), []).append(res)
            if res[2] == "W":
                tgt_px = got[1] * 1.10
                for rule in RULES:
                    px, still = runner(res[3], h, l, c, e50, rule)
                    for g in ("ทั้งหมด", rg):
                        for p in ("รวม", per):
                            rr.setdefault((rule, g, p), []).append((px / tgt_px, still))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for (g, p), tr in sorted(base.items()):
        a = np.array([x[0] for x in tr]); oc = np.array([x[2] for x in tr])
        print("BT6|" + json.dumps({"rule": "BASE", "reg": g, "per": p, "n": len(tr), "win": round(float((oc == "W").mean() * 100), 1),
                                   "avg": round(float(a.mean() * 100), 2)}, ensure_ascii=False))
        nw = int((oc == "W").sum())
        for rule in RULES:
            x = rr.get((rule, g, p), [])
            if not x:
                continue
            R = np.array([v[0] for v in x]); st = np.array([v[1] for v in x])
            extra = 5 * (R - 1)                      # กำไรเพิ่ม (หน่วย % ของทุน) ต่อไม้ที่ชนะ เทียบขายหมดที่ 10%
            print("BT6|" + json.dumps({"rule": rule, "reg": g, "per": p, "wins": len(R), "R_mean": round(float(R.mean()), 3),
                                       "R_med": round(float(np.median(R)), 3), "R_gt1": round(float((R > 1).mean() * 100), 1),
                                       "R_p90": round(float(np.percentile(R, 90)), 2), "R_max": round(float(R.max()), 2),
                                       "extra_per_win": round(float(extra.mean()), 2),
                                       "avg_all": round(float((a.sum() * 100 + extra.sum()) / len(a)), 2),
                                       "still_open": round(float(st.mean() * 100), 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
