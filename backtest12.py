# -*- coding: utf-8 -*-
"""
Backtest รอบ 12: ถือสั้น เป้า +10% ตัด −10% (≤400 แท่งชม.) — สถานะรายชั่วโมง "MACD > 0 และ RSI-based MA ≥ 45" ช่วยไหม
ก) กรองสัญญาณเบรกเอาต์ (K2): ดูสถานะชั่วโมงของแท่งที่ปิดล่าสุดก่อนเข้า → แยกผลผ่าน / ไม่ผ่าน (วิธีเข้า D และ L0)
ข) ใช้เป็นจุดเข้าเดี่ยว: แท่งที่เงื่อนไขเพิ่งเป็นจริง (เปลี่ยนจากเท็จเป็นจริง) เข้าแท่งถัดไป
   HX   เงื่อนไขชั่วโมงอย่างเดียว
   HXT  + รายวันเหนือ EMA200 ที่ชี้ขึ้น (วันก่อนหน้า)
   HXW  + สัปดาห์ขาขึ้น (MACD(W) > Signal, RSI(W) 50–70) + รายวันเหนือ EMA200
   RND  ตัวเทียบ: เข้าแบบสุ่ม (ทุกแท่งมีโอกาสเท่ากัน ~ความถี่เดียวกับ HX)
บรรทัด "BT12|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS, weekly_features
from backtest4 import entries

B3.TARGET, B3.MAX_H = 0.10, 400


def main():
    t0 = time.time()
    rng = np.random.default_rng(7)
    markets = {}
    for key in MARKETS:
        try:
            for t in C.get_universe(key):
                markets.setdefault(t, set()).add(key)
        except Exception as e:
            print(key, e)
    hts = [t for t, ks in markets.items() if ks & HOURLY_MKTS and not t.startswith("^")]
    daily = C.download_prices(hts)
    hourly = C.download_hourly([t for t in hts if t in daily], period="730d")
    print(f"รายชั่วโมง {len(hourly)} ตัว ({time.time() - t0:.0f}s)")
    acc = {}

    def add(key, res, per, rg):
        for g in ("ทั้งหมด", rg):
            for p in ("รวม", per):
                acc.setdefault(key + (g, p), []).append(res)

    for t, hdf in hourly.items():
        df = daily.get(t)
        if df is None or len(df) < 300 or len(hdf) < 300:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        idx = hdf.index.tz_convert(None)
        hd = idx.normalize().values
        day_list = np.unique(hd)
        hi = C.indicators(hdf)
        ok = ((hi["macd"] > 0) & (hi["rsima"] >= 45)).values
        # รายวัน (วันก่อนหน้า): เหนือ EMA200 ชี้ขึ้น, สัปดาห์ขาขึ้น
        e200 = C.ema(df["Close"], 200)
        t1 = ((df["Close"] > e200) & (e200 > e200.shift(20)))
        w = weekly_features(df)
        wup = w["w_macd_up"] & w["w_rsi"].between(50, 70)
        dd_ = pd.DataFrame({"t1": t1.astype(float), "w": wup.astype(float)}, index=df.index.normalize()).shift(1)
        DD = dd_.reindex(pd.DatetimeIndex(hd), method="ffill")
        T1, WU = DD["t1"].values == 1, DD["w"].values == 1
        rg = region(t)
        first = 120
        # ก) กรองสัญญาณเบรกเอาต์
        busy = {}
        for d, cb in B3.k2_days(df):
            d64 = np.datetime64(pd.Timestamp(d).normalize())
            if d64 < day_list[0] + np.timedelta64(30, "D"):
                continue
            ent = entries(d64, cb, hd, day_list, o, l, c)
            per = "ก่อน ธ.ค.68" if pd.Timestamp(d) < B3.SPLIT else "ปีล่าสุด"
            for m in ("D", "L0"):
                got = ent.get(m)
                if not got or got[0] <= busy.get(m, -1) or got[0] < 1:
                    continue
                res = B3.run_trade(got[0], got[1], o, h, l, c, 0.10, got[2])
                if res is None:
                    continue
                busy[m] = res[3]
                state = "ผ่าน" if ok[got[0] - 1] else "ไม่ผ่าน"
                add(("K2-" + m, "ทั้งหมด"), res, per, rg)
                add(("K2-" + m, state), res, per, rg)
        # ข) จุดเข้าเดี่ยว
        trans = np.zeros(len(ok), bool)
        trans[1:] = ok[1:] & ~ok[:-1]
        rules = {"HX": trans, "HXT": trans & T1, "HXW": trans & T1 & WU}
        p_rnd = trans[first:].mean()
        rules["RND"] = rng.random(len(ok)) < p_rnd
        for name, sig in rules.items():
            busy_i = -1
            for j in np.nonzero(sig)[0]:
                if j < first or j + 1 >= len(o) or j + 1 <= busy_i:
                    continue
                res = B3.run_trade(j + 1, o[j + 1], o, h, l, c, 0.10)
                if res is None:
                    continue
                busy_i = res[3]
                per = "ก่อน ธ.ค.68" if idx[j] < B3.SPLIT else "ปีล่าสุด"
                add((name, "-"), res, per, rg)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for k, tr in sorted(acc.items()):
        a = np.array([x[0] for x in tr]); oc = np.array([x[2] for x in tr]); b = np.array([x[1] for x in tr])
        print("BT12|" + json.dumps({"s": k[0], "state": k[1], "reg": k[2], "per": k[3], "n": len(tr),
                                    "win": round(float((oc == "W").mean() * 100), 1), "avg": round(float(a.mean() * 100), 2),
                                    "med_win_bars": int(np.median(b[oc == "W"])) if (oc == "W").any() else None},
                                   ensure_ascii=False))


if __name__ == "__main__":
    main()
