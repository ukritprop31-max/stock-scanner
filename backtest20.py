# -*- coding: utf-8 -*-
"""
Backtest รอบ 20: หลังเบรกเอาต์ รอ "Signal ของ MACD รายชั่วโมงย่อต่ำกว่า 0" ค่อยซื้อ ดีกว่าตั้งซื้อที่ราคาปิดวันเบรกไหม
จุดเข้า (หลังวันเบรก):
  D      ซื้อราคาเปิดวันถัดไป
  L0     ตั้งซื้อที่ราคาปิดวันเบรก (ภายใน 5 วัน) — วิธีเดิม
  S0_5   Signal (1 ชม.) ต่ำกว่า 0 ครั้งแรก ภายใน 5 วัน → ซื้อแท่งถัดไป
  S0_10  เหมือนกัน แต่รอได้ 10 วัน
  S0R_10 Signal < 0 แล้วรอ MACD ตัดขึ้นเหนือ Signal อีกครั้ง (กลับตัว) ภายใน 10 วัน → ซื้อแท่งถัดไป
ทดสอบทั้งเบรกเอาต์ทั้งหมด (BK) และเบรกเอาต์ + ชอตรายวัน (BK+SD)
วิธีขาย: T10 (+10%/−10%), UX (ชอตควรออก 1 ชม.), MIX (ขาย 90% ที่ +10% ที่เหลือตามชอตออก)
บรรทัด "BT20|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS
from backtest4 import entries
from backtest18 import ux_exit

METHODS = ["D", "L0", "S0_5", "S0_10", "S0R_10"]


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
    hourly = C.download_hourly([t for t in hts if t in daily], period="730d")
    print(f"รายชั่วโมง {len(hourly)} ตัว ({time.time() - t0:.0f}s)")
    B3.TARGET, B3.MAX_H = 0.10, 400
    acc, cnt = {}, {}
    for t, hdf in hourly.items():
        df = daily.get(t)
        if df is None or len(df) < 850 or len(hdf) < 900:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        n = len(c)
        idx = hdf.index.tz_convert(None)
        hd = idx.normalize().values
        day_list = np.unique(hd)
        hi = C.indicators(hdf)
        m, s = hi["macd"].values, hi["msig"].values
        ux = (hi["ema12"].values < hi["ema800"].values) & (s < 0); ux[:800] = False
        di = C.indicators(df)
        D = [di[f"ema{k}"] for k in C.EMA_LENS]
        rib6 = np.all([(D[i] > D[i + 1]).values for i in range(5)], axis=0); rib6[:800] = False
        sdd = pd.Series(rib6 & (di["rsi"].values > 50) & (di["macd"].values > 0) & (di["msig"].values > 0), index=df.index.normalize())
        rg = region(t)
        busy = {}
        for d, cb in B3.k2_days(df):
            dn = pd.Timestamp(d).normalize(); d64 = np.datetime64(dn)
            ent = entries(d64, cb, hd, day_list, o, l, c)
            if "D" not in ent or ent["D"][0] < 801:
                continue
            start = ent["D"][0]
            di0 = np.searchsorted(day_list, d64, side="right")
            endk = lambda k: n if di0 + k >= len(day_list) else np.searchsorted(hd, day_list[di0 + k], side="left")
            e5, e10 = endk(5), endk(10)
            for j in range(max(start, 1), e10):
                if j + 1 >= n:
                    break
                if s[j] < 0 and s[j - 1] >= 0 or (s[j] < 0 and j == start):
                    if j < e5:
                        ent.setdefault("S0_5", (j + 1, o[j + 1], False))
                    ent.setdefault("S0_10", (j + 1, o[j + 1], False))
                if "S0_10" in ent and j >= ent["S0_10"][0] and m[j] > s[j] and m[j - 1] <= s[j - 1]:
                    ent.setdefault("S0R_10", (j + 1, o[j + 1], False))
            sets = ["BK"] + (["BK+SD"] if bool(sdd.get(dn, False)) else [])
            base = ent["L0"][1] if "L0" in ent else None
            for st in sets:
                for mth in METHODS:
                    for g in ("ทั้งหมด", rg):
                        k = (st, mth, g); cnt.setdefault(k, [0, 0]); cnt[k][0] += 1
                        if mth in ent:
                            cnt[k][1] += 1
                    got = ent.get(mth)
                    if not got or got[0] < 801:
                        continue
                    e, px, lim = got
                    for ex in ("T10", "UX", "MIX"):
                        key = (st, mth, ex)
                        if e <= busy.get(key, -1):
                            continue
                        if ex == "T10":
                            r = B3.run_trade(e, px, o, h, l, c, 0.10, lim)
                            if r is None:
                                continue
                            res, busy[key] = r[0], r[3]
                        elif ex == "UX":
                            r = ux_exit(e, px, c, ux); res, busy[key] = r[0], r[2]
                        else:
                            r0 = ux_exit(e, px, c, ux)
                            hit = next((k2 for k2 in range(e + (1 if lim else 0), r0[2] + 1) if h[k2] >= px * 1.10), None)
                            res = r0[0] if hit is None else 0.9 * 0.10 + 0.1 * r0[0]
                            busy[key] = r0[2] if hit is None else hit
                        vs = (px / base - 1) if base else None
                        per = "ก่อน ธ.ค.68" if idx[e] < B3.SPLIT else "ปีล่าสุด"
                        for g in ("ทั้งหมด", rg):
                            for p in ("รวม", per):
                                acc.setdefault((st, mth, ex, g, p), []).append((res, vs))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for (st, mth, ex, g, p), tr in sorted(acc.items()):
        a = np.array([x[0] for x in tr]); vs = [x[1] for x in tr if x[1] is not None]
        cc = cnt.get((st, mth, g), [0, 0])
        print("BT20|" + json.dumps({"set": st, "m": mth, "ex": ex, "reg": g, "per": p, "n": len(tr),
                                    "fill": round(cc[1] / cc[0] * 100, 1) if cc[0] else None,
                                    "win": round(float((a > 0).mean() * 100), 1), "avg": round(float(a.mean() * 100), 2),
                                    "p10": round(float(np.percentile(a, 10) * 100), 1),
                                    "vsL0": round(float(np.mean(vs) * 100), 2) if vs else None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
