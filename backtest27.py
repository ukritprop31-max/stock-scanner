# -*- coding: utf-8 -*-
"""
Backtest รอบ 27: ชุด 🏆 ชนะบ่อย (RSI-MA>70 + ชอตรายวัน + ATR 3–5%) ซื้อราคาเปิดวันถัดไป · กติกา +5%/−15% ภายใน 60 วัน
วัดหลังซื้อ: วิ่งขึ้นก่อนหรือย่อก่อน (แตะ ±2%, ±3% ก่อน), ย่อลึกสุดก่อนขาย, บวกสูงสุดก่อนขาย, บวก/ย่อสูงสุดใน 60 วัน (ไม่สนการขาย)
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS
from backtest19 import conds


def first_touch(j, px, h, l, n, k):
    for t in range(j, min(n, j + 60)):
        u, d = h[t] >= px * (1 + k), l[t] <= px * (1 - k)
        if u and d:
            return "both"
        if u:
            return "up"
        if d:
            return "dn"
    return "none"


def main():
    t0 = time.time()
    C.HISTORY_PERIOD = "10y"
    markets = {}
    for key in MARKETS:
        try:
            for t in C.get_universe(key):
                markets.setdefault(t, set()).add(key)
        except Exception as e:
            print(key, e)
    data = C.download_prices([t for t in markets if not t.startswith("^")])
    T = []
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            X = conds(df)
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            ap = (tr.rolling(14).mean() / df["Close"] * 100).values
            sd = X["SD"].values; r70 = X["R70"].values
            rg = region(t)
            for i in range(260, n - 61):
                if not (r70[i] and sd[i] and 3 <= ap[i] <= 5):
                    continue
                j = i + 1; px = o[j]
                if not px > 0:
                    continue
                res, ex = "time", j + 59
                for k in range(j, j + 60):
                    if l[k] <= px * 0.85:
                        res, ex = "stop", k; break
                    if h[k] >= px * 1.05:
                        res, ex = "win", k; break
                seg_l = l[j:ex + 1]; seg_h = h[j:ex + 1]
                # วันขาย: ถ้าชนะ ใช้ low ถึงวันก่อนขาย + low วันขาย (อาจเกิดหลังแตะเป้า → นับแบบระวัง)
                T.append({
                    "reg": rg, "per": "59-64" if df.index[i] < pd.Timestamp("2022-01-01") else "65-69",
                    "res": res, "days": ex - j + 1,
                    "dip": (1 - seg_l.min() / px) * 100,                       # ย่อลึกสุดก่อนขาย (บวก = ต่ำกว่าทุน)
                    "dip_prev": (1 - l[j:ex].min() / px) * 100 if ex > j else 0.0,   # ไม่นับวันขาย
                    "run": (seg_h.max() / px - 1) * 100,                       # บวกสูงสุดก่อนขาย
                    "mfe": (h[j:j + 60].max() / px - 1) * 100, "mae": (1 - l[j:j + 60].min() / px) * 100,
                    "d1": (c[j] / px - 1) * 100,
                    "f2": first_touch(j, px, h, l, n, 0.02), "f3": first_touch(j, px, h, l, n, 0.03),
                })
        except Exception as e:
            print("ข้าม", t, e)
    D = pd.DataFrame(T)
    def summ(g, name, per):
        x = g
        if len(x) == 0:
            return
        w = x[x.res == "win"]; s = x[x.res == "stop"]
        b = lambda v, edges: [round(((v > a) & (v <= z)).mean() * 100, 1) for a, z in edges]
        out = {
            "reg": name, "per": per, "n": len(x),
            "win": round((x.res == "win").mean() * 100, 1), "stop": round((x.res == "stop").mean() * 100, 1),
            "f2": {k: round((x.f2 == k).mean() * 100, 1) for k in ("up", "dn", "both", "none")},
            "f3": {k: round((x.f3 == k).mean() * 100, 1) for k in ("up", "dn", "both", "none")},
            "d1pos": round((x.d1 > 0).mean() * 100, 1), "d1med": round(x.d1.median(), 2),
            # ไม้ที่ชนะ: ย่อลงก่อนถึง +5% ลึกแค่ไหน (ไม่นับวันขาย)
            "w_days_med": round(w.days.median(), 1),
            "w_dip_med": round(w.dip_prev.clip(lower=0).median(), 2), "w_dip_p75": round(w.dip_prev.clip(lower=0).quantile(.75), 2),
            "w_dip_p90": round(w.dip_prev.clip(lower=0).quantile(.9), 2),
            "w_dip_bk": b(w.dip_prev, [(-999, 0), (0, 2), (2, 5), (5, 10), (10, 15)]),
            # ไม้ที่โดนตัด: เคยบวกได้เท่าไหร่ก่อนโดน −15%
            "s_days_med": round(s.days.median(), 1) if len(s) else None,
            "s_run_med": round(s.run.clip(lower=0).median(), 2) if len(s) else None,
            "s_run_bk": b(s.run, [(-999, 0), (0, 2), (2, 4), (4, 5)]) if len(s) else None,
            # ทั้ง 60 วัน (ไม่ขาย)
            "mfe_med": round(x.mfe.median(), 1), "mae_med": round(x.mae.clip(lower=0).median(), 1),
            "mfe_bk": b(x.mfe, [(-999, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 9999)]),
            "mae_bk": b(x.mae, [(-999, 0), (0, 2), (2, 5), (5, 10), (10, 15), (15, 9999)]),
        }
        print("S|" + json.dumps(out, ensure_ascii=False))
    for name, g in [("ทั้งหมด", D)] + list(D.groupby("reg")):
        summ(g, name, "รวม")
        for p, gg in g.groupby("per"):
            summ(gg, name, p)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
# rerun
