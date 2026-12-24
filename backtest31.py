# -*- coding: utf-8 -*-
"""
Backtest รอบ 31: ⭐ เบรกเอาต์ ผสม 🏆 ชนะบ่อย (ข้อมูลรายวัน 10 ปี)
BK    : ⭐ เบรกเอาต์ + ชอตรายวัน (วันเบรก) → ตั้งซื้อราคาปิดวันเบรก ภายใน 5 วัน
W     : 🏆 RSI-MA>70 + ชอตรายวัน + ATR 3–5% → ซื้อราคาเปิดวันถัดไป
BOTH_L: วันที่ผ่านทั้ง 2 ชุด (มีเบรกเอาต์ใน 5 วันล่าสุด + ผ่าน 🏆 วันนี้ + ราคาย่อจากราคาตั้งซื้อไม่เกิน 8%) → ตั้งซื้อราคาปิดวันเบรก ภายใน 5 วัน
BOTH_O: วันที่ผ่านทั้ง 2 ชุด → ซื้อราคาเปิดวันถัดไป
UNION : ผ่านชุดใดชุดหนึ่ง (W ใช้ราคาเปิด, BK ใช้ตั้งซื้อ) · ต่อหุ้นไม่ซ้อนไม้ภายใน 5 วัน
วิธีขาย: +10/−10, +7/−10, +5/−10, +5/−15 ภายใน 60 วัน · ราคาเปิดกระโดดข้ามจุดตัด = ขาดทุนตามจริง
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS
from backtest19 import conds

EXITS = {"+10/-10": (0.10, 0.10), "+7/-10": (0.07, 0.10), "+5/-10": (0.05, 0.10), "+5/-15": (0.05, 0.15)}


def trade(j, px, o, h, l, c, up, dn, limit_day):
    n = len(c)
    stop, tgt = px * (1 - dn), px * (1 + up)
    for k in range(j, min(n, j + 60)):
        if k > j and o[k] <= stop:
            return o[k] / px - 1
        if l[k] <= stop:
            return -dn
        if limit_day and k == j:
            continue
        if k > j and o[k] >= tgt:
            return o[k] / px - 1
        if h[k] >= tgt:
            return up
    if j + 60 > n:
        return None
    return c[j + 59] / px - 1


def fill(i, lim, o, l, n):
    for k in range(i + 1, min(n, i + 6)):
        if l[k] <= lim:
            return k, min(o[k], lim)
    return None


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
    acc = {}
    years = {}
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
            W = r70 & sd & (ap >= 3) & (ap <= 5)
            W[:260] = False
            bkd = np.full(n, -1); bkc = np.full(n, np.nan)          # เบรกเอาต์ล่าสุดภายใน 5 วัน
            bkday = np.zeros(n, bool)
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d)
                if i < 260:
                    continue
                bkday[i] = True
                for q in range(i, min(n, i + 5)):
                    bkd[q] = i; bkc[q] = cb
            rg = region(t)
            yrs = len(df) / 252
            # รายการไม้: (ชุด, วันสัญญาณ, วันเข้า, ราคา, ไม้ตั้งซื้อ?)
            E = {"BK": [], "W": [], "BOTH_L": [], "BOTH_O": [], "UNION": []}
            for i in np.flatnonzero(bkday & sd):
                f = fill(i, bkc[i], o, l, n)
                if f:
                    E["BK"].append((i, f[0], f[1], True))
            for i in np.flatnonzero(W):
                if i + 1 < n:
                    E["W"].append((i, i + 1, o[i + 1], False))
            both = W & (bkd >= 0) & (c >= bkc * 0.92) & (ap >= 2.5)
            for i in np.flatnonzero(both):
                f = fill(i, bkc[i], o, l, n)
                if f:
                    E["BOTH_L"].append((i, f[0], f[1], True))
                if i + 1 < n:
                    E["BOTH_O"].append((i, i + 1, o[i + 1], False))
            E["UNION"] = sorted(E["BK"] + E["W"], key=lambda x: x[1])
            for name, lst in E.items():
                for ex, (up, dn) in EXITS.items():
                    busy = -1
                    for i, j, px, lim in lst:
                        if not px > 0:
                            continue
                        if name in ("BK", "UNION", "BOTH_L", "BOTH_O") and j <= busy:
                            continue
                        r = trade(j, px, o, h, l, c, up, dn, lim)
                        if r is None:
                            continue
                        busy = j + 5
                        per = "59-64" if df.index[i] < pd.Timestamp("2022-01-01") else "65-69"
                        for g in ("ทั้งหมด", rg):
                            for p in ("รวม", per):
                                a = acc.setdefault((name, ex, g, p), [])
                                a.append(r)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, ex, g, p), lst in sorted(acc.items()):
        r = np.array(lst) * 100
        print("S|" + json.dumps({"set": name, "ex": ex, "reg": g, "per": p, "n": len(r), "win": round((r > 0).mean() * 100, 1),
                                 "avg": round(r.mean(), 2), "worst": round(r.min(), 1)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
