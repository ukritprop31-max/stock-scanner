# -*- coding: utf-8 -*-
"""
Backtest รอบ 26c (โอกาสขึ้นถึง +15%): ชุด ⭐ (เบรกเอาต์ + ชอตรายวัน, ตั้งซื้อที่ราคาปิดวันเบรกภายใน 5 วัน) กับเป้า +5% เทียบชุด 🏆 (ข้อมูลรายวัน 10 ปี)
วิธีขาย: +5%/−15%, +5%/−10%, +10%/−10% ภายใน 60 วัน (วันเดียวกันโดนทั้งคู่ = ขาดทุน) · ชนะ = แตะเป้าก่อน หรือครบ 60 วันแล้วปิดบวก
ชุด: BKSD (⭐), BK (เบรกเอาต์อย่างเดียว), W80 (🏆 RSI-MA>70 + ชอตรายวัน + ATR 3–5%, ซื้อราคาเปิดวันถัดไป)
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

EXITS = {"+15/-15": (0.15, 0.15), "+15/-10": (0.15, 0.10), "+15/none": (0.15, 0.999), "+10/none": (0.10, 0.999), "+5/none": (0.05, 0.999)}


def trade(j, px, h, l, c, up, dn, first_limit):
    n = len(c)
    for k in range(j, min(n, j + 60)):
        if l[k] <= px * (1 - dn):
            return -dn, False, True, False, k - j
        if h[k] >= px * (1 + up) and not (first_limit and k == j):
            return up, True, False, True, k - j
    if j + 60 >= n:
        return None
    r = c[j + 59] / px - 1
    return r, r > 0, False, False, 60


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
            ents = {"BKSD": [], "BK": [], "W80": []}
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d)
                if i < 260:
                    continue
                j = next((k for k in range(i + 1, min(i + 6, n)) if l[k] <= cb), None)
                if j is None:
                    continue
                e = (j, min(o[j], cb), True, d)
                ents["BK"].append(e)
                if sd[i]:
                    ents["BKSD"].append(e)
            for i in range(260, n - 1):
                if r70[i] and sd[i] and 3 <= ap[i] <= 5:
                    ents["W80"].append((i + 1, o[i + 1], False, df.index[i]))
            for name, lst in ents.items():
                for ex, (up, dn) in EXITS.items():
                    busy = -1
                    for j, px, lim, d in lst:
                        if name != "W80" and j <= busy:       # เบรกเอาต์: ถือทีละไม้ต่อหุ้น
                            continue
                        res = trade(j, px, h, l, c, up, dn, lim)
                        if res is None:
                            continue
                        busy = j + 5
                        per = "59-64" if d < pd.Timestamp("2022-01-01") else "65-69"
                        for g in ("ทั้งหมด", rg):
                            for p in ("รวม", per):
                                a = acc.setdefault((name, ex, g, p), [0, 0, 0.0, 0, 0, 0, 0])
                                a[0] += 1; a[1] += int(res[1]); a[2] += res[0]; a[3] += int(res[2])
                                a[4] += int((not res[1]) and not res[2])
                                if res[3]:
                                    a[5] += 1; a[6] += res[4]
        except Exception as e:
            print("ข้าม", t, e)
    for (name, ex, g, p), (k, w, s, st, to, ht, hd) in sorted(acc.items()):
        print("S|" + json.dumps({"set": name, "ex": ex, "reg": g, "per": p, "n": k, "win": round(w / k * 100, 1), "avg": round(s / k * 100, 2),
                                 "stop": round(st / k * 100, 1), "tneg": round(to / k * 100, 1), "hit": round(ht / k * 100, 1), "days": round(hd / ht, 1) if ht else None}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
