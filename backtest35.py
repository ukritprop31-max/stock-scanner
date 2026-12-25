# -*- coding: utf-8 -*-
"""
Backtest รอบ 35: ทั้ง 5 ชุด — ซื้อทีเดียว 100% vs แบ่ง 70% ตอนเข้า + 30% เมื่อย่อ −3% / −5% จากราคาไม้แรก
ทุนเท่ากัน · ไม้ 2 ไม่ได้ซื้อ = เงินสด · ชนะ = ปิดแล้วกำไรรวม > 0
AVG : เป้า/จุดตัด คิดจากทุนเฉลี่ย (เมื่อได้ไม้ 2)  · FIRST : เป้า/จุดตัด คิดจากราคาไม้แรกตลอด
วันซื้อไม้ 2: เช็กแค่จุดตัด (แบบระวัง) · ราคาเปิดกระโดดข้ามจุดตัด = ขาดทุนตามจริง · ถือไม่เกิน 60 วัน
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
from backtest34 import EXTRA

EX = {"W": (0.05, 0.15), "N": (0.05, 0.15), "Q": (0.10, 0.15), "S": (0.10, 0.10), "B": (0.10, 0.10)}
VARS = {"100%": None, "70/30 ย่อ3% AVG": (0.03, "AVG"), "70/30 ย่อ5% AVG": (0.05, "AVG"),
        "70/30 ย่อ3% FIRST": (0.03, "FIRST"), "70/30 ย่อ5% FIRST": (0.05, "FIRST")}
W1 = 0.7


def sim(j, px, o, h, l, c, up, dn, lim_day, var):
    n = len(c)
    end = min(n, j + 60)
    if end - j < 60:
        return None
    if var is None:
        stop, tgt = px * (1 - dn), px * (1 + up)
        for k in range(j, end):
            if k > j and o[k] <= stop:
                return o[k] / px - 1
            if l[k] <= stop:
                return -dn
            if lim_day and k == j:
                continue
            if k > j and o[k] >= tgt:
                return o[k] / px - 1
            if h[k] >= tgt:
                return up
        return c[end - 1] / px - 1
    d, mode = var
    lp = px * (1 - d)
    filled, p2, avg = False, None, px
    stop, tgt = px * (1 - dn), px * (1 + up)

    def pnl(x):
        return W1 * (x / px - 1) + ((1 - W1) * (x / p2 - 1) if filled else 0.0)

    for k in range(j, end):
        if not filled and k > j and l[k] <= lp:
            filled = True
            p2 = min(o[k], lp)
            if mode == "AVG":
                avg = W1 * px + (1 - W1) * p2
                stop, tgt = avg * (1 - dn), avg * (1 + up)
            if o[k] <= stop:
                return pnl(o[k])
            if l[k] <= stop:
                return pnl(stop)
            continue
        if k > j and o[k] <= stop:
            return pnl(o[k])
        if l[k] <= stop:
            return pnl(stop)
        if lim_day and k == j:
            continue
        if k > j and o[k] >= tgt:
            return pnl(o[k])
        if h[k] >= tgt:
            return pnl(tgt)
    return pnl(c[end - 1])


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
    for t in EXTRA:
        markets.setdefault(t, set()).add("extra")
    data = C.download_prices([t for t in markets if not t.startswith("^")])
    start = min(df.index[0] for df in data.values() if len(df))
    acc = {}
    for t, df in data.items():
        if len(df) < 120:
            continue
        try:
            ipo = df.index[0] > start + pd.Timedelta(days=45)
            ind = C.indicators(df)
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            rsima = ind["rsima"].values
            sig = []
            if ipo:
                e12, e26, e50 = (df["Close"].ewm(span=s, adjust=False).mean().values for s in (12, 26, 50))
                for i in range(50, min(n - 1, 800)):
                    if e12[i] > e26[i] > e50[i] and rsima[i] > 70 and 3 <= ap[i] <= 5:
                        sig.append(("N", i, i + 1, o[i + 1], False))
            if len(df) >= 400:
                X = conds(df); sd = X["SD"].values
                hi250 = df["High"].rolling(250).max().values
                for i in range(260, n - 1):
                    if rsima[i] > 70 and sd[i] and 3 <= ap[i] <= 5:
                        sig.append(("W", i, i + 1, o[i + 1], False))
                    if rsima[i] > 60 and 3 <= ap[i] <= 5 and sqz[i]:
                        sig.append(("S", i, i + 1, o[i + 1], False))
                for d, cb in B3.k2_days(df):
                    i = df.index.get_loc(d)
                    if i < 260:
                        continue
                    f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= cb), None)
                    if f is None:
                        continue
                    if sd[i]:
                        sig.append(("B", i, f, min(o[f], cb), True))
                    if sqz[max(0, i - 10):i].any() and h[i] >= hi250[i]:
                        sig.append(("Q", i, f, min(o[f], cb), True))
            rg = region(t)
            busy = {}
            for name, i, j, px, lim in sig:
                if name in ("B", "Q"):
                    if j <= busy.get(name, -1):
                        continue
                    busy[name] = j + 5
                if not px > 0:
                    continue
                up, dn = EX[name]
                per = "59-64" if df.index[i] < pd.Timestamp("2022-01-01") else "65-69"
                for vn, var in VARS.items():
                    r = sim(j, px, o, h, l, c, up, dn, lim, var)
                    if r is None:
                        continue
                    for g in ("ทั้งหมด", rg):
                        for p in ("รวม", per):
                            acc.setdefault((name, vn, g, p), []).append(r)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, vn, g, p), lst in sorted(acc.items()):
        r = np.array(lst) * 100
        print("S|" + json.dumps({"set": name, "v": vn, "reg": g, "per": p, "n": len(r), "win": round((r > 0).mean() * 100, 1),
                                 "avg": round(r.mean(), 2), "worst": round(r.min(), 1)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
