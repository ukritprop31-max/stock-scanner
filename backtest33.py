# -*- coding: utf-8 -*-
"""
Backtest รอบ 33: 4 ชุดในเว็บ — เข้าแบบปกติ vs รอย่อ −5% (ตั้งซื้อค้างไว้ 5 หรือ 10 วันทำการ)
W (🏆) RSI-MA>70 + ชอตรายวัน + ATR 3–5% · ปกติ = เปิดวันถัดไป · +5%/−15%
Q (💥) เบรกเอาต์ + ATR บีบใน 10 วันก่อน + New High 52 สัปดาห์ · ปกติ = ตั้งซื้อปิดวันเบรก · +10%/−15%
S (🔥) RSI-MA>60 + ATR 3–5% + ATR บีบ · ปกติ = เปิดวันถัดไป · +10%/−10%
B (⭐) เบรกเอาต์ + ชอตรายวัน · ปกติ = ตั้งซื้อปิดวันเบรก · +10%/−10%
รอย่อ −5% = ตั้งซื้อที่ราคาอ้างอิง (ปิดวันสัญญาณ / ปิดวันเบรก) −5% · ผลตอบแทน "ต่อสัญญาณ" นับไม้ที่ไม่ได้ซื้อ = 0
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

EX = {"W": (0.05, 0.15), "Q": (0.10, 0.15), "S": (0.10, 0.10), "B": (0.10, 0.10)}
ENT = {"ปกติ": None, "ย่อ−5% ใน5วัน": (0.05, 5), "ย่อ−5% ใน10วัน": (0.05, 10), "ย่อ−3% ใน5วัน": (0.03, 5)}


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
            X = conds(df); ind = C.indicators(df)
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            hi250 = df["High"].rolling(250).max().values
            rsima = ind["rsima"].values; sd = X["SD"].values
            sig = []   # (ชุด, วันสัญญาณ, ราคาอ้างอิง, ปกติเป็นตั้งซื้อ?)
            for i in range(260, n - 1):
                if rsima[i] > 70 and sd[i] and 3 <= ap[i] <= 5:
                    sig.append(("W", i, c[i], False))
                if rsima[i] > 60 and 3 <= ap[i] <= 5 and sqz[i]:
                    sig.append(("S", i, c[i], False))
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d)
                if i < 260:
                    continue
                if sd[i]:
                    sig.append(("B", i, cb, True))
                if sqz[max(0, i - 10):i].any() and h[i] >= hi250[i]:
                    sig.append(("Q", i, cb, True))
            rg = region(t)
            busy = {}
            for name, i, ref, lim0 in sig:
                if name in ("B", "Q"):
                    if i <= busy.get(name, -1):
                        continue
                    busy[name] = i + 5
                per = "59-64" if df.index[i] < pd.Timestamp("2022-01-01") else "65-69"
                up, dn = EX[name]
                for en, ev in ENT.items():
                    if ev is None:
                        if lim0:
                            f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= ref), None)
                            if f is None:
                                r, filled = 0.0, False
                            else:
                                r = trade(f, min(o[f], ref), o, h, l, c, up, dn, True); filled = True
                        else:
                            r = trade(i + 1, o[i + 1], o, h, l, c, up, dn, False); filled = True
                    else:
                        dp, win = ev
                        lp = ref * (1 - dp)
                        f = next((k for k in range(i + 1, min(n, i + 1 + win)) if l[k] <= lp), None)
                        if f is None:
                            r, filled = 0.0, False
                        else:
                            r = trade(f, min(o[f], lp), o, h, l, c, up, dn, True); filled = True
                    if r is None:
                        continue
                    for g in ("ทั้งหมด", rg):
                        for p in ("รวม", per):
                            acc.setdefault((name, en, g, p), []).append((r, filled))
        except Exception as e:
            print("ข้าม", t, e)
    for (name, en, g, p), lst in sorted(acc.items()):
        A = np.array([x[0] for x in lst]) * 100; F = np.array([x[1] for x in lst])
        Af = A[F]
        print("S|" + json.dumps({"set": name, "ent": en, "reg": g, "per": p, "sig": len(A), "fill": round(F.mean() * 100, 1),
                                 "n": int(F.sum()), "win": round((Af > 0).mean() * 100, 1) if len(Af) else None,
                                 "avg": round(Af.mean(), 2) if len(Af) else None, "per_sig": round(A.mean(), 2)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
