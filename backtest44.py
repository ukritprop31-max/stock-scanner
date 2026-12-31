# -*- coding: utf-8 -*-
"""
Backtest รอบ 44: ชอตรายวันแบบ EMA เรียงถึง EMA200 (12>26>50>100>200) แทนถึง EMA800 — ชุด 🏆 และ ⭐
SD6 = RSI>50 + EMA 12>26>50>100>200>800 + MACD & Signal > 0 (แบบเดิม)
SD5 = RSI>50 + EMA 12>26>50>100>200 + MACD & Signal > 0 (ใหม่ ใช้ได้ตั้งแต่มีข้อมูลราว 1 ปี)
🏆 W: RSI-MA>70 + SD + ATR 3–5% · เปิดวันถัดไป · +5/−15 · ⭐ B: เบรกเอาต์ + SD · ตั้งซื้อปิดวันเบรก · +10/−10
รวมหุ้น IPO · บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS
from backtest34 import EXTRA


def trade(j, px, o, h, l, c, up, dn, lim):
    n = len(c)
    if j + 60 > n:
        return None
    stop, tgt = px * (1 - dn), px * (1 + up)
    for k in range(j, j + 60):
        if k > j and o[k] <= stop:
            return o[k] / px - 1
        if l[k] <= stop:
            return -dn
        if lim and k == j:
            continue
        if k > j and o[k] >= tgt:
            return o[k] / px - 1
        if h[k] >= tgt:
            return up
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
    for t in EXTRA:
        markets.setdefault(t, set()).add("extra")
    data = C.download_prices([t for t in markets if not t.startswith("^")])
    acc = {}
    for t, df in data.items():
        if len(df) < 260:
            continue
        try:
            ind = C.indicators(df)
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            E = {k: ind[f"ema{k}"].values for k in (12, 26, 50, 100, 200, 800)}
            rsi, m, s = ind["rsi"].values, ind["macd"].values, ind["msig"].values
            base = (rsi > 50) & (m > 0) & (s > 0)
            rib5 = (E[12] > E[26]) & (E[26] > E[50]) & (E[50] > E[100]) & (E[100] > E[200])
            idx = np.arange(n)
            rib5 &= idx >= 220                                   # EMA200 เริ่มนิ่ง
            sd5 = base & rib5
            sd6 = sd5 & (E[200] > E[800]) & (idx >= 800)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            ap = (tr.rolling(14).mean() / df["Close"] * 100).values
            rsima = ind["rsima"].values
            rg = region(t)
            young = idx < 800
            for i in range(220, n - 1):
                if rsima[i] > 70 and 3 <= ap[i] <= 5:
                    per = "59-64" if df.index[i] < pd.Timestamp("2022-01-01") else "65-69"
                    for vn, sd in (("SD6 (EMA800)", sd6), ("SD5 (EMA200)", sd5)):
                        if sd[i]:
                            r = trade(i + 1, o[i + 1], o, h, l, c, 0.05, 0.15, False)
                            if r is None:
                                continue
                            for g in ("ทั้งหมด", rg):
                                for p in ("รวม", per):
                                    acc.setdefault(("W", vn, g, p), []).append(r)
                            if vn.startswith("SD5") and young[i]:
                                acc.setdefault(("W", "SD5 เฉพาะหุ้นอายุ<800วัน", rg, "รวม"), []).append(r)
            busy = -1
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d)
                if i < 220 or i <= busy:
                    continue
                f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= cb), None)
                if f is None:
                    continue
                busy = i + 5
                per = "59-64" if df.index[i] < pd.Timestamp("2022-01-01") else "65-69"
                for vn, sd in (("SD6 (EMA800)", sd6), ("SD5 (EMA200)", sd5)):
                    if sd[i]:
                        r = trade(f, min(o[f], cb), o, h, l, c, 0.10, 0.10, True)
                        if r is None:
                            continue
                        for g in ("ทั้งหมด", rg):
                            for p in ("รวม", per):
                                acc.setdefault(("B", vn, g, p), []).append(r)
                        if vn.startswith("SD5") and young[i]:
                            acc.setdefault(("B", "SD5 เฉพาะหุ้นอายุ<800วัน", rg, "รวม"), []).append(r)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, vn, g, p), lst in sorted(acc.items()):
        r = np.array(lst) * 100
        print("S|" + json.dumps({"set": name, "v": vn, "reg": g, "per": p, "n": len(r), "win": round(float((r > 0).mean() * 100), 1),
                                 "avg": round(float(r.mean()), 2)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
