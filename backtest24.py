# -*- coding: utf-8 -*-
"""
Backtest รอบ 24: เป้า +5% กับจุดตัดแบบต่างๆ (−3/−5/−7/−10/−15/−20%) สำหรับชุดชนะบ่อย (ข้อมูลรายวัน 10 ปี)
ชุด: ALL, R70+SD+ATR3–5%, R70+SQZ · ชนะ = แตะเป้าก่อนจุดตัด หรือครบ 60 วันแล้วปิดบวก
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS
from backtest19 import conds
from backtest22 import outcomes_gen

STOPS = [0.03, 0.05, 0.07, 0.10, 0.15, 0.20]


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
            c = df["Close"]; pc = c.shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = a14 / c * 100
            sqz = (a14 / tr.rolling(50).mean()) < 0.8
            sets = {"ALL": np.ones(len(c), bool),
                    "R70+SD+A3-5": (X["R70"] & X["SD"] & ap.between(3, 5)).to_numpy(dtype=bool, copy=True),
                    "R70+SQZ": (X["R70"] & sqz).fillna(False).to_numpy(dtype=bool, copy=True)}
            for v in sets.values():
                v[:260] = False
            rg = region(t)
            for sl in STOPS:
                r, w = outcomes_gen(df, np.full(len(c), 0.05), np.full(len(c), sl))
                w = w | ((~w) & (r > 0) & (r < 0.05) & (r > -sl))
                ok = ~np.isnan(r)
                for name, mk in sets.items():
                    m = mk & ok
                    for g in ("ทั้งหมด", rg):
                        a = acc.setdefault((name, sl, g), [0, 0, 0.0])
                        a[0] += int(m.sum()); a[1] += int(w[m].sum()); a[2] += float(r[m].sum())
        except Exception as e:
            print("ข้าม", t, e)
    for (name, sl, g), (n, wn, rs) in sorted(acc.items()):
        if n:
            print("S|" + json.dumps({"c": name, "stop": sl, "reg": g, "n": n, "win": round(wn / n * 100, 1), "avg": round(rs / n * 100, 2)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
