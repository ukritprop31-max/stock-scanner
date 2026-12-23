# -*- coding: utf-8 -*-
"""
Backtest รอบ 25: ระดับ RSI-MA ที่ดีที่สุดสำหรับชุดชนะบ่อย (ชอตรายวัน + ATR 3–5%) — ข้อมูลรายวัน 10 ปี
RSI-MA > 50 / 55 / 60 / 65 / 70 / 75 / 80 และช่วง 60–70, 70–80
วิธีขาย: +5%/−15%, +5%/−10%, +10%/−10% · ชนะ = แตะเป้าก่อนจุดตัด หรือครบ 60 วันแล้วปิดบวก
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

LEVELS = [("50", 50, 999), ("55", 55, 999), ("60", 60, 999), ("65", 65, 999), ("70", 70, 999), ("75", 75, 999), ("80", 80, 999),
          ("60-70", 60, 70), ("70-80", 70, 80)]
EXITS = {"+5/-15": (0.05, 0.15), "+5/-10": (0.05, 0.10), "+10/-10": (0.10, 0.10)}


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
            ind = C.indicators(df)
            c = df["Close"]; pc = c.shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            ap = tr.rolling(14).mean() / c * 100
            base = (X["SD"] & ap.between(3, 5)).fillna(False).to_numpy(dtype=bool, copy=True)
            base[:260] = False
            rm = ind["rsima"].values
            per = (df.index >= "2022-01-01")
            rg = region(t)
            outs = {}
            for k, (u, d) in EXITS.items():
                r, w = outcomes_gen(df, np.full(len(c), u), np.full(len(c), d))
                outs[k] = (r, w | ((~w) & (r > 0) & (r < u) & (r > -d)))
            for name, lo, hi in LEVELS:
                mk = base & (rm > lo) & (rm <= hi)
                for k, (r, w) in outs.items():
                    m = mk & ~np.isnan(r)
                    for g in ("ทั้งหมด", rg):
                        for p, pm in (("รวม", None), ("59-64", False), ("65-69", True)):
                            mm = m if pm is None else m & (per == pm)
                            a = acc.setdefault((name, k, g, p), [0, 0, 0.0])
                            a[0] += int(mm.sum()); a[1] += int(w[mm].sum()); a[2] += float(r[mm].sum())
        except Exception as e:
            print("ข้าม", t, e)
    for (name, k, g, p), (n, wn, rs) in acc.items():
        if n:
            print("S|" + json.dumps({"lv": name, "ex": k, "reg": g, "per": p, "n": n, "win": round(wn / n * 100, 1), "avg": round(rs / n * 100, 2)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
