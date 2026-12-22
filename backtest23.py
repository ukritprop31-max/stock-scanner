# -*- coding: utf-8 -*-
"""
Backtest รอบ 23: มีชุดไหนชนะ 80% ขึ้นไปไหม — ค้นทุกชุด 1–3 เงื่อนไข (ข้อมูลรายวัน 10 ปี) และเทียบรูปแบบเป้า/จุดตัด
เป้า/ตัด: T10S10 (+10/−10), T5S10 (+5/−10), T10S20 (+10/−20), T5S15 (+5/−15), T3S10 (+3/−10) ภายใน 60 วัน
ชนะ = แตะเป้าก่อนจุดตัด (หมดเวลา = นับตามว่าปิดบวกไหม)
บรรทัด "TOP|" ชุดที่ดีที่สุดต่อรูปแบบเป้า, "BASE|" ตัวเทียบ
"""
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS
from backtest19 import conds
from backtest22 import outcomes_gen

EXITS = {"T10S10": (0.10, 0.10), "T5S10": (0.05, 0.10), "T10S20": (0.10, 0.20), "T5S15": (0.05, 0.15), "T3S10": (0.03, 0.10)}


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
    CN = None
    parts = []
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            X = conds(df)
            c = df["Close"]; pc = c.shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = a14 / c * 100
            e20 = C.ema(c, 20)
            X["A3-5"] = ap.between(3, 5); X["A4+"] = ap >= 4
            X["PB"] = (c - e20).abs() <= a14
            X["SQZ"] = (a14 / tr.rolling(50).mean()) < 0.8
            X["EXT"] = c > e20 + 3 * a14
            X["NOTEXT"] = ~(c > e20 + 2 * a14)
            X = X.drop(columns=["SHD", "SLW"])
            CN = list(X.columns)
            cond = X.fillna(False).to_numpy(dtype=bool, copy=True); cond[:260] = False
            outs = {}
            for k, (u, d) in EXITS.items():
                r, w = outcomes_gen(df, np.full(len(c), u), np.full(len(c), d))
                outs[k] = (r, w | ((~w) & (r > 0) & (r < u) & (r > -d)))   # หมดเวลาแต่ปิดบวก = ชนะ
        except Exception as e:
            print("ข้าม", t, e); continue
        ok = ~np.isnan(outs["T10S10"][0])
        for k in EXITS:
            ok &= ~np.isnan(outs[k][0])
        parts.append((cond[ok], {k: (v[0][ok], v[1][ok]) for k, v in outs.items()},
                      np.full(ok.sum(), {"สหรัฐฯ": 0, "ไทย": 1}.get(region(t), 2), np.int8),
                      (df.index[ok] >= "2022-01-01").astype(np.int8)))
    M = np.vstack([p[0] for p in parts]); G = np.concatenate([p[2] for p in parts]); P = np.concatenate([p[3] for p in parts])
    O = {k: (np.concatenate([p[1][k][0] for p in parts]), np.concatenate([p[1][k][1] for p in parts])) for k in EXITS}
    print(f"วันทั้งหมด {len(G):,} เงื่อนไข {CN} ({time.time() - t0:.0f}s)")
    for k, (R, W) in O.items():
        for gn, gm in (("ทั้งหมด", None), ("สหรัฐฯ", 0)):
            mm = np.ones(len(G), bool) if gm is None else G == gm
            print("BASE|" + json.dumps({"ex": k, "reg": gn, "win": round(float(W[mm].mean() * 100), 1), "avg": round(float(R[mm].mean() * 100), 2)}, ensure_ascii=False))
    idx = range(len(CN))
    combos = [(i,) for i in idx] + list(combinations(idx, 2)) + list(combinations(idx, 3))
    for gn, gm in (("ทั้งหมด", None), ("สหรัฐฯ", 0)):
        base = np.ones(len(G), bool) if gm is None else G == gm
        res = {k: [] for k in EXITS}
        for cb in combos:
            mk = base.copy()
            for i in cb:
                mk &= M[:, i]
            n = int(mk.sum())
            if n < 1000:
                continue
            b, t_ = mk & (P == 0), mk & (P == 1)
            if b.sum() < 300 or t_.sum() < 300:
                continue
            for k, (R, W) in O.items():
                wb, wt = W[b].mean() * 100, W[t_].mean() * 100
                res[k].append((min(wb, wt), "+".join(CN[i] for i in cb), n, round(float(W[mk].mean() * 100), 1),
                               round(float(R[mk].mean() * 100), 2), round(float(wb), 1), round(float(wt), 1)))
        for k in EXITS:
            for row in sorted(res[k], reverse=True)[:8]:
                print("TOP|" + json.dumps({"ex": k, "reg": gn, "c": row[1], "n": row[2], "win": row[3], "avg": row[4],
                                           "win_b": row[5], "win_t": row[6]}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
