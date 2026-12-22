# -*- coding: utf-8 -*-
"""
Backtest รอบ 21: เงื่อนไข "MACD และ Signal > 0" (รายวัน) ช่วยจริงไหม (ข้อมูลรายวัน 10 ปี)
กติกาเดียวกับรอบ 19: ซื้อราคาเปิดวันถัดไป · ชนะ = แตะ +10% ก่อน −10% ภายใน 60 วัน
  ALL   ทุกวัน (ตัวเทียบ)          M0   MACD > 0            S0   Signal > 0
  MS0   MACD > 0 และ Signal > 0     MX   MACD > Signal (ไม่สนว่าบวก/ลบ)
  MS0X  MACD และ Signal > 0 และ MACD > Signal
  NEG   MACD < 0 และ Signal < 0 (ฝั่งตรงข้าม)
และจับคู่กับ BK (เบรกเอาต์), ATR ≥2.5%, R70 (RSI-MA > 70)
อายุแนวโน้ม: เมื่อ MS0 เป็นจริง MACD อยู่เหนือ 0 มาแล้วกี่วัน
บรรทัด "S|" "AGE|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS
from backtest19 import outcomes, conds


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
    rows, ages = [], []
    names = ["M0", "S0", "MS0", "MX", "MS0X", "NEG", "BK", "ATR", "R70"]
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            X = conds(df); ret, win = outcomes(df)
        except Exception as e:
            print("ข้าม", t, e); continue
        ind = C.indicators(df)
        m, s = ind["macd"], ind["msig"]
        Y = pd.DataFrame({"M0": m > 0, "S0": s > 0, "MS0": (m > 0) & (s > 0), "MX": m > s,
                          "MS0X": (m > 0) & (s > 0) & (m > s), "NEG": (m < 0) & (s < 0),
                          "BK": X["BK"], "ATR": X["ATR"], "R70": X["R70"]}).fillna(False).to_numpy(dtype=bool, copy=True)
        Y[:260] = False
        pos = m > 0
        run = pos.groupby((~pos).cumsum()).cumsum().values
        ok = ~np.isnan(ret)
        rows.append((Y[ok], ret[ok], win[ok], np.full(ok.sum(), {"สหรัฐฯ": 0, "ไทย": 1}.get(region(t), 2), np.int8),
                     (df.index[ok] >= "2022-01-01").astype(np.int8)))
        ages.append(run[(Y[:, 2]) & ok])
    M = np.vstack([r[0] for r in rows]); R = np.concatenate([r[1] for r in rows]); W = np.concatenate([r[2] for r in rows])
    G = np.concatenate([r[3] for r in rows]); P = np.concatenate([r[4] for r in rows])
    A = np.concatenate(ages)
    print("AGE|" + json.dumps({"median": float(np.median(A)), "p10": float(np.percentile(A, 10)), "p25": float(np.percentile(A, 25)),
                               "under5": round(float((A < 5).mean() * 100), 1), "over20": round(float((A > 20).mean() * 100), 1)}))

    def stat(mk):
        out = {}
        for gn, gm in (("ทั้งหมด", None), ("สหรัฐฯ", 0), ("ไทย", 1)):
            mm = mk if gm is None else mk & (G == gm)
            for pn, pm in (("รวม", None), ("สร้าง", 0), ("ทดสอบ", 1)):
                x = mm if pm is None else mm & (P == pm)
                k = int(x.sum())
                out[f"{gn}|{pn}"] = [k, round(float(W[x].mean() * 100), 1) if k else None, round(float(R[x].mean() * 100), 2) if k else None]
        return out
    ix = {n: i for i, n in enumerate(names)}
    combos = {"ALL": np.ones(len(R), bool)}
    for n in ["M0", "S0", "MS0", "MX", "MS0X", "NEG", "BK", "ATR", "R70"]:
        combos[n] = M[:, ix[n]]
    for base in ["BK", "ATR", "R70"]:
        for n in ["MS0", "MX", "MS0X", "NEG"]:
            combos[f"{base}+{n}"] = M[:, ix[base]] & M[:, ix[n]]
    combos["R70+ATR"] = M[:, ix["R70"]] & M[:, ix["ATR"]]
    for n in ["MS0", "MX", "MS0X", "NEG"]:
        combos[f"R70+ATR+{n}"] = combos["R70+ATR"] & M[:, ix[n]]
    for k, mk in combos.items():
        print("S|" + json.dumps({"c": k, **stat(mk)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
