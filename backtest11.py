# -*- coding: utf-8 -*-
"""
Backtest รอบ 11: ถือยาว 1 ปี — กรองรายวัน "MACD > 0 และ RSI-based MA ≥ 45" ช่วยไหม (ข้อมูลรายวัน 10 ปี, จุดเริ่มสิ้นเดือน)
เทียบกับกลุ่มเดียวกันที่ไม่กรอง และกลุ่มที่ไม่ผ่าน; ผลลัพธ์ +60% / −30% (ตาม backtest9) และ +10% / −20%
บรรทัด "BT11|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest9 as B9
from backtest import region, MARKETS


def outcome(df, up, dn, H=252):
    hv, lv, cv = df["High"].values, df["Low"].values, df["Close"].values
    n = len(cv)
    hit = np.full(n, np.nan); dd = np.full(n, np.nan)
    for i in range(n - H):
        p = cv[i]; hh = hv[i + 1:i + 1 + H]; ll = lv[i + 1:i + 1 + H]
        u = np.nonzero(hh >= p * up)[0]; d = np.nonzero(ll <= p * dn)[0]
        hit[i] = len(u) > 0; dd[i] = len(d) > 0 and (len(u) == 0 or d[0] < u[0])
    return hit, dd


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
    rows = []
    for t, df in data.items():
        if len(df) < 300:
            continue
        f = B9.features(t, df)                      # hit = +60%, dd = −30% ก่อน
        ind = C.indicators(df)
        f["macd0"] = (ind["macd"] > 0).values
        f["rsi"] = ind["rsi"].values
        f["hit10"], f["dd20"] = outcome(df, 1.10, 0.80)
        f["t"], f["reg"] = t, region(t)
        rows.append(f[f["n"] >= 260].groupby(f.index[f["n"] >= 260].to_period("M")).tail(1))
    A = pd.concat(rows)
    A["mon"] = A.index.to_period("M")
    A["momr"] = A.groupby(["reg", "mon"])["mom"].rank(pct=True)
    A["atrr"] = A.groupby(["reg", "mon"])["atr"].rank(pct=True)
    A = A[A["hit"].notna()]
    t1 = A["t1"].astype(bool)
    grp = {"ทุกหุ้น": pd.Series(True, index=A.index), "ขาขึ้น(EMA200)": t1,
           "แกว่งแรง+วิ่งแรง": t1 & (A["momr"] >= 0.8) & (A["atrr"] >= 0.8)}
    flt = {"ไม่กรอง": pd.Series(True, index=A.index),
           "MACD>0 & RSI-MA≥45": A["macd0"] & (A["rsima"] >= 45),
           "MACD>0 & RSI≥45": A["macd0"] & (A["rsi"] >= 45),
           "MACD>0 & RSI-MA 45-70": A["macd0"] & A["rsima"].between(45, 70),
           "ไม่ผ่าน (MACD<0 หรือ RSI-MA<45)": ~(A["macd0"] & (A["rsima"] >= 45))}
    for gn, gm in grp.items():
        for fn, fm in flt.items():
            for rg in ["ทั้งหมด", "สหรัฐฯ", "ไทย"]:
                x = A[gm & fm & ((A["reg"] == rg) if rg != "ทั้งหมด" else True)]
                if len(x) < 30:
                    continue
                print("BT11|" + json.dumps({"g": gn, "f": fn, "reg": rg, "n": len(x),
                    "hit60": round(x["hit"].mean() * 100, 1), "dd30": round(x["dd"].mean() * 100, 1),
                    "hit10": round(x["hit10"].mean() * 100, 1), "dd20": round(x["dd20"].mean() * 100, 1),
                    "med": round(x["ret"].median() * 100, 1), "avg": round(x["ret"].mean() * 100, 1),
                    "loss": round((x["ret"] < 0).mean() * 100, 1)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
