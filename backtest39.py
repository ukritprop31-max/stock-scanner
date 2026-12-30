# -*- coding: utf-8 -*-
"""
Backtest รอบ 39b: ชุด 💥 บีบก่อนเบรก (ตั้งซื้อปิดวันเบรก ภายใน 5 วัน) — เดิม 🔥 บีบตัว — หลังสัญญาณ หุ้นขึ้นไปสูงสุดเท่าไหร่ภายใน 1 / 2 / 3 ปี (ซื้อราคาเปิดวันถัดไป)
นับ % ที่แตะ +100 / +200 / +300 / +500% · ค่ากลาง · ราคาตอนครบกำหนด · ตัวที่วิ่งแรงสุด
บรรทัด "S|" "T|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS

HOR = {"1ปี": 250, "2ปี": 500, "3ปี": 750}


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
    acc, top = {}, []
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            ind = C.indicators(df)
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            hi250 = df["High"].rolling(250).max().values
            rg = region(t)
            busy = -1
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d)
                if i < 260 or i <= busy or not (sqz[max(0, i - 10):i].any() and h[i] >= hi250[i]):
                    continue
                f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= cb), None)
                if f is None:
                    continue
                busy = i + 10
                j = f; px = min(o[f], cb)
                for hn, hz in HOR.items():
                    if j + hz > n:
                        continue
                    mx = h[j:j + hz].max() / px - 1
                    mn = l[j:j + hz].min() / px - 1
                    end = c[j + hz - 1] / px - 1
                    acc.setdefault((hn, rg), []).append((mx, end, mn))
                    if hn == "3ปี":
                        top.append((round(mx * 100), t, str(df.index[i].date()), round(end * 100), rg))
        except Exception as e:
            print("ข้าม", t, e)
    for (hn, g), lst in sorted(acc.items()):
        A = np.array(lst) * 100
        mx, end, mn = A[:, 0], A[:, 1], A[:, 2]
        print("S|" + json.dumps({"hor": hn, "reg": g, "n": len(A),
                                 "max_med": round(float(np.median(mx))), "max_p75": round(float(np.percentile(mx, 75))), "max_p90": round(float(np.percentile(mx, 90))),
                                 "ge100": round(float((mx >= 100).mean() * 100), 1), "ge200": round(float((mx >= 200).mean() * 100), 1),
                                 "ge300": round(float((mx >= 300).mean() * 100), 1), "ge500": round(float((mx >= 500).mean() * 100), 1),
                                 "end_med": round(float(np.median(end))), "end_pos": round(float((end > 0).mean() * 100), 1),
                                 "end_ge100": round(float((end >= 100).mean() * 100), 1), "end_neg50": round(float((end <= -50).mean() * 100), 1),
                                 "dip_med": round(float(np.median(mn)))}, ensure_ascii=False))
    for x in sorted(top, reverse=True)[:15]:
        print("T|" + json.dumps(x, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
