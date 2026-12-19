# -*- coding: utf-8 -*-
"""
Backtest รอบ 16: เส้น EMA800 กรอบเวลาไหนใช้เป็นจุดขายดีสุด — 1 ชม. / 2 ชม. / 4 ชม. / รายวัน
ข้อมูลรายชั่วโมงย้อนได้แค่ ~2-3 ปี จึงแปลง EMA800 ของแต่ละกรอบเป็นจำนวน "วัน" ที่เท่ากัน แล้วทดสอบบนข้อมูลรายวัน 10 ปี
  สหรัฐฯ (7 แท่ง 1 ชม./วัน): 1 ชม.≈EMA114 วัน, 2 ชม.≈EMA200, 4 ชม.≈EMA400, รายวัน=EMA800
  ไทย (~5.5 แท่ง/วัน):       1 ชม.≈EMA145, 2 ชม.≈EMA267, 4 ชม.≈EMA400, รายวัน=EMA800
  อื่นๆ:                     1 ชม.≈EMA130, 2 ชม.≈EMA230, 4 ชม.≈EMA400, รายวัน=EMA800
สัญญาณเข้า: เบรกเอาต์ K2 + ตั้งซื้อที่ราคาปิดวันเบรก ภายใน 5 วัน, ตอนเข้าราคาต้องอยู่เหนือเส้น
ขาย: ราคาปิดรายวันต่ำกว่าเส้น (ถือไม่เกิน 500 วันทำการ) · ตัวเทียบ BASE = เป้า +10% ตัด −10% (≤60 วัน)
บรรทัด "BT16|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS

LEN = {"สหรัฐฯ": {"1h": 114, "2h": 200, "4h": 400, "D": 800},
       "ไทย": {"1h": 145, "2h": 267, "4h": 400, "D": 800},
       "อื่นๆ": {"1h": 130, "2h": 230, "4h": 400, "D": 800}}
CAP = 500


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
    print(f"รายวัน {len(data)} ตัว ({time.time() - t0:.0f}s)")
    acc = {}
    for t, df in data.items():
        if len(df) < 500:
            continue
        rg = region(t)
        o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
        n = len(c)
        lines = {}
        for tf, L in LEN[rg].items():
            e = C.ema(df["Close"], L).values.copy()
            e[:L] = np.nan
            lines[tf] = e
        busy = {}
        for d, cb in B3.k2_days(df):
            i = df.index.get_loc(d)
            j = next((k for k in range(i + 1, min(i + 6, n)) if l[k] <= cb), None)
            if j is None:
                continue
            px = min(o[j], cb)
            per = "2559-63" if d < pd.Timestamp("2021-01-01") else ("2564-65" if d < pd.Timestamp("2023-01-01") else "2566-69")
            res = {}
            # BASE: +10% / −10% ภายใน 60 วัน (วันเดียวกันโดนทั้งคู่ = ขาดทุน)
            r = None
            for k in range(j, min(n, j + 60)):
                if l[k] <= px * 0.9:
                    r = (-0.10, k - j + 1, k); break
                if h[k] >= px * 1.1 and k > j:
                    r = (0.10, k - j + 1, k); break
            if r is None and j + 60 < n:
                r = (c[j + 59] / px - 1, 60, j + 59)
            if r:
                res["BASE"] = (r[0], r[1], False)
            for tf, ln in lines.items():
                if not np.isfinite(ln[j - 1]) or c[j - 1] <= ln[j - 1]:
                    continue
                last = min(n - 1, j + CAP)
                out = None
                for k in range(j, last + 1):
                    if c[k] < ln[k]:
                        out = (c[k] / px - 1, k - j + 1, False); break
                if out is None:
                    out = (c[last] / px - 1, last - j + 1, last == n - 1)
                res[tf] = out
            for m, r in res.items():
                if j <= busy.get(m, -1):
                    continue
                busy[m] = j + r[1]
                for g in ("ทั้งหมด", rg):
                    for p in ("รวม", per):
                        acc.setdefault((m, g, p), []).append(r)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for (m, g, p), tr in sorted(acc.items()):
        a = np.array([x[0] for x in tr]); b = np.array([x[1] for x in tr]); op = np.array([x[2] for x in tr])
        print("BT16|" + json.dumps({"m": m, "reg": g, "per": p, "n": len(tr), "win": round(float((a > 0).mean() * 100), 1),
                                    "avg": round(float(a.mean() * 100), 2), "med": round(float(np.median(a) * 100), 2),
                                    "p10": round(float(np.percentile(a, 10) * 100), 1), "p90": round(float(np.percentile(a, 90) * 100), 1),
                                    "days": round(float(b.mean())), "per_yr": round(float(a.mean() / b.mean() * 252 * 100), 1),
                                    "open": round(float(op.mean() * 100), 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
