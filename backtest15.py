# -*- coding: utf-8 -*-
"""
Backtest รอบ 15: ถือจน "ราคาปิดแท่ง 1 ชม. หลุดเส้น EMA800" แล้วขาย เทียบกับขายที่เป้า +10%
สัญญาณเข้า: เบรกเอาต์ K2 + ตั้งซื้อที่ราคาปิดวันเบรก (ภายใน 5 วัน) และตอนเข้าราคาต้องอยู่เหนือเส้นนั้น
เส้น 800 ทดสอบ 2 แบบ:
  H800  EMA800 ของกราฟ 1 ชม. (800 แท่งชั่วโมง)
  D800  EMA800 รายวัน (ค่าของวันก่อนหน้า) วางบนกราฟ 1 ชม.
แบบขาย:
  BASE      เป้า +10% ตัด −10% (≤400 แท่ง) — ตัวเทียบ
  X         ขายเมื่อราคาปิด 1 ชม. ต่ำกว่าเส้น (ไม่มีเป้า, ถือไม่เกิน 1600 แท่ง ≈ 1 ปี)
  XS10      แบบ X + ตัดขาดทุน −10% จากราคาซื้อ
  T10X      ขาย 90% ที่ +10% ส่วนที่เหลือถือจนหลุดเส้น (ถ้ายังไม่ถึง +10% แล้วหลุดเส้น ขายหมด)
บรรทัด "BT15|"  (open = ยังถืออยู่ตอนข้อมูลหมด คิดที่ราคาล่าสุด)
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS
from backtest4 import entries

CAP = 1600


def exit_line(e, px, h, l, c, line, stop=None):
    n = len(c)
    last = min(n - 1, e + CAP)
    for j in range(e, last + 1):
        if stop is not None and l[j] <= px * (1 - stop):
            return px * (1 - stop) / px - 1, j - e + 1, False
        if np.isfinite(line[j]) and c[j] < line[j]:
            return c[j] / px - 1, j - e + 1, False
    return c[last] / px - 1, last - e + 1, last == n - 1


def t10x(e, px, h, l, c, line):
    n = len(c)
    last = min(n - 1, e + CAP)
    for j in range(e, last + 1):
        if h[j] >= px * 1.10:
            r2, b2, op = exit_line(j, px, h, l, c, line)
            return 0.9 * 0.10 + 0.1 * r2, (j - e) + b2, op
        if np.isfinite(line[j]) and c[j] < line[j]:
            return c[j] / px - 1, j - e + 1, False
    return c[last] / px - 1, last - e + 1, last == n - 1


def main():
    t0 = time.time()
    markets = {}
    for key in MARKETS:
        try:
            for t in C.get_universe(key):
                markets.setdefault(t, set()).add(key)
        except Exception as e:
            print(key, e)
    hts = [t for t, ks in markets.items() if ks & HOURLY_MKTS and not t.startswith("^")]
    daily = C.download_prices(hts)
    sigs = {t: B3.k2_days(df) for t, df in daily.items() if len(df) >= 300}
    hourly = C.download_hourly([t for t in sigs if sigs[t]], period="730d")
    print(f"รายชั่วโมง {len(hourly)} ตัว ({time.time() - t0:.0f}s)")
    B3.TARGET, B3.MAX_H = 0.10, 400
    acc = {}
    for t, hdf in hourly.items():
        if len(hdf) < 900:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        idx = hdf.index.tz_convert(None)
        hd = idx.normalize().values
        day_list = np.unique(hd)
        lines = {"H800": C.ema(hdf["Close"], 800).values.copy()}
        lines["H800"][:800] = np.nan
        dfd = daily[t]
        e8 = C.ema(dfd["Close"], 800)
        e8.iloc[: min(800, len(e8))] = np.nan
        e8 = e8.shift(1); e8.index = e8.index.normalize()
        lines["D800"] = e8.reindex(pd.DatetimeIndex(hd), method="ffill").values
        rg = region(t)
        busy = {}
        for d, cb in sigs[t]:
            d64 = np.datetime64(pd.Timestamp(d).normalize())
            got = entries(d64, cb, hd, day_list, o, l, c).get("L0")
            if not got or got[0] < 1:
                continue
            e, px = got[0], got[1]
            per = "ก่อน ธ.ค.68" if pd.Timestamp(d) < B3.SPLIT else "ปีล่าสุด"
            for ln, line in lines.items():
                if not np.isfinite(line[e - 1]) or c[e - 1] <= line[e - 1]:
                    continue                      # ตอนเข้า ราคาต้องยืนเหนือเส้น
                res = {}
                b = B3.run_trade(e, px, o, h, l, c, 0.10, True)
                if b is not None:
                    res["BASE"] = (b[0], b[1], False)
                res["X"] = exit_line(e, px, h, l, c, line)
                res["XS10"] = exit_line(e, px, h, l, c, line, 0.10)
                res["T10X"] = t10x(e, px, h, l, c, line)
                for m, r in res.items():
                    k = (ln, m)
                    if e <= busy.get(k, -1):
                        continue
                    busy[k] = e + r[1]
                    for g in ("ทั้งหมด", rg):
                        for p in ("รวม", per):
                            acc.setdefault((ln, m, g, p), []).append(r)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for (ln, m, g, p), tr in sorted(acc.items()):
        a = np.array([x[0] for x in tr]); b = np.array([x[1] for x in tr]); op = np.array([x[2] for x in tr])
        print("BT15|" + json.dumps({"line": ln, "m": m, "reg": g, "per": p, "n": len(tr),
                                    "win": round(float((a > 0).mean() * 100), 1), "avg": round(float(a.mean() * 100), 2),
                                    "med": round(float(np.median(a) * 100), 2), "p10": round(float(np.percentile(a, 10) * 100), 1),
                                    "p90": round(float(np.percentile(a, 90) * 100), 1), "bars": round(float(b.mean())),
                                    "per100": round(float(a.mean() / b.mean() * 100 * 100), 2), "open": round(float(op.mean() * 100), 1)},
                                   ensure_ascii=False))


if __name__ == "__main__":
    main()
