# -*- coding: utf-8 -*-
"""
Backtest รอบ 3: เบรกเอาต์ (K2) แล้ว "รอจังหวะรายชั่วโมง" ค่อยเข้า ดีกว่าเข้าทันทีไหม
สัญญาณวัน K2 = ปิดทะลุ High 20 วัน + วอลุ่ม >1.5x เฉลี่ย 20 วัน + สัปดาห์ขาขึ้น (MACD>Signal, RSI 50-70) + ATR ≥2.5%
ทุกแบบจำลองบนแท่งชั่วโมงเหมือนกัน (เป้า +10%, ตัดขาดทุน 7%/10%, ถือไม่เกิน 400 แท่งชม. ≈ 60 วัน)
วิธีเข้า:
  D    เข้าราคาเปิดแท่งชั่วโมงแรกของวันถัดไป (เข้าทันที = ตัวเทียบ)
  X3   รอ MACD ชม. ตัดขึ้น + ยังชัน ภายใน 3 วัน แล้วเข้าแท่งถัดไป
  X5   เหมือน X3 แต่รอได้ 5 วัน
  X3R  X3 + RSI ชม. 50-70
  XD5  รอราคาย่อกลับมาแตะราคาปิดวันเบรก แล้ว MACD ชม. ตัดขึ้น ภายใน 5 วัน
  L0   ตั้งรับที่ราคาปิดวันเบรก ภายใน 5 วัน
  L2   ตั้งรับต่ำกว่าราคาปิดวันเบรก 2% ภายใน 5 วัน
สัญญาณที่ "ไม่ได้เข้า" จะดูด้วยว่า ถ้าเข้าแบบ D ผลเป็นยังไง (ตัวกรองตัดตัวดีหรือตัวแย่ทิ้ง)
ผลพิมพ์ใน log บรรทัดขึ้นต้น "BT3|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import weekly_features, region, MARKETS, HOURLY_MKTS
from backtest2 import atr_pct

TARGET = 0.10
STOPS = [0.07, 0.10]
MAX_H = 400
SPLIT = pd.Timestamp("2025-12-16")


def k2_days(df):
    ind = C.indicators(df)
    c, v = df["Close"], df["Volume"]
    w = weekly_features(df)
    w_up = w["w_macd_up"] & w["w_rsi"].between(50, 70)
    brk = (c > df["High"].shift(1).rolling(20).max()) & (v > 1.5 * v.rolling(20).mean())
    sig = (brk & w_up & (atr_pct(df) >= 2.5) & ind["ema200"].notna()).fillna(False)
    return [(d, float(c.loc[d])) for d in df.index[sig.values]]


def run_trade(e, px, o, h, l, c, sl, limit_entry=False):
    """เข้าแท่ง e ที่ราคา px. คืน (ผลตอบแทน, แท่งที่ถือ, W/L/T, แท่งที่ออก) หรือ None ถ้าข้อมูลไม่พอ"""
    n = len(c)
    tgt, stp = px * (1 + TARGET), px * (1 - sl)
    last = min(n - 1, e + MAX_H)
    for j in range(e, last + 1):
        if l[j] <= stp:
            return ((min(o[j], stp) if j > e else stp) / px - 1, j - e + 1, "L", j)
        if h[j] >= tgt and not (limit_entry and j == e):
            return ((max(o[j], tgt) if j > e else tgt) / px - 1, j - e + 1, "W", j)
    if last - e < MAX_H:
        return None
    return (c[last] / px - 1, last - e + 1, "T", last)


def entries(sig_day, close_brk, hdates, day_list, o, l, m, s, r, rising):
    """หาแท่งเข้า (e, ราคา, limit?) ของแต่ละวิธี จากวันสัญญาณ"""
    start = np.searchsorted(hdates, sig_day, side="right")   # แท่งแรกของวันถัดไป
    if start >= len(o):
        return {}
    di = np.searchsorted(day_list, sig_day, side="right")
    out = {"D": (start, o[start], False)}

    def end_of(nd):
        k = di + nd
        return len(o) if k >= len(day_list) else np.searchsorted(hdates, day_list[k], side="left")

    e3, e5 = end_of(3), end_of(5)
    cross = lambda j: m[j] > s[j] and m[j - 1] <= s[j - 1] and rising[j]
    touched = False
    for j in range(max(start, 1), e5):
        if j + 1 >= len(o):
            break
        if l[j] <= close_brk:
            touched = True
        if not np.isfinite(m[j]) or not np.isfinite(m[j - 1]):
            continue
        if cross(j):
            if j < e3:
                out.setdefault("X3", (j + 1, o[j + 1], False))
                if 50 <= r[j] <= 70:
                    out.setdefault("X3R", (j + 1, o[j + 1], False))
            out.setdefault("X5", (j + 1, o[j + 1], False))
            if touched:
                out.setdefault("XD5", (j + 1, o[j + 1], False))
    for name, lim in (("L0", close_brk), ("L2", close_brk * 0.98)):
        for j in range(start, e5):
            if l[j] <= lim:
                out[name] = (j, min(o[j], lim), True)
                break
    return out


METHODS = ["D", "X3", "X5", "X3R", "XD5", "L0", "L2"]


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
    sigs = {}
    for t, df in daily.items():
        if len(df) < 300:
            continue
        try:
            sigs[t] = k2_days(df)
        except Exception as e:
            print("ข้าม", t, e)
    print(f"รายวัน {len(daily)} ตัว, มีสัญญาณ K2 {sum(len(v) for v in sigs.values())} ครั้ง ({time.time() - t0:.0f}s)")
    hourly = C.download_hourly([t for t in sigs if sigs[t]], period="730d")
    print(f"รายชั่วโมง {len(hourly)} ตัว ({time.time() - t0:.0f}s)")
    acc = {}      # (method, stop, reg, per) -> list of trade tuples
    miss = {}     # (method, stop, reg) -> {"in": [D results], "out": [D results]}
    for t, hdf in hourly.items():
        if len(hdf) < 200:
            continue
        hi = C.indicators(hdf)
        m, s, r = hi["macd"].values, hi["msig"].values, hi["rsi"].values
        rising = (hi["macd"] > hi["macd"].shift(3)).values
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        hdates = hdf.index.tz_convert(None).normalize().values
        day_list = np.unique(hdates)
        first_day = day_list[0] + np.timedelta64(30, "D")    # ให้ MACD ชม. อุ่นเครื่องก่อน
        rg = region(t)
        for sl in STOPS:
            busy = {k: -1 for k in METHODS}
            for d, cb in sigs[t]:
                d64 = np.datetime64(pd.Timestamp(d).normalize())
                if d64 < first_day:
                    continue
                ent = entries(d64, cb, hdates, day_list, o, l, m, s, r, rising)
                if "D" not in ent:
                    continue
                per = "สร้างกฎ(ปีแรก)" if pd.Timestamp(d) < SPLIT else "ทดสอบจริง(ปีหลัง)"
                base = run_trade(ent["D"][0], ent["D"][1], o, h, l, c, sl)
                for meth in METHODS:
                    if ent["D"][0] <= busy[meth]:
                        continue                         # ยังถือตัวเดิมอยู่
                    got = ent.get(meth)
                    res = run_trade(got[0], got[1], o, h, l, c, sl, got[2]) if got else None
                    if got and res is None:
                        continue
                    if res:
                        busy[meth] = res[3]
                        for g in ("ทั้งหมด", rg):
                            for p in ("รวม", per):
                                acc.setdefault((meth, sl, g, p), []).append(res)
                    if base:
                        for g in ("ทั้งหมด", rg):
                            miss.setdefault((meth, sl, g), {"in": [], "out": []})["in" if res else "out"].append(base)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")

    def sm(tr):
        a = np.array([x[0] for x in tr]); o_ = np.array([x[2] for x in tr]); b = np.array([x[1] for x in tr])
        return {"n": len(tr), "win": round(float((o_ == "W").mean() * 100), 1), "avg": round(float(a.mean() * 100), 2),
                "med_win_bars": int(np.median(b[o_ == "W"])) if (o_ == "W").any() else None}

    for (meth, sl, g, p), tr in sorted(acc.items()):
        mm = miss.get((meth, sl, g), {"in": [], "out": []})
        extra = {}
        if p == "รวม":
            tot = len(mm["in"]) + len(mm["out"])
            extra = {"fill": round(len(mm["in"]) / tot * 100, 1) if tot else None,
                     "D_if_taken": sm(mm["in"])["avg"] if mm["in"] else None,
                     "D_if_skipped": sm(mm["out"])["avg"] if mm["out"] else None,
                     "D_skip_win": sm(mm["out"])["win"] if mm["out"] else None}
        print("BT3|" + json.dumps({"m": meth, "stop": sl, "reg": g, "per": p, **sm(tr), **extra}, ensure_ascii=False))


if __name__ == "__main__":
    main()
