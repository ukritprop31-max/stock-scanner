# -*- coding: utf-8 -*-
"""
Backtest รอบ 28b (ไม้ 2 ที่ −15%): ชุด 🏆 ชนะบ่อย — ซื้อทีเดียว vs แบ่งซื้อ 2 ไม้ (ครึ่งแรกราคาเปิดวันถัดไป, ครึ่งหลังตั้งซื้อที่ −dip% จากราคาแรก)
ทุนเท่ากัน (2 ส่วน) · ผลตอบแทนคิดจากทุนทั้งหมด (ส่วนที่ไม่ได้ซื้อ = เงินสด 0%) · ภายใน 60 วัน
FULL   : ซื้อทั้งหมดที่ราคาแรก ขาย +5% ตัด −15%
HALF   : ซื้อครึ่งเดียว ไม่ซื้อเพิ่ม (+5%/−15%)
AVG_S1 : แบ่งซื้อ · ขายทั้งหมดเมื่อ +5% จากทุนเฉลี่ย · ตัดเมื่อราคาลง −15% จากราคาแรก
AVG_S2 : แบ่งซื้อ · ขายทั้งหมดเมื่อ +5% จากทุนเฉลี่ย · ตัดเมื่อ −15% จากทุนเฉลี่ย
SEP    : แบ่งซื้อ · แต่ละไม้แยกกัน +5%/−15% จากราคาซื้อของไม้นั้น
วันที่ราคาแตะจุดซื้อไม้ 2: ถือว่าซื้อได้ก่อน แล้วเช็กจุดตัดในวันเดียวกัน (ไม่นับเป้าในวันนั้น = แบบระวัง)
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS
from backtest19 import conds

UP, DN = 0.05, 0.15


def leg(px0, j0, j_end, o, h, l, c):
    """ไม้เดียว +5%/−15% เริ่มวัน j0 ราคา px0 (วันซื้อไม่นับเป้าถ้าเป็นไม้ตั้งซื้อ)"""
    for k in range(j0, j_end):
        if l[k] <= px0 * (1 - DN):
            return -DN, k
        if h[k] >= px0 * (1 + UP):
            return UP, k
    return c[j_end - 1] / px0 - 1, j_end - 1


def sim(j, px, dip, o, h, l, c, mode):
    end = j + 60
    lim = px * (1 - dip)
    if mode == "FULL":
        r, k = leg(px, j, end, o, h, l, c); return r, k - j + 1, False, r <= -DN + 1e-9
    if mode == "HALF":
        r, k = leg(px, j, end, o, h, l, c); return r / 2, k - j + 1, False, r <= -DN + 1e-9
    if mode == "SEP":
        r1, k1 = leg(px, j, end, o, h, l, c)
        r2, k2, f = 0.0, k1, False
        for k in range(j, k1 + 1):           # ไม้ 2 ตั้งซื้อได้ระหว่างที่ไม้ 1 ยังถืออยู่
            if l[k] <= lim:
                p2 = min(o[k], lim) if k > j else lim
                f = True
                # วันซื้อ: เช็กแค่จุดตัด
                if l[k] <= p2 * (1 - DN):
                    r2, k2 = -DN, k
                else:
                    r2, k2 = leg(p2, k + 1, end, o, h, l, c) if k + 1 < end else (c[k] / p2 - 1, k)
                break
        return (r1 + r2) / 2, max(k1, k2) - j + 1, f, r1 <= -DN + 1e-9
    # AVG_S1 / AVG_S2
    filled, p2 = False, None
    for k in range(j, end):
        if not filled:
            if l[k] <= lim:
                p2 = min(o[k], lim) if k > j else lim
                filled = True
                avg = (px + p2) / 2
                stop = px * (1 - DN) if mode == "AVG_S1" else px * 0.75 if mode == "AVG_S3" else avg * (1 - DN)
                if l[k] <= stop:
                    return ((stop / px - 1) + (stop / p2 - 1)) / 2, k - j + 1, True, True
                continue
            if l[k] <= px * (1 - DN):        # ไม่ถึงที่นี่ (จุดซื้อไม้ 2 สูงกว่าจุดตัด) แต่กันไว้
                return -DN / 2, k - j + 1, False, True
            if h[k] >= px * (1 + UP):
                return UP / 2, k - j + 1, False, False
        else:
            if l[k] <= stop:
                return ((stop / px - 1) + (stop / p2 - 1)) / 2, k - j + 1, True, True
            tgt = avg * (1 + UP)
            if h[k] >= tgt:
                return ((tgt / px - 1) + (tgt / p2 - 1)) / 2, k - j + 1, True, False
    last = c[end - 1]
    if filled:
        return ((last / px - 1) + (last / p2 - 1)) / 2, 60, True, False
    return (last / px - 1) / 2, 60, False, False


MODES = ["FULL", "HALF", "AVG_S2", "AVG_S3", "SEP"]
DIPS = [0.15, 0.10]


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
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            ap = (tr.rolling(14).mean() / df["Close"] * 100).values
            sd = X["SD"].values; r70 = X["R70"].values
            rg = region(t)
            for i in range(260, n - 61):
                if not (r70[i] and sd[i] and 3 <= ap[i] <= 5):
                    continue
                j = i + 1; px = o[j]
                if not px > 0:
                    continue
                per = "59-64" if df.index[i] < pd.Timestamp("2022-01-01") else "65-69"
                for dip in DIPS:
                    for m in MODES:
                        if m in ("FULL", "HALF") and dip != DIPS[0]:
                            continue
                        r, days, filled, stopped = sim(j, px, dip, o, h, l, c, m)
                        for g in ("ทั้งหมด", rg):
                            for p in ("รวม", per):
                                a = acc.setdefault((m, dip, g, p), [])
                                a.append((r, days, filled, stopped))
        except Exception as e:
            print("ข้าม", t, e)
    for (m, dip, g, p), lst in sorted(acc.items()):
        A = np.array(lst, dtype=float)
        r = A[:, 0] * 100
        print("S|" + json.dumps({"mode": m, "dip": dip, "reg": g, "per": p, "n": len(A),
                                 "win": round((r > 0).mean() * 100, 1), "avg": round(r.mean(), 2), "med": round(float(np.median(r)), 2),
                                 "worst": round(r.min(), 1), "p10": round(float(np.percentile(r, 10)), 2),
                                 "days": round(A[:, 1].mean(), 1), "fill": round(A[:, 2].mean() * 100, 1),
                                 "stop": round(A[:, 3].mean() * 100, 1),
                                 "perday": round(r.mean() / A[:, 1].mean(), 3)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
