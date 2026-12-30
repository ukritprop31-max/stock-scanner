# -*- coding: utf-8 -*-
"""
Backtest รอบ 36: แผนผู้ใช้ — ไม้แรก 20,000 · ถัวเพิ่ม 20,000 ที่ −5%, −10%, −15% จากราคาไม้แรก · ขายทั้งหมดที่ +20% จากทุนเฉลี่ย · ไม่มีจุดตัดขาดทุน
เทียบ: ไม่ถัว (20,000 ไม้เดียว เป้า +20%) · ถือสูงสุด 60 / 120 / 250 วันทำการ (ครบแล้วปิดตามราคา)
ชุด: 🏆 W, 💥 Q, 🔥 S, ⭐ B · บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS
from backtest19 import conds

UNIT = 20000
TGT = 0.20
LADDER = [0.05, 0.10, 0.15]
HOR = [60, 120, 250]


def sim(j, px, o, h, l, c, hor, ladder, lim_day):
    n = len(c)
    end = j + hor
    if end > n:
        return None
    units = [(px, UNIT)]
    lv = list(ladder)
    maxdd = 0.0
    for k in range(j, end):
        # ถัว (ราคาลงถึงระดับ) — วันซื้อไม่นับเป้า
        bought = False
        while lv and l[k] <= px * (1 - lv[0]):
            p2 = min(o[k], px * (1 - lv[0])) if k > j else px * (1 - lv[0])
            units.append((p2, UNIT)); lv.pop(0); bought = True
        cost = sum(u for _, u in units); sh = sum(u / p for p, u in units); avg = cost / sh
        maxdd = min(maxdd, sh * l[k] - cost)
        if bought or (lim_day and k == j):
            continue
        tgt = avg * (1 + TGT)
        if k > j and o[k] >= tgt:
            return True, sh * o[k] - cost, k - j + 1, len(units) - 1, maxdd, cost
        if h[k] >= tgt:
            return True, sh * tgt - cost, k - j + 1, len(units) - 1, maxdd, cost
    cost = sum(u for _, u in units); sh = sum(u / p for p, u in units)
    return False, sh * c[end - 1] - cost, hor, len(units) - 1, maxdd, cost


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
            ind = C.indicators(df); X = conds(df); sd = X["SD"].values
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            hi250 = df["High"].rolling(250).max().values
            rsima = ind["rsima"].values
            sig = []
            for i in range(260, n - 1):
                if rsima[i] > 70 and sd[i] and 3 <= ap[i] <= 5:
                    sig.append(("W", i, i + 1, o[i + 1], False))
                if rsima[i] > 60 and 3 <= ap[i] <= 5 and sqz[i]:
                    sig.append(("S", i, i + 1, o[i + 1], False))
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d)
                if i < 260:
                    continue
                f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= cb), None)
                if f is None:
                    continue
                if sd[i]:
                    sig.append(("B", i, f, min(o[f], cb), True))
                if sqz[max(0, i - 10):i].any() and h[i] >= hi250[i]:
                    sig.append(("Q", i, f, min(o[f], cb), True))
            rg = region(t)
            busy = {}
            for name, i, j, px, lim in sig:
                if j <= busy.get(name, -1):                     # ต่อหุ้นไม่ซ้อนไม้ภายใน 10 วัน (ลดการนับซ้ำ)
                    continue
                busy[name] = j + 10
                if not px > 0:
                    continue
                for hor in HOR:
                    for vn, lad in (("ถัว 3 ขั้น", LADDER), ("ไม่ถัว", [])):
                        r = sim(j, px, o, h, l, c, hor, lad, lim)
                        if r is None:
                            continue
                        for g in ("ทั้งหมด", rg):
                            acc.setdefault((name, hor, vn, g), []).append(r)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, hor, vn, g), lst in sorted(acc.items()):
        A = lst
        win = np.array([x[0] for x in A]); pl = np.array([x[1] for x in A]); days = np.array([x[2] for x in A])
        adds = np.array([x[3] for x in A]); dd = np.array([x[4] for x in A])
        print("S|" + json.dumps({"set": name, "hor": hor, "v": vn, "reg": g, "n": len(A),
                                 "hit": round(win.mean() * 100, 1), "profit_any": round((pl > 0).mean() * 100, 1),
                                 "loss_end": round(((~win) & (pl < 0)).mean() * 100, 1), "avg_pl": round(float(pl.mean())),
                                 "days_hit": round(float(days[win].mean()), 0) if win.any() else None,
                                 "adds3": round((adds == 3).mean() * 100, 1), "adds_any": round((adds > 0).mean() * 100, 1),
                                 "worst_end": round(float(pl.min())), "dd_med": round(float(np.median(dd))), "dd_p10": round(float(np.percentile(dd, 10)))},
                                ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
