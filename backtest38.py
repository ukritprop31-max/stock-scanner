# -*- coding: utf-8 -*-
"""
Backtest รอบ 38b: เป้า +100% · ถือ 1/2/3 ปี · ไม่ตัด / ตัด −25% / ตัด −35% — เดิม: เป้า +50% ทุกชุด (เข้าปกติ) · ถือ 1 ปี / 2 ปี · ไม่ตัด / ตัด −15% / ตัด −25% — เดิม: รอซื้อไม้เดียวที่ −15% จากราคาอ้างอิง (ปิดวันสัญญาณ / ปิดวันเบรก) ตั้งรอไว้ 20 หรือ 60 วันทำการ
หลังได้ของ: เป้า +10% / +20% จากราคาที่ซื้อ · ไม่มีจุดตัด (ถือสูงสุด 120 / 250 วัน) หรือ ตัด −10% จากราคาที่ซื้อ
เทียบ: ซื้อปกติ (ราคาเข้าตามชุด) แบบเดียวกัน · บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS
from backtest19 import conds

ENT = {"ปกติ": None}
EXIT = {"+100% ไม่ตัด 1ปี": (1.0, None, 250), "+100% ไม่ตัด 2ปี": (1.0, None, 500), "+100% ไม่ตัด 3ปี": (1.0, None, 750),
        "+100% ตัด−25% 2ปี": (1.0, 0.25, 500), "+100% ตัด−35% 2ปี": (1.0, 0.35, 500), "+100% ตัด−35% 3ปี": (1.0, 0.35, 750)}


def trade(j, px, o, h, l, c, up, dn, hor, lim_day):
    n = len(c)
    end = j + hor
    if end > n:
        return None
    tgt = px * (1 + up)
    worst = 0.0
    for k in range(j, end):
        worst = min(worst, l[k] / px - 1)
        if dn is not None:
            stop = px * (1 - dn)
            if k > j and o[k] <= stop:
                return False, o[k] / px - 1, k - j + 1, worst
            if l[k] <= stop:
                return False, -dn, k - j + 1, worst
        if lim_day and k == j:
            continue
        if k > j and o[k] >= tgt:
            return True, o[k] / px - 1, k - j + 1, worst
        if h[k] >= tgt:
            return True, up, k - j + 1, worst
    return False, c[end - 1] / px - 1, hor, worst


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
            sig = []   # (ชุด, i, ราคาอ้างอิง, เข้าแบบปกติ: (j, px, lim))
            for i in range(260, n - 1):
                if rsima[i] > 70 and sd[i] and 3 <= ap[i] <= 5:
                    sig.append(("W", i, c[i], (i + 1, o[i + 1], False)))
                if rsima[i] > 60 and 3 <= ap[i] <= 5 and sqz[i]:
                    sig.append(("S", i, c[i], (i + 1, o[i + 1], False)))
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d)
                if i < 260:
                    continue
                f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= cb), None)
                norm = (f, min(o[f], cb), True) if f is not None else None
                if sd[i]:
                    sig.append(("B", i, cb, norm))
                if sqz[max(0, i - 10):i].any() and h[i] >= hi250[i]:
                    sig.append(("Q", i, cb, norm))
            rg = region(t)
            busy = {}
            for name, i, ref, norm in sig:
                if i <= busy.get(name, -1):
                    continue
                busy[name] = i + 10
                for en, ev in ENT.items():
                    if ev is None:
                        if norm is None:
                            fill = None
                        else:
                            fill = norm
                    else:
                        dp, w = ev
                        lp = ref * (1 - dp)
                        f = next((k for k in range(i + 1, min(n, i + 1 + w)) if l[k] <= lp), None)
                        fill = (f, min(o[f], lp), True) if f is not None else None
                    for xn, (up, dn, hor) in EXIT.items():
                        key = (name, en, xn, region(t) if False else rg)
                        if fill is None:
                            acc.setdefault(key, []).append(None)
                            continue
                        r = trade(fill[0], fill[1], o, h, l, c, up, dn, hor, fill[2])
                        if r is None:
                            continue
                        acc.setdefault(key, []).append(r)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, en, xn, g), lst in sorted(acc.items()):
        F = [x for x in lst if x is not None]
        if not F:
            continue
        win = np.array([x[0] for x in F]); r = np.array([x[1] for x in F]) * 100
        days = np.array([x[2] for x in F]); worst = np.array([x[3] for x in F]) * 100
        print("S|" + json.dumps({"set": name, "ent": en, "exit": xn, "reg": g, "sig": len(lst), "fill": round(len(F) / len(lst) * 100, 1),
                                 "n": len(F), "hit": round(win.mean() * 100, 1), "plus": round((r > 0).mean() * 100, 1),
                                 "avg": round(float(r.mean()), 2), "days": round(float(days[win].mean())) if win.any() else None,
                                 "worst": round(float(r.min()), 1), "dd_p10": round(float(np.percentile(worst, 10)), 1)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
