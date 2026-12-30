# -*- coding: utf-8 -*-
"""
Backtest รอบ 40b (เทียบเป้า 10–100% ต่อเวลา ชุด 🔥): — เดิม รอบ 40: เพิ่มเงื่อนไข RSI รายเดือน ≥ 50 + RSI รายสัปดาห์ > 49 (เดือน/สัปดาห์ที่ปิดแล้ว) ให้ชุด 🔥 บีบตัว / 💥 บีบก่อนเบรก
วัด: เป้า +10%/−10% (60 วัน) · ชุด 💥 +10%/−15% · เป้า +50% ตัด −25% (1 ปี) · ภายใน 3 ปี: แตะ +100%, ค่ากลางสูงสุด, ครบ 3 ปี, ย่อลึก
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def trade(j, px, o, h, l, c, up, dn, hor, lim):
    n = len(c)
    if j + hor > n:
        return None
    stop, tgt = (px * (1 - dn) if dn else None), px * (1 + up)
    for k in range(j, j + hor):
        if stop is not None:
            if k > j and o[k] <= stop:
                return o[k] / px - 1, k - j + 1, False
            if l[k] <= stop:
                return -dn, k - j + 1, False
        if lim and k == j:
            continue
        if k > j and o[k] >= tgt:
            return o[k] / px - 1, k - j + 1, True
        if h[k] >= tgt:
            return up, k - j + 1, True
    return c[j + hor - 1] / px - 1, hor, False


PLANS = {"+10/−10 (60วัน)": (0.10, 0.10, 60), "+20/−10 (120วัน)": (0.20, 0.10, 120), "+20/−15 (120วัน)": (0.20, 0.15, 120),
         "+30/−15 (250วัน)": (0.30, 0.15, 250), "+30/−20 (250วัน)": (0.30, 0.20, 250), "+50/−25 (250วัน)": (0.50, 0.25, 250),
         "+100/−35 (500วัน)": (1.00, 0.35, 500)}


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
            ind = C.indicators(df)
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            hi250 = df["High"].rolling(250).max().values
            rsima = ind["rsima"].values
            idx = df.index
            wk = rsi(df["Close"].resample("W-FRI").last().dropna())
            mo = rsi(df["Close"].resample("ME").last().dropna())
            # ใช้ค่าของสัปดาห์/เดือนที่ปิดแล้ว: label ≤ วันนั้น (วันศุกร์/สิ้นเดือน = ปิดตอนนั้นพอดี)
            wr = wk.reindex(idx, method="ffill").values
            mr = mo.reindex(idx, method="ffill").values
            ok = (mr >= 50) & (wr > 49)
            sig = []
            busy = {}
            for i in range(260, n - 1):
                if rsima[i] > 60 and 3 <= ap[i] <= 5 and sqz[i] and i > busy.get("S", -1):
                    busy["S"] = i + 10
                    sig.append(("S", i, i + 1, o[i + 1], False))
            for d, cb in B3.k2_days(df):
                i = idx.get_loc(d)
                if i < 260 or i <= busy.get("Q", -1) or not (sqz[max(0, i - 10):i].any() and h[i] >= hi250[i]):
                    continue
                f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= cb), None)
                if f is None:
                    continue
                busy["Q"] = i + 10
                sig.append(("Q", i, f, min(o[f], cb), True))
            rg = region(t)
            for name, i, j, px, lim in sig:
                if not px > 0 or np.isnan(mr[i]) or np.isnan(wr[i]):
                    continue
                if name != "S":
                    continue
                rec = {pn: trade(j, px, o, h, l, c, up, dn, hz, lim) for pn, (up, dn, hz) in PLANS.items()}
                for fl, keep in (("ไม่กรอง", True), ("RSI เดือน≥50 + สัปดาห์>49", bool(ok[i])), ("ไม่ผ่านเงื่อนไขนี้", not bool(ok[i]))):
                    if keep:
                        for g in ("ทั้งหมด", rg):
                            acc.setdefault((name, fl, g), []).append(rec)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, fl, g), lst in sorted(acc.items()):
        for pn in PLANS:
            x = [r[pn] for r in lst if r.get(pn) is not None]
            if not x:
                continue
            ret = np.array([a[0] for a in x]) * 100; d = np.array([a[1] for a in x]); hit = np.array([a[2] for a in x])
            print("S|" + json.dumps({"f": fl, "reg": g, "plan": pn, "n": len(x), "hit": round(float(hit.mean() * 100), 1),
                                     "plus": round(float((ret > 0).mean() * 100), 1), "avg": round(float(ret.mean()), 2),
                                     "days": round(float(d.mean()), 1), "per_month": round(float(ret.mean() / d.mean() * 21), 2),
                                     "worst": round(float(ret.min()), 1)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
