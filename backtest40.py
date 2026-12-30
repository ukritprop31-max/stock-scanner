# -*- coding: utf-8 -*-
"""
Backtest รอบ 40: เพิ่มเงื่อนไข RSI รายเดือน ≥ 50 + RSI รายสัปดาห์ > 49 (เดือน/สัปดาห์ที่ปิดแล้ว) ให้ชุด 🔥 บีบตัว / 💥 บีบก่อนเบรก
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
                return o[k] / px - 1
            if l[k] <= stop:
                return -dn
        if lim and k == j:
            continue
        if k > j and o[k] >= tgt:
            return o[k] / px - 1
        if h[k] >= tgt:
            return up
    return c[j + hor - 1] / px - 1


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
                rec = {
                    "s10": trade(j, px, o, h, l, c, 0.10, 0.10, 60, lim),
                    "s1015": trade(j, px, o, h, l, c, 0.10, 0.15, 60, lim),
                    "l50": trade(j, px, o, h, l, c, 0.50, 0.25, 250, lim),
                }
                if j + 750 <= n:
                    rec["mx3"] = h[j:j + 750].max() / px - 1
                    rec["end3"] = c[j + 749] / px - 1
                    rec["dip3"] = l[j:j + 750].min() / px - 1
                for fl, keep in (("ไม่กรอง", True), ("RSI เดือน≥50 + สัปดาห์>49", bool(ok[i])), ("ไม่ผ่านเงื่อนไขนี้", not bool(ok[i]))):
                    if keep:
                        for g in ("ทั้งหมด", rg):
                            acc.setdefault((name, fl, g), []).append(rec)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, fl, g), lst in sorted(acc.items()):
        def w(k):
            x = np.array([r[k] for r in lst if r.get(k) is not None])
            return (len(x), round(float((x > 0).mean() * 100), 1), round(float(x.mean() * 100), 2)) if len(x) else (0, None, None)
        x3 = [r for r in lst if "mx3" in r]
        mx = np.array([r["mx3"] for r in x3]) * 100; en = np.array([r["end3"] for r in x3]) * 100; dp = np.array([r["dip3"] for r in x3]) * 100
        out = {"set": name, "f": fl, "reg": g, "s10": w("s10"), "s1015": w("s1015"), "l50": w("l50"), "n3": len(x3)}
        if len(x3):
            out.update({"ge100": round(float((mx >= 100).mean() * 100), 1), "ge300": round(float((mx >= 300).mean() * 100), 1),
                        "mx_med": round(float(np.median(mx))), "end_med": round(float(np.median(en))), "end_pos": round(float((en > 0).mean() * 100), 1),
                        "dip_med": round(float(np.median(dp)))})
        print("S|" + json.dumps(out, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
