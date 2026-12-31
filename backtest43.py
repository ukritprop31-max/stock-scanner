# -*- coding: utf-8 -*-
"""
Backtest รอบ 43b (RSI-MA 55 ขึ้นไป): — เดิม รอบ 43: เปลี่ยน RSI-MA → RSI ปกติ ในชุด 🏆 / 🆕 / 🔥 (ลองหลายระดับ เทียบแบบเดิม)
🏆 W: X + ชอตรายวัน + ATR 3–5% · เปิดวันถัดไป · +5/−15
🆕 N: (หุ้นเข้าตลาดใหม่ อายุ 50–800 วัน) EMA12>26>50 + X + ATR 3–5% · +5/−15
🔥 S: X + ATR 3–5% + ATR บีบ + (ต่างประเทศ) RSI เดือน≥50 & สัปดาห์>49 · +10/−10
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS
from backtest19 import conds
from backtest34 import EXTRA

EX = {"W": (0.05, 0.15), "N": (0.05, 0.15), "S": (0.10, 0.10)}
VAR = {"W": [("RSI-MA>55", "ma", 55), ("RSI-MA>60", "ma", 60), ("RSI-MA>65", "ma", 65), ("RSI-MA>70", "ma", 70)],
       "N": [("RSI-MA>55", "ma", 55), ("RSI-MA>60", "ma", 60), ("RSI-MA>65", "ma", 65), ("RSI-MA>70", "ma", 70)],
       "S": [("RSI-MA>50", "ma", 50), ("RSI-MA>55", "ma", 55), ("RSI-MA>60", "ma", 60), ("RSI-MA>65", "ma", 65)]}


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def trade(j, px, o, h, l, c, up, dn):
    n = len(c)
    if j + 60 > n:
        return None
    stop, tgt = px * (1 - dn), px * (1 + up)
    for k in range(j, j + 60):
        if k > j and o[k] <= stop:
            return o[k] / px - 1
        if l[k] <= stop:
            return -dn
        if k > j and o[k] >= tgt:
            return o[k] / px - 1
        if h[k] >= tgt:
            return up
    return c[j + 59] / px - 1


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
    for t in EXTRA:
        markets.setdefault(t, set()).add("extra")
    data = C.download_prices([t for t in markets if not t.startswith("^")])
    start = min(df.index[0] for df in data.values() if len(df))
    acc = {}
    for t, df in data.items():
        if len(df) < 120:
            continue
        try:
            ind = C.indicators(df)
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            ma, rr = ind["rsima"].values, ind["rsi"].values
            th = t.endswith(".BK")
            wr = rsi(df["Close"].resample("W-FRI").last().dropna()).reindex(df.index, method="ffill").values
            mr = rsi(df["Close"].resample("ME").last().dropna()).reindex(df.index, method="ffill").values
            rg = region(t)
            ipo = df.index[0] > start + pd.Timedelta(days=45)
            sd = conds(df)["SD"].values if len(df) >= 400 else np.zeros(n, bool)
            e12, e26, e50 = (df["Close"].ewm(span=s, adjust=False).mean().values for s in (12, 26, 50))
            atr_ok = (ap >= 3) & (ap <= 5)
            base = {"W": sd & atr_ok, "S": atr_ok & sqz & (th | ((mr >= 50) & (wr > 49))),
                    "N": (e12 > e26) & (e26 > e50) & atr_ok}
            for name, vlist in VAR.items():
                if name == "N" and not ipo:
                    continue
                lo, hi = (50, min(n - 1, 800)) if name == "N" else (260, n - 1)
                for vn, kind, thr in vlist:
                    x = (ma if kind == "ma" else rr) > thr
                    up, dn = EX[name]
                    for i in np.flatnonzero(base[name][lo:hi] & x[lo:hi]) + lo:
                        r = trade(i + 1, o[i + 1], o, h, l, c, up, dn)
                        if r is None:
                            continue
                        per = "59-64" if df.index[i] < pd.Timestamp("2022-01-01") else "65-69"
                        for g in ("ทั้งหมด", rg):
                            for p in ("รวม", per):
                                acc.setdefault((name, vn, g, p), []).append(r)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, vn, g, p), lst in sorted(acc.items()):
        r = np.array(lst) * 100
        print("S|" + json.dumps({"set": name, "v": vn, "reg": g, "per": p, "n": len(r), "win": round(float((r > 0).mean() * 100), 1),
                                 "avg": round(float(r.mean()), 2)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
