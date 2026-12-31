# -*- coding: utf-8 -*-
"""
Backtest รอบ 45: ขายครึ่งที่เป้า แล้วปล่อยอีกครึ่งตาม EMA50 เทียบ ขายหมดที่เป้า / ปล่อยยาวทั้งหมด
สัญญาณ: 🏆 W, 🔥 S (กรอง RSI), 💥 Q, ⭐ B — หุ้นสหรัฐฯ · ถือได้สูงสุด 3 ปี · สัญญาณซ้ำตัวเดิมห่างกัน ≥20 วัน
แบบขาย:
 STD   = กติกาเดิมของชุด (W +5/−15, อื่น +10/−10)
 T10   = +10/−15 ขายหมด
 RUN   = ตัด −15% · ขายเมื่อปิดต่ำกว่า EMA50
 H10   = ขายครึ่งที่ +10% · ที่เหลือขายเมื่อปิดใต้ EMA50 · จุดตัด −15% (ไม่ขยับ)
 H10BE = เหมือน H10 แต่ขายครึ่งแรกแล้ว ขยับจุดตัดที่เหลือมาที่ทุน
 H20BE = ขายครึ่งที่ +20% · ที่เหลือ EMA50 · ขยับจุดตัดมาทุน
แยกตามตลาด: S&P 500 เหนือ / ใต้ EMA200 ในวันเกิดสัญญาณ · บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd
import yfinance as yf

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS
from backtest19 import conds

HOR = 756


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def sim(j, px, o, h, l, c, e50, mode, std):
    n = len(c)
    end = min(n - 1, j + HOR)
    if j + 20 > n:
        return None
    if mode in ("STD", "T10"):
        up, dn = std if mode == "STD" else (0.10, 0.15)
        stop, tgt = px * (1 - dn), px * (1 + up)
        for k in range(j, min(n, j + 60)):
            if k > j and o[k] <= stop:
                return o[k] / px - 1, k - j
            if l[k] <= stop:
                return -dn, k - j
            if k > j and o[k] >= tgt:
                return o[k] / px - 1, k - j
            if h[k] >= tgt:
                return up, k - j
        k = min(n - 1, j + 59)
        return c[k] / px - 1, k - j
    half = {"RUN": None, "H10": 0.10, "H10BE": 0.10, "H20BE": 0.20}[mode]
    be = mode.endswith("BE")
    stop = px * 0.85
    w = 1.0; got = 0.0; took = False
    for k in range(j, end + 1):
        if k > j and o[k] <= stop:
            return got + w * (o[k] / px - 1), k - j
        if l[k] <= stop:
            return got + w * (stop / px - 1), k - j
        if half and not took:
            tg = px * (1 + half)
            if (k > j and o[k] >= tg) or h[k] >= tg:
                ex = o[k] if (k > j and o[k] >= tg) else tg
                got += 0.5 * (ex / px - 1); w = 0.5; took = True
                if be:
                    stop = max(stop, px)
        if k > j and c[k] < e50[k]:
            return got + w * (c[k] / px - 1), k - j
    return got + w * (c[end] / px - 1), end - j


def main():
    t0 = time.time()
    C.HISTORY_PERIOD = "10y"
    tick = set()
    for key in MARKETS:
        try:
            tick |= set(C.get_universe(key))
        except Exception as e:
            print(key, e)
    data = {t: df for t, df in C.download_prices([t for t in tick if not t.startswith("^")]).items()
            if region(t) == "สหรัฐฯ" and len(df) >= 400}
    spx = yf.download("^GSPC", period="10y", auto_adjust=False, progress=False)
    spx = spx["Close"].squeeze() if isinstance(spx.columns, pd.MultiIndex) else spx["Close"]
    spx.index = pd.to_datetime(spx.index).tz_localize(None)
    reg = spx > spx.ewm(span=200, adjust=False).mean()
    modes = ["STD", "T10", "RUN", "H10", "H10BE", "H20BE"]
    acc = {}
    for t, df in data.items():
        try:
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            n = len(c)
            e50 = df["Close"].ewm(span=50, adjust=False).mean().values
            ind = C.indicators(df); X = conds(df); sd = X["SD"].values
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            hi250 = df["High"].rolling(250).max().values
            rsima = ind["rsima"].values
            wr = rsi(df["Close"].resample("W-FRI").last().dropna()).reindex(df.index, method="ffill").values
            mr = rsi(df["Close"].resample("ME").last().dropna()).reindex(df.index, method="ffill").values
            rg = reg.reindex(df.index, method="ffill").fillna(True).values
            sig = []
            for i in range(260, n - 1):
                if rsima[i] > 70 and sd[i] and 3 <= ap[i] <= 5:
                    sig.append(("W", i, i + 1, o[i + 1], (0.05, 0.15)))
                if rsima[i] > 60 and 3 <= ap[i] <= 5 and sqz[i] and mr[i] >= 50 and wr[i] > 49:
                    sig.append(("S", i, i + 1, o[i + 1], (0.10, 0.10)))
            for dd, cb in B3.k2_days(df):
                i = df.index.get_loc(dd)
                if i < 260:
                    continue
                f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= cb), None)
                if f is None:
                    continue
                if sd[i]:
                    sig.append(("B", i, f, min(o[f], cb), (0.10, 0.10)))
                if sqz[max(0, i - 10):i].any() and h[i] >= hi250[i]:
                    sig.append(("Q", i, f, min(o[f], cb), (0.10, 0.10)))
            last = {}
            for s, i, j, px, std in sorted(sig, key=lambda x: x[1]):
                if i - last.get(s, -99) < 20:
                    continue
                last[s] = i
                g = "ตลาดขึ้น" if rg[i] else "ตลาดลง"
                for m in modes:
                    r = sim(j, px, o, h, l, c, e50, m, std)
                    if r is None:
                        continue
                    for ss in (s, "ALL"):
                        for gg in ("รวม", g):
                            acc.setdefault((ss, m, gg), []).append(r)
        except Exception as e:
            print("ข้าม", t, e)
    for (s, m, g), lst in sorted(acc.items()):
        r = np.array([x[0] for x in lst]) * 100; d = np.array([x[1] for x in lst])
        print("S|" + json.dumps({"set": s, "m": m, "g": g, "n": len(r), "win": round(float((r > 0).mean() * 100), 1),
                                 "avg": round(float(r.mean()), 2), "med": round(float(np.median(r)), 2),
                                 "days": round(float(d.mean()), 1), "mo": round(float(r.mean() / max(d.mean(), 1) * 21), 2),
                                 "p50": round(float((r >= 50).mean() * 100), 1), "p5": round(float(np.percentile(r, 5)), 1)},
                                ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
