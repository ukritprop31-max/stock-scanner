# -*- coding: utf-8 -*-
"""
Backtest รอบ 32: ปรับ ⭐ เบรกเอาต์ ให้ชนะบ่อยขึ้น
ฐาน: วันเบรกเอาต์ (ปิดทะลุ High 20 วัน + วอลุ่ม >1.5 เท่า + สัปดาห์ขาขึ้น + ATR ≥2.5%) · ต่อหุ้นไม่ซ้อนไม้ภายใน 5 วัน
ตัวกรองเพิ่ม 0–2 ตัว × วิธีเข้า 3 แบบ (ตั้งซื้อราคาปิดวันเบรก / ตั้งซื้อต่ำกว่า 3% / ราคาเปิดวันถัดไป) × วิธีออก
คัดด้วยช่วงก่อน 2022 แล้วตรวจกับช่วงหลัง · บรรทัด "S|" "B|"
"""
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd
import yfinance as yf

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS
from backtest19 import conds

ENTRIES = {"ตั้งซื้อปิดวันเบรก": 0.0, "ตั้งซื้อ −3%": 3.0, "เปิดวันถัดไป": None}
EXITS = {"+10/-10": (0.10, 0.10), "+7/-10": (0.07, 0.10), "+5/-10": (0.05, 0.10), "+10/-15": (0.10, 0.15)}


def trade(j, px, o, h, l, c, up, dn, limit_day):
    n = len(c)
    stop, tgt = px * (1 - dn), px * (1 + up)
    for k in range(j, min(n, j + 60)):
        if k > j and o[k] <= stop:
            return o[k] / px - 1
        if l[k] <= stop:
            return -dn
        if limit_day and k == j:
            continue
        if k > j and o[k] >= tgt:
            return o[k] / px - 1
        if h[k] >= tgt:
            return up
    if j + 60 > n:
        return None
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
    data = C.download_prices([t for t in markets if not t.startswith("^")])
    spx = yf.download("^GSPC", period="10y", auto_adjust=False, progress=False)
    spx = spx["Close"].squeeze() if isinstance(spx.columns, pd.MultiIndex) else spx["Close"]
    spx_up = (spx > spx.ewm(span=200, adjust=False).mean())
    spx_up.index = pd.to_datetime(spx_up.index).tz_localize(None).normalize()
    rows = []
    names = None
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            X = conds(df)
            ind = C.indicators(df)
            o, h, l, c, v = (df[x].values for x in ("Open", "High", "Low", "Close", "Volume"))
            n = len(c)
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).values
            sqz_pre = pd.Series(sqz).shift(1).rolling(10, min_periods=1).max().fillna(0).values.astype(bool)
            vr = (df["Volume"] / df["Volume"].rolling(20).mean().shift(1)).values
            e20 = df["Close"].ewm(span=20, adjust=False).mean().values
            rsima, rsi = ind["rsima"].values, ind["rsi"].values
            rsima_up = (ind["rsima"] > ind["rsima"].shift(3)).values
            hi250 = df["High"].rolling(250).max().values
            hi20p = df["High"].shift(1).rolling(20).max().values
            sd = X["SD"].values; a800 = X["A800"].values; rib = X["RIB"].values
            mk = spx_up.reindex(df.index.tz_localize(None).normalize() if df.index.tz is not None else df.index.normalize(), method="ffill").fillna(False).values
            rg = region(t)
            busy = -1
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d)
                if i < 260 or i <= busy:
                    continue
                busy = i + 5
                rng = h[i] - l[i]
                F = {
                    "ชอตรายวัน": sd[i], "RSI-MA>60": rsima[i] > 60, "RSI-MA>70": rsima[i] > 70, "RSI-MA<60": rsima[i] < 60,
                    "ATR<3": ap[i] < 3, "ATR3-5": 3 <= ap[i] <= 5, "ATR>5": ap[i] > 5,
                    "ATRบีบก่อนเบรก": sqz_pre[i], "วอลุ่ม≥2เท่า": vr[i] >= 2, "วอลุ่ม≥3เท่า": vr[i] >= 3,
                    "ไม่ยืดจากEMA20(≤5%)": c[i] / e20[i] - 1 <= 0.05, "ยืดจากEMA20>10%": c[i] / e20[i] - 1 > 0.10,
                    "RSI<70": rsi[i] < 70, "RSI>75": rsi[i] > 75, "เหนือEMA800": a800[i], "EMAเรียง": rib[i],
                    "S&P500เหนือEMA200": bool(mk[i]), "ปิดใกล้Highของวัน": rng > 0 and (c[i] - l[i]) / rng >= 0.8,
                    "ทำNew High 52สัปดาห์": h[i] >= hi250[i], "ทะลุแรง≥3%": c[i] / hi20p[i] - 1 >= 0.03,
                    "ทะลุเบา<1%": c[i] / hi20p[i] - 1 < 0.01, "RSI-MAขึ้น": rsima_up[i],
                }
                names = list(F)
                res = {}
                for en, ev in ENTRIES.items():
                    if ev is None:
                        j, px, lim = i + 1, (o[i + 1] if i + 1 < n else np.nan), False
                        if i + 1 >= n:
                            continue
                    else:
                        lp = cb * (1 - ev / 100)
                        f = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= lp), None)
                        if f is None:
                            for ex in EXITS:
                                res[(en, ex)] = np.nan
                            continue
                        j, px, lim = f, min(o[f], lp), True
                    for ex, (up, dn) in EXITS.items():
                        r = trade(j, px, o, h, l, c, up, dn, lim)
                        res[(en, ex)] = np.nan if r is None else r
                rows.append((rg, int(df.index[i] >= pd.Timestamp("2022-01-01")), [bool(F[k]) for k in names], res))
        except Exception as e:
            print("ข้าม", t, e)
    print(f"วันเบรกเอาต์ {len(rows):,} ครั้ง ({time.time() - t0:.0f}s)")
    REG = np.array([r[0] for r in rows]); PER = np.array([r[1] for r in rows]); FM = np.array([r[2] for r in rows])
    keys = [(en, ex) for en in ENTRIES for ex in EXITS]
    RET = {k: np.array([r[3].get(k, np.nan) for r in rows], float) for k in keys}

    def st(x):
        x = x[~np.isnan(x)]
        return (len(x), float((x > 0).mean() * 100), float(x.mean() * 100)) if len(x) else (0, 0, 0)

    for g, gm in [("สหรัฐฯ", REG == "สหรัฐฯ"), ("ทั้งหมด", np.ones(len(REG), bool))]:
        for k in keys:
            a = st(RET[k][gm & (PER == 0)]); b = st(RET[k][gm & (PER == 1)]); al = st(RET[k][gm])
            print("B|" + json.dumps({"reg": g, "entry": k[0], "exit": k[1], "n": al[0], "win": round(al[1], 1), "avg": round(al[2], 2),
                                     "tr": round(a[1], 1), "te": round(b[1], 1)}, ensure_ascii=False))
    US = REG == "สหรัฐฯ"
    combos = [()] + [(i,) for i in range(len(names))] + list(combinations(range(len(names)), 2))
    out = []
    for cb in combos:
        m = US.copy()
        for q in cb:
            m &= FM[:, q]
        if m.sum() < 120:
            continue
        for k in keys:
            a = st(RET[k][m & (PER == 0)]); b = st(RET[k][m & (PER == 1)])
            if a[0] < 70 or b[0] < 40:
                continue
            out.append((cb, k, a, b))
    print(f"ประเมิน {len(out):,} แบบ")
    for ex in EXITS:
        for cb, k, a, b in sorted([x for x in out if x[1][1] == ex], key=lambda x: -min(x[2][1], x[3][1]))[:10]:
            al = st(RET[k][US & np.all(FM[:, list(cb)], axis=1)]) if cb else st(RET[k][US])
            print("S|" + json.dumps({"exit": ex, "cond": " + ".join(names[q] for q in cb) or "(ไม่เพิ่ม)", "entry": k[0],
                                     "tr_n": a[0], "tr": round(a[1], 1), "te_n": b[0], "te": round(b[1], 1),
                                     "avg_tr": round(a[2], 2), "avg_te": round(b[2], 2), "n_all": al[0], "win_all": round(al[1], 1)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
