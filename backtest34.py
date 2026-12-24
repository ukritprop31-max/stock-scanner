# -*- coding: utf-8 -*-
"""
Backtest รอบ 34b (🏆 หุ้นใหม่ + บีบ): เงื่อนไขสำหรับหุ้นเข้าตลาดใหม่ (IPO) ที่ยังไม่มีประวัติพอสำหรับ EMA200/800
กลุ่มทดสอบ: หุ้นที่ข้อมูลเริ่มหลังต้นช่วง 10 ปี (= เข้าตลาดใหม่/แยกบริษัท) จากทุกตลาด + รายชื่อ IPO ดังเพิ่มเติม
ดูเฉพาะช่วงอายุ 25–500 วันทำการหลังเข้าตลาด · ซื้อราคาเปิดวันถัดไป · วิธีขาย +5/−15, +10/−10, +10/−15 (60 วัน)
เงื่อนไขใช้แค่ข้อมูลสั้น: EMA12>26>50, RSI-MA, MACD, ATR, ทะลุ High ตั้งแต่เข้าตลาด, ทะลุกรอบ 25 วันแรก, เหนือราคา IPO ...
บรรทัด "S|" "B|"
"""
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS

EXTRA = """ARM CRWV RDDT CRCL FIG KVYO CART BIRK RKLB SNOW ABNB DASH COIN RIVN HOOD U PLTR DDOG ZM CRWD UBER LYFT PINS NET
ASTS IONQ ALAB SERV TEM CAVA ONON DUOL MNDY GTLB S PATH CFLT RBLX AFRM TOST BROS SOFI OKLO NBIS KLAR SAIL CHYM ETOR
MNTN VOYG FIGR GEMI NIQ LINE VIK LOAR RBRK OS INTA RXRX DNUT SG BMBL DLO TOST IOT CELH APP RIOT MSTR CPNG GRAB
AS BRZE FRSH HIMS RUM LUNR QBTS RGTI QUBT SOUN BBAI ACHR JOBY ASPI NNE SMR LEU CRDO NU MELI SE CEG GEV KVUE VLTO SOLV
ANT QNT""".split()
EXITS = {"+10/-10": (0.10, 0.10), "+5/-15": (0.05, 0.15), "+10/-15": (0.10, 0.15), "+7/-10": (0.07, 0.10)}


def trade(j, px, o, h, l, c, up, dn):
    n = len(c)
    stop, tgt = px * (1 - dn), px * (1 + up)
    for k in range(j, min(n, j + 60)):
        if k > j and o[k] <= stop:
            return o[k] / px - 1
        if l[k] <= stop:
            return -dn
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
    for t in EXTRA:
        markets.setdefault(t, set()).add("extra")
    data = C.download_prices([t for t in markets if not t.startswith("^")])
    first = {t: df.index[0] for t, df in data.items() if len(df)}
    start = min(first.values())
    ipo = [t for t, d in first.items() if d > start + pd.Timedelta(days=45)]
    print(f"หุ้นเข้าตลาดใหม่ในช่วง 10 ปี: {len(ipo)} ตัว (เริ่ม {start.date()}) · ANT มีข้อมูล {len(data.get('ANT', []))} วัน")
    rows = []
    names = None
    for t in ipo:
        df = data[t]
        if len(df) < 120:
            continue
        try:
            ind = C.indicators(df)
            o, h, l, c, v = (df[x].values for x in ("Open", "High", "Low", "Close", "Volume"))
            n = len(c)
            e12, e26, e50 = (df["Close"].ewm(span=s, adjust=False).mean().values for s in (12, 26, 50))
            rsi, rsima, mac, sig = ind["rsi"].values, ind["rsima"].values, ind["macd"].values, ind["msig"].values
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50, min_periods=30).mean()).fillna(False).values
            va = df["Volume"].rolling(20).mean().shift(1).values
            ath_prev = df["High"].cummax().shift(1).values
            ipo_px = c[0]
            h25 = h[:25].max()
            was_below = np.minimum.accumulate(c) < ipo_px
            rg = region(t)
            for i in range(25, min(n - 1, 500)):
                F = {
                    "EMA12>26>50": e12[i] > e26[i] > e50[i] and i >= 50,
                    "RSI-MA>60": rsima[i] > 60, "RSI-MA>70": rsima[i] > 70,
                    "MACD&Sig>0": mac[i] > 0 and sig[i] > 0, "RSI>50": rsi[i] > 50,
                    "ทะลุHighตั้งแต่เข้าตลาด+วอลุ่ม": c[i] > ath_prev[i] and v[i] > 1.5 * va[i],
                    "ทะลุกรอบ25วันแรก": c[i] > h25 and c[i - 1] <= h25,
                    "เหนือราคาIPO": c[i] > ipo_px, "กลับขึ้นเหนือราคาIPO": was_below[i] and c[i] > ipo_px and c[i - 1] <= ipo_px,
                    "ATR3-5": 3 <= ap[i] <= 5, "ATR5-8": 5 < ap[i] <= 8, "ATRบีบ": bool(sqz[i]) and i >= 50,
                    "อายุ≤120วัน": i <= 120, "อายุ>120วัน": i > 120,
                }
                names = list(F)
                res = {}
                for ex, (up, dn) in EXITS.items():
                    r = trade(i + 1, o[i + 1], o, h, l, c, up, dn)
                    res[ex] = np.nan if r is None else r
                rows.append((rg, int(df.index[i] >= pd.Timestamp("2022-01-01")), [bool(F[k]) for k in names], res, t))
        except Exception as e:
            print("ข้าม", t, e)
    REG = np.array([r[0] for r in rows]); PER = np.array([r[1] for r in rows]); FM = np.array([r[2] for r in rows])
    TK = np.array([r[4] for r in rows])
    RET = {ex: np.array([r[3][ex] for r in rows]) for ex in EXITS}
    print(f"วัน-หุ้น {len(rows):,} จาก {len(set(TK))} ตัว ({time.time() - t0:.0f}s)")

    def st(x):
        x = x[~np.isnan(x)]
        return (len(x), round(float((x > 0).mean() * 100), 1), round(float(x.mean() * 100), 2)) if len(x) else (0, None, None)

    for ex in EXITS:
        print("B|" + json.dumps({"exit": ex, "all": st(RET[ex]), "tr": st(RET[ex][PER == 0]), "te": st(RET[ex][PER == 1])}, ensure_ascii=False))
    ix = {k: names.index(k) for k in names}
    want = [
        ["EMA12>26>50", "RSI-MA>70", "ATR3-5"],
        ["EMA12>26>50", "RSI-MA>70", "ATR3-5", "ATRบีบ"],
        ["EMA12>26>50", "RSI-MA>70", "ATR3-5", "ATRบีบ", "เหนือราคาIPO"],
        ["EMA12>26>50", "RSI-MA>70", "ATRบีบ"],
        ["EMA12>26>50", "RSI-MA>60", "ATR3-5", "ATRบีบ"],
        ["EMA12>26>50", "RSI-MA>60", "ATR3-5", "ATRบีบ", "เหนือราคาIPO"],
        ["RSI-MA>60", "ATR3-5", "ATRบีบ"],
        ["RSI-MA>60", "เหนือราคาIPO", "ATRบีบ"],
    ]
    for w in want:
        m = np.all(FM[:, [ix[k] for k in w]], axis=1)
        for ex in EXITS:
            a, b, al = st(RET[ex][m & (PER == 0)]), st(RET[ex][m & (PER == 1)]), st(RET[ex][m])
            print("S|" + json.dumps({"exit": ex, "cond": " + ".join(w), "tr": a, "te": b, "all": al, "stocks": len(set(TK[m]))}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
