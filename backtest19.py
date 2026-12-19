# -*- coding: utf-8 -*-
"""
Backtest รอบ 19: เทียบ "ทุกเงื่อนไขในเว็บ" ทีละตัว และจับคู่ทีละ 2 (ข้อมูลรายวัน 10 ปี)
ทุกวันที่เงื่อนไขเป็นจริง = ซื้อราคาเปิดวันถัดไป · เป้า +10% ตัด −10% ภายใน 60 วันทำการ (วันเดียวกันโดนทั้งคู่ = ขาดทุน)
ชนะ = ถึง +10% ก่อน · แบ่งช่วง: สร้าง (2559–2564) / ทดสอบ (2565–2569) เพื่อดูว่าผลคงที่ไหม
เงื่อนไข (ตามเว็บ):
  R70   RSI-based MA > 70                     NL    New low ล่าสุดเกิดเมื่อ 6–12 เดือนก่อน
  NH    มี New high (ราคาสูงสุด 120 วัน) ภายใน 20 วัน
  N30   RSI-MA ไม่ชน 30 มาแล้ว ≥ 6 เดือน      N40   RSI-MA ไม่ชน 40 มาแล้ว ≥ 3 เดือน
  MS    MACD > Signal 1–10 วัน (เพิ่งตัดขึ้น)  A800  ราคาเหนือ EMA800
  RIB   EMA 12>26>50>100>200 เรียง            SHD   Shot วัน: MACD แตะโซน 0 (≤0.5% ราคา ใน 5 วัน) + RSI 69–70
  SHW   Shot สัปดาห์: MACD(W) แตะโซน 0 + RSI(W) 48–70
  SLW   ความชันรายสัปดาห์: RSI(W) ชัน ≥0.8/สัปดาห์, RSI(W) ≥60, MACD(W) ชัน ≥0.15%/สัปดาห์, MACD(W)>Signal
  BK    เบรกเอาต์ 20 วัน + วอลุ่ม 1.5x + สัปดาห์ขาขึ้น + ATR ≥2.5%   ATR   ATR ≥ 2.5%
  SD    ชอตเข้าซื้อรายวัน: RSI>50 + EMA 12>26>50>100>200>800 + MACD>0 และ Signal>0
บรรทัด "S|" ทีละเงื่อนไข, "P|" คู่, "T|" สาม (ไม่ทดสอบ: P/E, DR, ทนบอนด์ยีลด์ — ไม่มีข้อมูลย้อนหลังแบบไม่ดูอนาคต)
"""
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS, weekly_features

H = 60
NAMES = ["R70", "NL", "NH", "N30", "N40", "MS", "A800", "RIB", "SHD", "SHW", "SLW", "BK", "ATR", "SD"]


def outcomes(df):
    o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
    n = len(c)
    ret = np.full(n, np.nan); win = np.zeros(n, bool)
    done = np.zeros(n, bool)
    px = np.full(n, np.nan); px[:-1] = o[1:]
    for k in range(1, H + 1):
        idx = np.arange(n - k)
        hk, lk = np.full(n, np.nan), np.full(n, np.nan)
        hk[idx] = h[idx + k]; lk[idx] = l[idx + k]
        lose = ~done & (lk <= px * 0.9)
        ret[lose] = -0.10; done |= lose
        w = ~done & (hk >= px * 1.1)
        ret[w] = 0.10; win[w] = True; done |= w
    last = np.arange(n) + H
    ok = last < n
    rest = ~done & ok
    ret[rest] = c[last[rest]] / px[rest] - 1
    ret[~ok & ~done] = np.nan
    return ret, win


def conds(df):
    ind = C.indicators(df)
    c, v = df["Close"], df["Volume"]
    rsima, rsi, m, s = ind["rsima"], ind["rsi"], ind["macd"], ind["msig"]
    E = {k: ind[f"ema{k}"] for k in C.EMA_LENS}
    n = len(c)
    pos = pd.Series(np.arange(n), index=df.index)
    # New low ล่าสุด: วันที่ราคาต่ำสุดในรอบ 250 วัน เกิดเมื่อไหร่
    low_pos = df["Low"].rolling(250).apply(lambda x: float(np.argmin(x)), raw=True)
    age = 249 - low_pos
    nl = age.between(126, 252)
    nh = (df["High"] >= df["High"].rolling(120).max()).rolling(20, min_periods=1).max().astype(bool)
    t30 = (rsima <= 30).astype(float)
    n30 = t30.rolling(126, min_periods=126).max() == 0
    n40 = (rsima <= 40).astype(float).rolling(63, min_periods=63).max() == 0
    above = (m > s)
    run = above.groupby((~above).cumsum()).cumsum()
    ms = above & run.between(1, 10)
    near0 = ((m / c * 100).abs() <= 0.5).rolling(5, min_periods=1).max().astype(bool)
    w = weekly_features(df)
    pc = c.shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean() / c * 100
    w_up = w["w_macd_up"] & w["w_rsi"].between(50, 70)
    brk = (c > df["High"].shift(1).rolling(20).max()) & (v > 1.5 * v.rolling(20).mean())
    ok800 = pos >= 800
    rib = (E[12] > E[26]) & (E[26] > E[50]) & (E[50] > E[100]) & (E[100] > E[200])
    out = pd.DataFrame({
        "R70": rsima > 70, "NL": nl, "NH": nh, "N30": n30, "N40": n40, "MS": ms,
        "A800": ok800 & (c > E[800]), "RIB": rib,
        "SHD": near0 & rsi.between(69, 70),
        "SHW": w["w_near0_recent"].astype(bool) & w["w_rsi"].between(48, 70),
        "SLW": (w["w_rsi_slope"] >= 0.8) & (w["w_rsi"] >= 60) & (w["w_macd_slope"] >= 0.15) & w["w_macd_up"].astype(bool),
        "BK": brk & w_up.astype(bool) & (atr >= 2.5) & E[200].notna(),
        "ATR": atr >= 2.5,
        "SD": ok800 & rib & (E[200] > E[800]) & (rsi > 50) & (m > 0) & (s > 0),
    }).fillna(False).astype(bool)
    out[pos < 260] = False
    return out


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
    print(f"รายวัน {len(data)} ตัว ({time.time() - t0:.0f}s)")
    Ms, R, W, G, P = [], [], [], [], []
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            X = conds(df)
            ret, win = outcomes(df)
        except Exception as e:
            print("ข้าม", t, e)
            continue
        ok = ~np.isnan(ret)
        Ms.append(X.values[ok]); R.append(ret[ok]); W.append(win[ok])
        G.append(np.full(ok.sum(), {"สหรัฐฯ": 0, "ไทย": 1}.get(region(t), 2), np.int8))
        P.append((df.index[ok] >= "2022-01-01").astype(np.int8))
    M = np.vstack(Ms); R = np.concatenate(R); W = np.concatenate(W); G = np.concatenate(G); P = np.concatenate(P)
    print(f"วันทั้งหมด {len(R):,} ({time.time() - t0:.0f}s)")

    def stat(mask):
        out = {}
        for gname, gm in (("ทั้งหมด", None), ("สหรัฐฯ", 0), ("ไทย", 1)):
            mm = mask if gm is None else mask & (G == gm)
            for pname, pm in (("รวม", None), ("สร้าง", 0), ("ทดสอบ", 1)):
                x = mm if pm is None else mm & (P == pm)
                k = int(x.sum())
                out[f"{gname}|{pname}"] = [k, round(float(W[x].mean() * 100), 1) if k else None,
                                          round(float(R[x].mean() * 100), 2) if k else None]
        return out

    base = np.ones(len(R), bool)
    print("S|" + json.dumps({"c": "ALL", **stat(base)}, ensure_ascii=False))
    for i, nm in enumerate(NAMES):
        print("S|" + json.dumps({"c": nm, **stat(M[:, i])}, ensure_ascii=False))
    for i, j in combinations(range(len(NAMES)), 2):
        mk = M[:, i] & M[:, j]
        if mk.sum() >= 300:
            print("P|" + json.dumps({"c": f"{NAMES[i]}+{NAMES[j]}", **stat(mk)}, ensure_ascii=False))
    for i, j, k in combinations(range(len(NAMES)), 3):
        mk = M[:, i] & M[:, j] & M[:, k]
        if mk.sum() >= 300:
            print("T|" + json.dumps({"c": f"{NAMES[i]}+{NAMES[j]}+{NAMES[k]}", **stat(mk)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
