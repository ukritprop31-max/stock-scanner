# -*- coding: utf-8 -*-
"""
Backtest รอบ 22: ATR ทุกรูปแบบ (ข้อมูลรายวัน 10 ปี) — หาจังหวะซื้อที่ได้เปรียบ
ซื้อราคาเปิดวันถัดไป ทุกวันที่เงื่อนไขเป็นจริง · ถือไม่เกิน 60 วัน · วิธีขาย 3 แบบ:
  X1  เป้า +10% ตัด −10%           X2  เป้า +10% ตัด −2×ATR
  X3  เป้า +3×ATR ตัด −1.5×ATR (ได้ 2 เสีย 1 ตามความแกว่งของหุ้นแต่ละตัว)
เงื่อนไข ATR:
  A<1.5, A1.5-2, A2-2.5, A2.5-3, A3-4, A4-5, A5-7, A7+   ระดับ ATR14 เป็น % ของราคา
  EXP   ATR14/ATR50 > 1.2 (ความแกว่งกำลังขยาย)         SQZ  ATR14/ATR50 < 0.8 (บีบตัว)
  SQZBK ภายใน 10 วันเคยบีบตัว และวันนี้ปิดทะลุ High 20 วัน
  BIG   วันนี้ขึ้นแรงเกิน 1.5×ATR                       PB   ขาขึ้น (ราคา>EMA50>EMA200) และย่อมาใกล้ EMA20 ไม่เกิน 1 ATR
  EXT   ราคาสูงกว่า EMA20 เกิน 3 ATR (วิ่งไกลเกิน)       ARISE ATR วันนี้สูงกว่า 10 วันก่อน
จับคู่กับ R70, BK, SD, ATR≥2.5 (A25)
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS
from backtest19 import conds

H = 60


def outcomes_gen(df, up, dn):
    """up/dn = ระยะเป้า/จุดตัดเป็นสัดส่วนของราคาซื้อ (อาร์เรย์ต่อวัน)"""
    o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
    n = len(c)
    px = np.full(n, np.nan); px[:-1] = o[1:]
    ret = np.full(n, np.nan); win = np.zeros(n, bool); done = np.zeros(n, bool)
    T, S = px * (1 + up), px * (1 - dn)
    for k in range(1, H + 1):
        idx = np.arange(n - k)
        hk = np.full(n, np.nan); lk = np.full(n, np.nan)
        hk[idx] = h[idx + k]; lk[idx] = l[idx + k]
        lose = ~done & (lk <= S)
        ret[lose] = -dn[lose]; done |= lose
        w = ~done & (hk >= T)
        ret[w] = up[w]; win[w] = True; done |= w
    last = np.arange(n) + H; ok = last < n
    rest = ~done & ok
    ret[rest] = c[last[rest]] / px[rest] - 1
    ret[~ok & ~done] = np.nan
    return ret, win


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
    CN = ["A<1.5", "A1.5-2", "A2-2.5", "A2.5-3", "A3-4", "A4-5", "A5-7", "A7+", "EXP", "SQZ", "SQZBK", "BIG", "PB", "EXT", "ARISE",
          "R70", "BK", "SD", "A25"]
    parts = []
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            X = conds(df)
            c = df["Close"]; pc = c.shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14, a50 = tr.rolling(14).mean(), tr.rolling(50).mean()
            ap = a14 / c * 100
            e20, e50, e200 = C.ema(c, 20), C.ema(c, 50), C.ema(c, 200)
            ratio = a14 / a50
            sqz = ratio < 0.8
            cond = pd.DataFrame({
                "A<1.5": ap < 1.5, "A1.5-2": ap.between(1.5, 2, inclusive="left"), "A2-2.5": ap.between(2, 2.5, inclusive="left"),
                "A2.5-3": ap.between(2.5, 3, inclusive="left"), "A3-4": ap.between(3, 4, inclusive="left"),
                "A4-5": ap.between(4, 5, inclusive="left"), "A5-7": ap.between(5, 7, inclusive="left"), "A7+": ap >= 7,
                "EXP": ratio > 1.2, "SQZ": sqz,
                "SQZBK": sqz.rolling(10, min_periods=1).max().astype(bool) & (c > df["High"].shift(1).rolling(20).max()),
                "BIG": (c - pc) > 1.5 * a14.shift(1),
                "PB": (c > e50) & (e50 > e200) & ((c - e20).abs() <= a14),
                "EXT": c > e20 + 3 * a14,
                "ARISE": a14 > a14.shift(10),
                "R70": X["R70"], "BK": X["BK"], "SD": X["SD"], "A25": ap >= 2.5,
            }).fillna(False).to_numpy(dtype=bool, copy=True)
            cond[:260] = False
            af = (a14 / c).values
            r1, w1 = outcomes_gen(df, np.full(len(c), 0.10), np.full(len(c), 0.10))
            r2, w2 = outcomes_gen(df, np.full(len(c), 0.10), np.nan_to_num(2 * af, nan=0.1))
            r3, w3 = outcomes_gen(df, np.nan_to_num(3 * af, nan=0.1), np.nan_to_num(1.5 * af, nan=0.05))
        except Exception as e:
            print("ข้าม", t, e); continue
        ok = ~np.isnan(r1) & ~np.isnan(r2) & ~np.isnan(r3)
        parts.append((cond[ok], r1[ok], w1[ok], r2[ok], w2[ok], r3[ok], w3[ok],
                      np.full(ok.sum(), {"สหรัฐฯ": 0, "ไทย": 1}.get(region(t), 2), np.int8),
                      (df.index[ok] >= "2022-01-01").astype(np.int8)))
    M = np.vstack([p[0] for p in parts])
    cat = lambda i: np.concatenate([p[i] for p in parts])
    R1, W1, R2, W2, R3, W3, G, P = (cat(i) for i in range(1, 9))
    print(f"วันทั้งหมด {len(R1):,} ({time.time() - t0:.0f}s)")
    ix = {n: i for i, n in enumerate(CN)}

    def stat(mk):
        out = {}
        for gn, gm in (("ทั้งหมด", None), ("สหรัฐฯ", 0), ("ไทย", 1)):
            mm = mk if gm is None else mk & (G == gm)
            k = int(mm.sum())
            if not k:
                continue
            b, t_ = mm & (P == 0), mm & (P == 1)
            out[gn] = {"n": k,
                       "X1": [round(float(W1[mm].mean() * 100), 1), round(float(R1[mm].mean() * 100), 2),
                              round(float(W1[b].mean() * 100), 1) if b.any() else None, round(float(W1[t_].mean() * 100), 1) if t_.any() else None],
                       "X2": [round(float(W2[mm].mean() * 100), 1), round(float(R2[mm].mean() * 100), 2)],
                       "X3": [round(float(W3[mm].mean() * 100), 1), round(float(R3[mm].mean() * 100), 2),
                              round(float(R3[t_].mean() * 100), 2) if t_.any() else None]}
        return out
    combos = {"ALL": np.ones(len(R1), bool)}
    for n in CN:
        combos[n] = M[:, ix[n]]
    for base in ["R70", "BK", "SD"]:
        for n in ["A25", "A3-4", "A4-5", "A5-7", "EXP", "SQZBK", "BIG", "PB", "EXT", "ARISE"]:
            combos[f"{base}+{n}"] = M[:, ix[base]] & M[:, ix[n]]
    for n in ["EXP", "SQZBK", "BIG", "PB", "EXT", "ARISE"]:
        combos[f"A25+{n}"] = M[:, ix["A25"]] & M[:, ix[n]]
        combos[f"R70+A25+{n}"] = M[:, ix["R70"]] & M[:, ix["A25"]] & M[:, ix[n]]
        combos[f"SD+A25+{n}"] = M[:, ix["SD"]] & M[:, ix["A25"]] & M[:, ix[n]]
    combos["R70+A25+SD"] = M[:, ix["R70"]] & M[:, ix["A25"]] & M[:, ix["SD"]]
    for n in ["EXP", "PB", "ARISE", "BIG"]:
        combos[f"R70+A25+SD+{n}"] = combos["R70+A25+SD"] & M[:, ix[n]]
    for k, mk in combos.items():
        if mk.sum() >= 200:
            print("S|" + json.dumps({"c": k, **stat(mk)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
