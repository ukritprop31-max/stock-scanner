# -*- coding: utf-8 -*-
"""
Backtest รอบ 29b (จุดตัด −10%): ค้นหาวิธีชนะ ≥90% โดยไม้แพ้เสียราว −5%
ค้นทุกชุดเงื่อนไข 1–3 ตัว (จาก ~22 ตัว) × วิธีเข้า 3 แบบ × วิธีออก 6 แบบ (จุดตัด −5% ทุกแบบ, ราคาเปิดกระโดดข้ามจุดตัด = ขาดทุนตามจริง)
คัดด้วยข้อมูลช่วงแรก (ก่อน 2022) แล้วตรวจกับช่วงหลัง (2022+) ที่ไม่ได้ใช้คัด · ชนะ = ปิดไม้แล้วกำไร > 0
บรรทัด "S|" (ผล), "B|" (ฐาน)
"""
import json
import time
from itertools import combinations

import numba as nb
import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS
from backtest19 import conds

ENTRIES = {"เปิดวันถัดไป": 0.0, "ตั้งซื้อ −3%": 3.0, "ตั้งซื้อ −5%": 5.0}
# (เป้า, จุดตัด, ย้ายจุดตัดมาทุนเมื่อบวก, ถือสูงสุด(วัน), ออกแบบ mean-reversion)
EXITS = {"+5/−10": (0.05, 0.10, 0.0, 60, 0), "+7/−10": (0.07, 0.10, 0.0, 60, 0), "+10/−10": (0.10, 0.10, 0.0, 60, 0),
         "+5/−10 ≤20วัน": (0.05, 0.10, 0.0, 20, 0), "+5/−10 BE3": (0.05, 0.10, 0.03, 60, 0),
         "MR ปิด>SMA5/−10": (9.9, 0.10, 0.0, 15, 1)}


@nb.njit(cache=True)
def sim(o, h, l, c, s5, ent, up, dn, be, maxd, mr):
    n = len(c)
    ret = np.full(n, np.nan, np.float32)
    for i in range(n - 1):
        j = -1
        px = 0.0
        if ent == 0.0:
            j = i + 1
            px = o[j]
        else:
            lim = c[i] * (1.0 - ent / 100.0)
            for k in range(i + 1, min(n, i + 6)):
                if l[k] <= lim:
                    j = k
                    px = min(o[k], lim)
                    break
        if j < 0 or not px > 0:
            continue
        end = j + maxd
        if end > n:
            continue
        stop = px * (1.0 - dn)
        tgt = px * (1.0 + up)
        r = np.nan
        for k in range(j, end):
            if k > j and o[k] <= stop:
                r = o[k] / px - 1.0
                break
            if l[k] <= stop:
                r = stop / px - 1.0
                break
            entry_day_limit = ent > 0.0 and k == j
            if not entry_day_limit:
                if mr == 1:
                    if k > j and c[k] > s5[k]:
                        r = c[k] / px - 1.0
                        break
                else:
                    if k > j and o[k] >= tgt:
                        r = o[k] / px - 1.0
                        break
                    if h[k] >= tgt:
                        r = up
                        break
            if be > 0.0 and h[k] >= px * (1.0 + be) and stop < px:
                stop = px
        if np.isnan(r):
            r = c[end - 1] / px - 1.0
        ret[i] = r
    return ret


def rsi_n(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def features(df):
    X = conds(df)
    ind = C.indicators(df)
    c, v = df["Close"], df["Volume"]
    rsima, rsi = ind["rsima"], ind["rsi"]
    e20 = c.ewm(span=20, adjust=False).mean()
    pc = c.shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    a14 = tr.rolling(14).mean(); atr = a14 / c * 100
    r2 = rsi_n(c, 2)
    e200 = ind["ema200"]
    wk = df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    wi = C.indicators(wk)
    wk_up = ((wi["macd"] > wi["msig"]) & (wi["rsi"].between(50, 70))).reindex(df.index, method="ffill").fillna(False).astype(bool)   # สัปดาห์ที่จบแล้ว
    F = pd.DataFrame({
        "RSI-MA>60": rsima > 60, "RSI-MA>70": rsima > 70, "RSI-MA>75": rsima > 75, "RSI-MA>80": rsima > 80,
        "ชอตรายวัน": X["SD"], "EMAเรียง": X["RIB"], "เหนือEMA800": X["A800"], "เหนือEMA200": c > e200,
        "เบรกเอาต์≤5วัน": X["BK"].rolling(5, min_periods=1).max().astype(bool),
        "ATR<2": atr < 2, "ATR2-3": (atr >= 2) & (atr < 3), "ATR3-5": (atr >= 3) & (atr <= 5), "ATR>5": atr > 5,
        "ATRบีบ": a14 < 0.8 * tr.rolling(50).mean(), "ย่อใกล้EMA20": (c - e20).abs() <= a14,
        "RSI14<40": rsi < 40, "RSI2<10": r2 < 10, "ลง3วันติด": (c < pc) & (pc < c.shift(2)) & (c.shift(2) < c.shift(3)),
        "ปิดHigh20วัน": c >= c.rolling(20).max(), "วอลุ่มแห้ง": v < 0.7 * v.rolling(20).mean(),
        "ต่ำกว่าEMA20": c < e20, "สัปดาห์ขึ้น": wk_up,
        "RSI-MA ขึ้น": rsima > rsima.shift(3),
    }).fillna(False).astype(bool)
    F.iloc[:260] = False
    return F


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
    Fs, Rs, REG, PER = [], {(a, b): [] for a in ENTRIES for b in EXITS}, [], []
    names = None
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            F = features(df)
            names = list(F.columns)
            o, h, l, c = (df[x].to_numpy(np.float64) for x in ("Open", "High", "Low", "Close"))
            s5 = df["Close"].rolling(5).mean().to_numpy(np.float64)
            outs = {}
            for en, ev in ENTRIES.items():
                for xn, (up, dn, be, md, mr) in EXITS.items():
                    outs[(en, xn)] = sim(o, h, l, c, s5, ev, up, dn, be, md, mr)
        except Exception as e:
            print("ข้าม", t, e); continue
        Fs.append(F.to_numpy())
        for k in Rs:
            Rs[k].append(outs[k])
        rg = region(t)
        REG.append(np.full(len(df), {"สหรัฐฯ": 0, "ไทย": 1}.get(rg, 2), np.int8))
        PER.append((df.index >= pd.Timestamp("2022-01-01")).astype(np.int8))
    F = np.concatenate(Fs); REG = np.concatenate(REG); PER = np.concatenate(PER)
    R = {k: np.concatenate(v) for k, v in Rs.items()}
    print(f"ข้อมูล {len(F):,} วัน-หุ้น · {len(names)} เงื่อนไข ({time.time() - t0:.0f}s)")

    def stat(ret):
        ret = ret[~np.isnan(ret)]
        if len(ret) == 0:
            return None
        return len(ret), float((ret > 0).mean() * 100), float(ret.mean() * 100), float((ret < -0.0001).mean() * 100), float(ret.min() * 100)

    US = REG == 0
    for k, r in R.items():
        for nm, m in [("US-train", US & (PER == 0)), ("US-test", US & (PER == 1))]:
            s = stat(r[m])
            print("B|" + json.dumps({"entry": k[0], "exit": k[1], "set": nm, "n": s[0], "win": round(s[1], 1), "avg": round(s[2], 2)}, ensure_ascii=False))

    idx = range(len(names))
    combos = [(i,) for i in idx] + list(combinations(idx, 2)) + list(combinations(idx, 3))
    Fu = F[US]; Pu = PER[US]; Ru = {k: v[US] for k, v in R.items()}
    res = []
    for cb in combos:
        m = Fu[:, cb[0]].copy()
        for q in cb[1:]:
            m &= Fu[:, q]
        ii = np.flatnonzero(m)
        if len(ii) < 300:
            continue
        p = Pu[ii]
        for k, r in Ru.items():
            rr = r[ii]
            a = stat(rr[p == 0]); b = stat(rr[p == 1])
            if not a or not b or a[0] < 200 or b[0] < 100:
                continue
            res.append((cb, k, a, b))
    print(f"ประเมิน {len(res):,} แบบ ({time.time() - t0:.0f}s)")
    out = lambda cb, k, a, b, tag: print("S|" + json.dumps({"tag": tag, "cond": " + ".join(names[q] for q in cb), "entry": k[0], "exit": k[1],
        "tr_n": a[0], "tr_win": round(a[1], 1), "tr_avg": round(a[2], 2), "te_n": b[0], "te_win": round(b[1], 1), "te_avg": round(b[2], 2),
        "te_loss": round(b[3], 1), "te_worst": round(b[4], 1)}, ensure_ascii=False))
    # 1) แต่ละวิธีออก: 8 อันดับที่ชนะสูงสุดในช่วงคัด (แล้วดูช่วงตรวจ)
    for xn in EXITS:
        top = sorted([x for x in res if x[1][1] == xn], key=lambda x: -x[2][1])[:8]
        for cb, k, a, b in top:
            out(cb, k, a, b, "top_train_" + xn)
    # 2) ทั้งหมด: 25 อันดับที่ชนะสูงสุดในช่วงคัด
    for cb, k, a, b in sorted(res, key=lambda x: -x[2][1])[:25]:
        out(cb, k, a, b, "top_train_all")
    # 2b) เรียงตามช่วงที่แย่กว่า (ชนะต่ำสุดของสองช่วง) = ทนทานสุด
    for cb, k, a, b in sorted(res, key=lambda x: -min(x[2][1], x[3][1]))[:20]:
        out(cb, k, a, b, "top_min")
    for xn in EXITS:
        for cb, k, a, b in sorted([x for x in res if x[1][1] == xn], key=lambda x: -min(x[2][1], x[3][1]))[:4]:
            out(cb, k, a, b, "top_min_" + xn)
    # 3) กำไรเฉลี่ยสูงสุดในช่วงคัด โดยชนะ ≥75%
    for cb, k, a, b in sorted([x for x in res if x[2][1] >= 75], key=lambda x: -x[2][2])[:15]:
        out(cb, k, a, b, "top_avg_w75")
    # 4) นับว่ามีกี่แบบที่ชนะ ≥90% ทั้งสองช่วง
    both90 = [x for x in res if x[2][1] >= 90 and x[3][1] >= 90]
    print("S|" + json.dumps({"tag": "count", "evaluated": len(res), "train90": sum(x[2][1] >= 90 for x in res),
                             "test90": sum(x[3][1] >= 90 for x in res), "both90": len(both90),
                             "both85": sum(x[2][1] >= 85 and x[3][1] >= 85 for x in res),
                             "both80": sum(x[2][1] >= 80 and x[3][1] >= 80 for x in res), "both75": sum(x[2][1] >= 75 and x[3][1] >= 75 for x in res)}, ensure_ascii=False))
    for cb, k, a, b in sorted([x for x in res if x[2][1] >= 85 and x[3][1] >= 85], key=lambda x: -x[3][0])[:15]:
        out(cb, k, a, b, "both85")
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
