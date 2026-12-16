# -*- coding: utf-8 -*-
"""
Backtest รอบ 2: หาจังหวะเข้าที่ไปถึง +10% ได้บ่อยที่สุด
กติกาเหมือนรอบแรก (เข้าราคาเปิดแท่งถัดไป, เป้า +10%, ตัดขาดทุน 7%/10%, ถือไม่เกิน 60 วันทำการ, แท่งเดียวกันแตะทั้งคู่ = แพ้)
เพิ่ม: ATR% (ความผันผวน), ย่อตัวในขาขึ้น, เบรกเอาต์ + วอลุ่ม, ไม่ไกล EMA50, ทิศทางตลาด (S&P500 / SET เหนือ EMA200)
และแยกผล "ช่วงสร้างกฎ" (ก่อนตัดวัน) กับ "ช่วงทดสอบจริง" (หลังตัดวัน) เพื่อกันการจูนเกินจริง
ผลพิมพ์ใน log บรรทัดขึ้นต้น "BT2|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import weekly_features, region, MARKETS, HOURLY_MKTS

TARGET = 0.10
STOPS = [0.07, 0.10]
MAX_D, MAX_H = 60, 400
SPLIT_D = pd.Timestamp("2024-12-16")        # รายวัน: 3 ปีแรกสร้างกฎ, 2 ปีหลังทดสอบ
SPLIT_H = pd.Timestamp("2025-12-16", tz="UTC")  # รายชั่วโมง: ปีแรก / ปีหลัง


def simulate(sig, o, h, l, c, sl, max_hold):
    n, out, idx, k = len(c), [], np.flatnonzero(sig), 0
    while k < len(idx):
        i = idx[k]; e = i + 1
        if e >= n:
            break
        px = o[e]
        if not np.isfinite(px) or px <= 0:
            k += 1; continue
        tgt, stp = px * (1 + TARGET), px * (1 - sl)
        res, last = None, min(n - 1, e + max_hold)
        for j in range(e, last + 1):
            if l[j] <= stp:
                res = ((min(o[j], stp) if j > e else stp) / px - 1, j - e + 1, "L"); break
            if h[j] >= tgt:
                res = ((max(o[j], tgt) if j > e else tgt) / px - 1, j - e + 1, "W"); break
        if res is None:
            if last - e < max_hold:
                break
            res = (c[last] / px - 1, last - e + 1, "T"); j = last
        out.append((*res, e))
        k = max(np.searchsorted(idx, j + 1), k + 1)
    return out


def atr_pct(df, n=14):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean() / df["Close"] * 100


def regime_series():
    """ตลาดขาขึ้น = ดัชนีปิดเหนือ EMA200 (สหรัฐฯ ใช้ S&P500, ไทยใช้ SET)"""
    out = {}
    try:
        sp = C.download_prices(["^GSPC"]).get("^GSPC")
        out["US"] = sp["Close"] > C.ema(sp["Close"], 200)
    except Exception as e:
        print("regime US:", e)
    try:
        st = C.fetch_th_indexes(["SET.INDEX"]).get("SET.INDEX")
        out["TH"] = st["Close"] > C.ema(st["Close"], 200)
    except Exception as e:
        print("regime TH:", e)
    return out


def daily_rules(df, reg):
    ind = C.indicators(df)
    c, v = df["Close"], df["Volume"]
    m, s, r = ind["macd"], ind["msig"], ind["rsi"]
    cross = (m > s) & (m.shift(1) <= s.shift(1))
    w = weekly_features(df)
    w_up = w["w_macd_up"] & w["w_rsi"].between(50, 70)
    atr = atr_pct(df)
    hi_vol = atr >= 2.5
    very_vol = atr >= 3.5
    above200 = c > ind["ema200"]
    dip = (r.rolling(5).min() <= 45)                            # RSI วันเคยย่อลง ≤45 ใน 5 วัน
    pull = w_up & above200 & dip & cross                          # ย่อในขาขึ้น แล้ว MACD วันตัดขึ้น
    brk = (c > df["High"].shift(1).rolling(20).max()) & (v > 1.5 * v.rolling(20).mean())
    breakout = brk & w_up
    not_ext = (c / ind["ema50"] - 1) <= 0.05
    near0 = ((m / c * 100).abs() <= 0.5).rolling(5, min_periods=1).max().astype(bool)
    shot = near0 & r.between(60, 72) & (m > s)
    reg_ok = reg.reindex(df.index, method="ffill").fillna(False) if reg is not None else pd.Series(True, index=df.index)
    valid = ind["ema200"].notna() & atr.notna()
    R = {
        "B0 ทุกวัน": valid,
        "B1 ทุกวัน + ATR≥2.5%": hi_vol,
        "B2 ทุกวัน + ATR≥3.5%": very_vol,
        "B3 ทุกวัน + ตลาดขาขึ้น": reg_ok,
        "P1 ย่อในขาขึ้น: W ขึ้น + >EMA200 + RSI วันเคย≤45 + MACD วันตัดขึ้น": pull,
        "P2 P1 + ATR≥2.5%": pull & hi_vol,
        "P3 P2 + ตลาดขาขึ้น": pull & hi_vol & reg_ok,
        "K1 เบรกเอาต์ 20 วัน + วอลุ่ม 1.5x + W ขึ้น": breakout,
        "K2 K1 + ATR≥2.5%": breakout & hi_vol,
        "K3 K2 + ตลาดขาขึ้น": breakout & hi_vol & reg_ok,
        "N1 MACD วันตัดขึ้น + W ขึ้น + ห่าง EMA50 ≤5%": cross & w_up & not_ext,
        "N2 N1 + ATR≥2.5%": cross & w_up & not_ext & hi_vol,
        "N3 N2 + ตลาดขาขึ้น": cross & w_up & not_ext & hi_vol & reg_ok,
        "S1 Shot วัน (MACD แตะ0 + RSI 60-72)": shot,
        "S3 S1 + ATR≥2.5%": shot & hi_vol,
        "S4 S3 + ตลาดขาขึ้น": shot & hi_vol & reg_ok,
    }
    R = {k: (x & valid).fillna(False).values for k, x in R.items()}
    flags = pd.DataFrame({"d_trend": above200 & (m > s), "w_ok": w_up, "hi_vol": hi_vol, "reg": reg_ok,
                          "dip": dip}, index=df.index).shift(1)
    return R, flags


def hourly_rules(hdf, fl):
    hi = C.indicators(hdf)
    m, s, r = hi["macd"], hi["msig"], hi["rsi"]
    cross = (m > s) & (m.shift(1) <= s.shift(1))
    rising = m > m.shift(3)
    dates = hdf.index.tz_convert(None).normalize()
    f = fl.reindex(dates, method="ffill"); f.index = hdf.index
    f = f.fillna(False).astype(bool)
    h5 = cross & rising & r.between(50, 70) & f["d_trend"] & f["w_ok"]
    R = {
        "H5 ชม. MACD ตัดขึ้น + RSI ชม.50-70 + วัน/สัปดาห์ขาขึ้น": h5,
        "H6 H5 + ATR วัน≥2.5%": h5 & f["hi_vol"],
        "H7 H6 + ตลาดขาขึ้น": h5 & f["hi_vol"] & f["reg"],
        "H8 H5 + RSI วันเคยย่อ≤45 (ซื้อตอนย่อ)": h5 & f["dip"],
        "H9 H8 + ATR วัน≥2.5%": h5 & f["dip"] & f["hi_vol"],
    }
    return {k: (x & r.notna() & m.notna()).fillna(False).values for k, x in R.items()}


def summ(tr):
    if not tr:
        return None
    r = np.array([t[0] for t in tr]); d = np.array([t[1] for t in tr]); o = np.array([t[2] for t in tr])
    return {"n": int(len(r)), "win": round(float((o == "W").mean() * 100), 1), "avg": round(float(r.mean() * 100), 2),
            "med_win_bars": int(np.median(d[o == "W"])) if (o == "W").any() else None}


def main():
    t0 = time.time()
    markets = {}
    for key in MARKETS:
        try:
            for t in C.get_universe(key):
                markets.setdefault(t, set()).add(key)
        except Exception as e:
            print(key, e)
    data = C.download_prices(list(markets))
    regs = regime_series()
    print(f"ได้ {len(data)} ตัว, regime {list(regs)} ({time.time() - t0:.0f}s)")
    acc, flags = {}, {}
    for t, df in data.items():
        if len(df) < 400 or t.startswith("^"):
            continue
        reg = regs.get("TH") if t.endswith(".BK") else regs.get("US") if "." not in t else None
        try:
            R, fl = daily_rules(df, reg)
        except Exception as e:
            print("ข้าม", t, e); continue
        flags[t] = fl
        o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
        dates = df.index
        for name, sig in R.items():
            for sl in STOPS:
                for tr in simulate(sig, o, h, l, c, sl, MAX_D):
                    per = "สร้างกฎ" if dates[tr[3]] < SPLIT_D else "ทดสอบจริง"
                    for rg in ("ทั้งหมด", region(t)):
                        for p in ("รวม", per):
                            acc.setdefault((name, sl, rg, p), []).append(tr)
    print(f"รายวันเสร็จ ({time.time() - t0:.0f}s)")
    hourly = C.download_hourly([t for t in flags if markets.get(t, set()) & HOURLY_MKTS], period="730d")
    for t, hdf in hourly.items():
        try:
            R = hourly_rules(hdf, flags[t])
        except Exception as e:
            print("ข้ามชม.", t, e); continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        for name, sig in R.items():
            for sl in STOPS:
                for tr in simulate(sig, o, h, l, c, sl, MAX_H):
                    per = "สร้างกฎ" if hdf.index[tr[3]] < SPLIT_H else "ทดสอบจริง"
                    for rg in ("ทั้งหมด", region(t)):
                        for p in ("รวม", per):
                            acc.setdefault((name, sl, rg, p), []).append(tr)
    print(f"รายชั่วโมงเสร็จ ({time.time() - t0:.0f}s)")
    for (name, sl, rg, p), tr in sorted(acc.items()):
        sm = summ(tr)
        if sm:
            print("BT2|" + json.dumps({"s": name, "stop": sl, "reg": rg, "per": p, **sm}, ensure_ascii=False))


if __name__ == "__main__":
    main()
