# -*- coding: utf-8 -*-
"""
Backtest รอบ 9: ถือยาว 1 ปี — เงื่อนไขไหนให้โอกาสกำไร >60% ภายใน 1 ปีสูงสุด แล้วคัดหุ้นที่เข้าเงื่อนไขวันนี้
ข้อมูลรายวันย้อนหลัง 10 ปี, จุดเริ่มทุกสิ้นเดือน
ผลลัพธ์ที่วัด (ถือ 252 วันทำการ):
  hit10   ระหว่างปีราคาสูงสุดแตะ +10% จากราคาซื้อ
  y10     ครบ 1 ปีแล้วกำไร >10%
  ret     ผลตอบแทนครบ 1 ปี
  dd20    ราคาลงถึง −20% ก่อนแตะ +10%
เงื่อนไข (ทุกตัวต้องมีข้อมูล ≥ 300 วัน):
  ALL  ทุกหุ้น (ตัวเทียบ)
  T1   เหนือ EMA200 และ EMA200 ชี้ขึ้น (สูงกว่า 20 วันก่อน)
  T2   T1 + เหนือ EMA800 (ต้องมีข้อมูล ≥ 800 วัน)
  T3   T2 + รายสัปดาห์ MACD > Signal และ RSI(W) 50–70
  M1   โมเมนตัม 12-1 เดือน ติด 20% บนของตลาดเดียวกันในเดือนนั้น
  M2   M1 + T1
  M3   M2 + ATR ต่ำกว่ามัธยฐาน (ผันผวนน้อย)
  H1   T1 + ห่างจุดสูงสุด 52 สัปดาห์ไม่เกิน 10%
  R1   T1 + RSI-based MA > 70 (เงื่อนไขเดิมของเว็บ)
  P1   T1 + ย่อจากจุดสูงสุด 52 สัปดาห์ 15–30% (ซื้อตอนย่อในขาขึ้น)
บรรทัด "BT9|" = สถิติ, "NOW|" = หุ้นที่เข้าเงื่อนไขวันนี้
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS

H = 252
UP, DN = 1.60, 0.70


def features(t, df):
    c, h, l = df["Close"], df["High"], df["Low"]
    ind = C.indicators(df)
    e200, e800 = ind["ema200"], C.ema(c, 800)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean() / c * 100
    wk = C.weekly(df)
    wi = C.indicators(wk)
    wup = ((wi["macd"] > wi["msig"]) & wi["rsi"].between(50, 70)).reindex(df.index, method="ffill")
    hi52 = h.rolling(252).max()
    f = pd.DataFrame({
        "c": c, "t1": (c > e200) & (e200 > e200.shift(20)), "a800": c > e800,
        "wup": wup.fillna(False), "mom": c.shift(21) / c.shift(252) - 1, "atr": atr,
        "dhi": 1 - c / hi52, "rsima": ind["rsima"],
    })
    f["n"] = np.arange(len(df))
    # ผลลัพธ์ล่วงหน้า 1 ปี
    hv, lv, cv = h.values, l.values, c.values
    n = len(df)
    hit = np.full(n, np.nan); dd = np.full(n, np.nan); ret = np.full(n, np.nan)
    for i in range(n - H):
        p = cv[i]
        hh = hv[i + 1:i + 1 + H]; ll = lv[i + 1:i + 1 + H]
        up = np.argmax(hh >= p * UP) if (hh >= p * UP).any() else None
        dn = np.argmax(ll <= p * DN) if (ll <= p * DN).any() else None
        hit[i] = up is not None
        dd[i] = dn is not None and (up is None or dn < up)
        ret[i] = cv[i + H] / p - 1
    f["hit"], f["dd"], f["ret"] = hit, dd, ret
    return f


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
    tickers = [t for t in markets if not t.startswith("^")]
    data = C.download_prices(tickers)
    print(f"รายวัน {len(data)} ตัว ({time.time() - t0:.0f}s)")
    rows, now = [], []
    for t, df in data.items():
        if len(df) < 300:
            continue
        try:
            f = features(t, df)
        except Exception as e:
            print("ข้าม", t, e)
            continue
        f["t"], f["reg"] = t, region(t)
        f["th"] = "theme" in markets.get(t, set())
        f["ok800"] = f["n"] >= 800
        me = f[(f["n"] >= 260)].groupby(f.index[f["n"] >= 260].to_period("M")).tail(1)
        rows.append(me)
        last = f.iloc[-1:].copy()
        now.append(last)
    A = pd.concat(rows)
    A["mon"] = A.index.to_period("M")
    A["momr"] = A.groupby(["reg", "mon"])["mom"].rank(pct=True)
    A["atrr"] = A.groupby(["reg", "mon"])["atr"].rank(pct=True)
    A["momr"] = A.groupby(["reg", "mon"])["mom"].rank(pct=True)
    N = pd.concat(now)
    N["momr"] = N.groupby("reg")["mom"].rank(pct=True)
    N["atrr"] = N.groupby("reg")["atr"].rank(pct=True)

    def rules(X):
        t1 = X["t1"].astype(bool)
        m1, m10 = X["momr"] >= 0.8, X["momr"] >= 0.9
        v20, v30 = X["atrr"] >= 0.8, X["atrr"] >= 0.7
        th = X["th"].astype(bool)
        return {
            "ALL": pd.Series(True, index=X.index), "T1": t1, "M1": m1 & t1, "M10": m10 & t1,
            "V1": v20, "V2": v20 & t1, "MV": m1 & v20 & t1, "MV10": m10 & v30 & t1,
            "H2": t1 & (X["dhi"] <= 0.05) & v30, "P2": t1 & X["dhi"].between(0.15, 0.30) & v30,
            "R2": t1 & (X["rsima"] > 70) & v30,
            "TH": th, "TH1": th & t1, "THM": th & t1 & m1, "THP": th & t1 & X["dhi"].between(0.15, 0.30),
        }

    B = A[A["hit"].notna()]
    print(f"จุดเริ่มที่มีผล 1 ปีครบ {len(B)} ({B.index.min().date()} – {B.index.max().date()})  ({time.time() - t0:.0f}s)")
    R = rules(B)
    per = np.where(B.index < pd.Timestamp("2021-01-01"), "2559-2563", np.where(B.index < pd.Timestamp("2023-01-01"), "2564-2565", "2566-2568"))
    for name, m in R.items():
        for g in ["ทั้งหมด", "สหรัฐฯ", "ไทย", "อื่นๆ"]:
            for p in ["รวม", "2559-2563", "2564-2565", "2566-2568"]:
                sel = m & ((B["reg"] == g) if g != "ทั้งหมด" else True) & ((per == p) if p != "รวม" else True)
                x = B[sel]
                if len(x) < 30:
                    continue
                print("BT9|" + json.dumps({"r": name, "reg": g, "per": p, "n": int(len(x)),
                                           "hit": round(float(x["hit"].mean() * 100), 1),
                                           "yend": round(float((x["ret"] > UP - 1).mean() * 100), 1),
                                           "loss": round(float((x["ret"] < 0).mean() * 100), 1),
                                           "med": round(float(x["ret"].median() * 100), 1),
                                           "avg": round(float(x["ret"].mean() * 100), 1),
                                           "ddfirst": round(float(x["dd"].mean() * 100), 1)}, ensure_ascii=False))
    # หุ้นที่เข้าเงื่อนไขวันนี้
    pe = C.load_pe()
    RN = rules(N)
    for name in ["MV", "MV10", "P2", "THM", "THP", "H2"]:
        x = N[RN[name]].sort_values("mom", ascending=False)
        for t, r in x.iterrows():
            rec = pe.get(r["t"]) or {}
            print("NOW|" + json.dumps({"r": name, "t": r["t"], "nm": C.NAMES.get(r["t"], ""), "reg": r["reg"],
                                       "c": round(float(r["c"]), 2), "mom": round(float(r["mom"] * 100), 1),
                                       "momr": round(float(r["momr"]), 2), "atr": round(float(r["atr"]), 2),
                                       "dhi": round(float(r["dhi"] * 100), 1), "date": str(t.date()),
                                       "pe": round(r["c"] / rec["eq"], 1) if rec.get("eq") else None,
                                       "mk": sorted(markets.get(r["t"], []))}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
