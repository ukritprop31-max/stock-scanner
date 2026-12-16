# -*- coding: utf-8 -*-
"""
Backtest: เป้ากำไร +10% ต่อรอบ — เทียบสัญญาณ MACD / RSI / EMA หลายกรอบเวลา (ชั่วโมง / วัน / สัปดาห์)

กติกา (เหมือนกันทุกกลยุทธ์):
- เกิดสัญญาณตอนปิดแท่ง -> เข้าซื้อราคาเปิดของแท่งถัดไป
- ขายเมื่อราคาแตะ +10% (ชนะ)  หรือแตะจุดตัดขาดทุน (แพ้)  หรือครบ 60 วันทำการ ขายราคาปิด (หมดเวลา)
- ถ้าแท่งเดียวกันแตะทั้งเป้าและจุดตัดขาดทุน ให้นับว่าแพ้ (มองแง่ร้ายไว้ก่อน)
- ถือได้ทีละ 1 รอบต่อหุ้น, ไม่คิดค่าคอม/ภาษี
- ค่ารายสัปดาห์ใช้แท่งสัปดาห์ที่ "ปิดแล้ว" เท่านั้น (ไม่แอบดูอนาคต)
ผลพิมพ์ใน log บรรทัดขึ้นต้น "BT|" และบันทึก site/data/backtest.json
"""
import json
import os
import time

import numpy as np
import pandas as pd

import scanner_core as C

TARGET = 0.10
STOPS = [0.05, 0.07, 0.10]
MAX_HOLD_D = 60          # วันทำการ
MAX_HOLD_H = 400         # แท่งชั่วโมง (~60 วันทำการ)
MARKETS = ["theme", "set100", "thai_dr", "nasdaq100", "sp500", "csi300", "hangseng", "dax", "ftse100"]
HOURLY_MKTS = {"theme", "set100", "thai_dr", "nasdaq100"}


# ---------------------------------------------------------------------------
def simulate(sig, o, h, l, c, sl, max_hold):
    """คืนรายการรอบเทรด: (ผลตอบแทน, จำนวนแท่งที่ถือ, ผล 'W'/'L'/'T')"""
    n = len(c)
    out = []
    i = 0
    idx = np.flatnonzero(sig)
    k = 0
    while k < len(idx):
        i = idx[k]
        e = i + 1
        if e >= n:
            break
        px = o[e]
        if not np.isfinite(px) or px <= 0:
            k += 1
            continue
        tgt, stp = px * (1 + TARGET), px * (1 - sl)
        res = None
        last = min(n - 1, e + max_hold)
        for j in range(e, last + 1):
            if l[j] <= stp:                                   # แตะจุดตัดขาดทุน (เช็กก่อน = แง่ร้าย)
                ex = min(o[j], stp) if j > e else stp
                res = (ex / px - 1, j - e + 1, "L")
                break
            if h[j] >= tgt:                                   # แตะเป้า
                ex = max(o[j], tgt) if j > e else tgt
                res = (ex / px - 1, j - e + 1, "W")
                break
        if res is None:
            if last - e < max_hold:                           # ข้อมูลไม่พอจนจบรอบ -> ไม่นับ
                break
            res = (c[last] / px - 1, last - e + 1, "T")
            j = last
        out.append(res)
        nxt = np.searchsorted(idx, j + 1)                     # รอบถัดไปหลังขายแล้วเท่านั้น
        k = max(nxt, k + 1)
    return out


def rolling_slope(s, n):
    x = np.arange(n) - (n - 1) / 2
    sxx = (x ** 2).sum()
    return s.rolling(n).apply(lambda y: float(np.dot(x, y - y.mean()) / sxx), raw=True)


def weekly_features(df):
    """ค่ารายสัปดาห์ แล้ววางกลับลงแกนรายวัน (วันกลางสัปดาห์จะเห็นแค่สัปดาห์ก่อนหน้าที่ปิดแล้ว)"""
    wk = C.weekly(df)
    wi = C.indicators(wk)
    f = pd.DataFrame(index=wk.index)
    f["w_macd_up"] = wi["macd"] > wi["msig"]
    f["w_rsi"] = wi["rsi"]
    f["w_rsi_slope"] = rolling_slope(wi["rsi"], 20)
    f["w_macd_slope"] = rolling_slope(wi["macd"] / wk["Close"] * 100, 20)
    f["w_macd_near0"] = (wi["macd"] / wk["Close"] * 100).abs() <= 0.5
    f["w_near0_recent"] = f["w_macd_near0"].rolling(5, min_periods=1).max().astype(bool)
    return f.reindex(df.index, method="ffill")


def daily_signals(df):
    ind = C.indicators(df)
    c = df["Close"]
    m, s, r = ind["macd"], ind["msig"], ind["rsi"]
    cross = (m > s) & (m.shift(1) <= s.shift(1))
    w = weekly_features(df)
    near0 = ((m / c * 100).abs() <= 0.5).rolling(5, min_periods=1).max().astype(bool)
    above200 = c > ind["ema200"]
    ribbon = (ind["ema12"] > ind["ema26"]) & (ind["ema26"] > ind["ema50"])
    above50 = c > ind["ema50"]
    rsi_ok = r.between(50, 70)
    w_ok = w["w_macd_up"] & w["w_rsi"].between(50, 70)
    valid = ind["ema200"].notna() & ind["rsima"].notna()
    S = {
        "B0 ทุกวัน (เทียบฐาน)": valid,
        "D1 MACD วัน ตัดขึ้น": cross,
        "D2 D1 + RSI วัน 50-70": cross & rsi_ok,
        "D3 D2 + ราคา > EMA200": cross & rsi_ok & above200,
        "D4 D3 + EMA12>26>50": cross & rsi_ok & above200 & ribbon,
        "D5 D2 + ราคา > EMA50": cross & rsi_ok & above50,
        "W1 D1 + สัปดาห์ MACD>Sig & RSI 50-70": cross & w_ok,
        "W2 W1 + RSI วัน 50-70 + > EMA200": cross & w_ok & rsi_ok & above200,
        "W3 W2 + EMA12>26>50": cross & w_ok & rsi_ok & above200 & ribbon,
        "S1 Shot วัน: MACD แตะ 0 + RSI 60-72": near0 & r.between(60, 72) & (m > s),
        "S2 Shot สัปดาห์: MACD(W) แตะ 0 + RSI(W) 48-70 + D1": w["w_near0_recent"] & w["w_rsi"].between(48, 70) & cross,
        "R1 RSI-MA วัน > 70 + MACD>Sig": (ind["rsima"] > 70) & (m > s),
        "L1 ความชัน(W) RSI>=0.8 & MACD>=0.15 + D1": (w["w_rsi_slope"] >= 0.8) & (w["w_macd_slope"] >= 0.15) & w["w_macd_up"] & cross,
        "L2 L1 + > EMA200": (w["w_rsi_slope"] >= 0.8) & (w["w_macd_slope"] >= 0.15) & w["w_macd_up"] & cross & above200,
    }
    S = {k: (v & valid).fillna(False).values for k, v in S.items()}
    # ค่ารายวันของ "เมื่อวาน" สำหรับใช้กรองสัญญาณรายชั่วโมง (ไม่แอบดูอนาคต)
    daily_flags = pd.DataFrame({"d_trend": (above200 & (m > s)), "w_ok": w_ok, "ribbon": ribbon}, index=df.index).shift(1)
    return S, daily_flags


def hourly_signals(hdf, daily_flags):
    hi = C.indicators(hdf)
    m, s, r = hi["macd"], hi["msig"], hi["rsi"]
    cross = (m > s) & (m.shift(1) <= s.shift(1))
    rising = m > m.shift(3)
    base = cross & rising & r.between(60, 75)
    base2 = cross & rising & r.between(50, 70)
    dates = hdf.index.tz_convert(None).normalize()
    fl = daily_flags.reindex(dates, method="ffill")
    fl.index = hdf.index
    fl = fl.fillna(False).astype(bool)
    valid = r.notna() & m.notna()
    S = {
        "H1 ชม.: MACD ตัดขึ้น+ชัน, RSI 60-75": base,
        "H2 H1 + วัน: > EMA200 & MACD>Sig": base & fl["d_trend"],
        "H3 H2 + สัปดาห์ MACD>Sig & RSI 50-70": base & fl["d_trend"] & fl["w_ok"],
        "H4 H3 + EMA12>26>50 (วัน)": base & fl["d_trend"] & fl["w_ok"] & fl["ribbon"],
        "H5 ชม. RSI 50-70 + วัน/สัปดาห์ แบบ H3": base2 & fl["d_trend"] & fl["w_ok"],
    }
    return {k: (v & valid).fillna(False).values for k, v in S.items()}


def summarize(trades):
    if not trades:
        return None
    r = np.array([t[0] for t in trades])
    d = np.array([t[1] for t in trades])
    o = np.array([t[2] for t in trades])
    return {"n": int(len(r)), "win": round(float((o == "W").mean() * 100), 1),
            "loss": round(float((o == "L").mean() * 100), 1), "timeout": round(float((o == "T").mean() * 100), 1),
            "avg": round(float(r.mean() * 100), 2), "med_bars_win": int(np.median(d[o == "W"])) if (o == "W").any() else None,
            "med_bars": int(np.median(d))}


def region(t):
    if t.endswith(".BK"):
        return "ไทย"
    if "." not in t:
        return "สหรัฐฯ"
    return "อื่นๆ"


# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    markets = {}
    for key in MARKETS:
        try:
            for t in C.get_universe(key):
                markets.setdefault(t, set()).add(key)
        except Exception as e:
            print(f"{key}: {e}")
    tickers = list(markets)
    print(f"รวม {len(tickers)} ตัว — ดึงราคารายวัน 5 ปี")
    data = C.download_prices(tickers)
    print(f"ได้ {len(data)} ตัว ({time.time() - t0:.0f}s)")

    res = {}          # (กลยุทธ์, stop, ภูมิภาค) -> trades
    flags = {}
    for t, df in data.items():
        if len(df) < 400:
            continue
        try:
            S, fl = daily_signals(df)
        except Exception as e:
            print(f"ข้าม {t}: {e}")
            continue
        flags[t] = fl
        o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
        for name, sig in S.items():
            for sl in STOPS:
                tr = simulate(sig, o, h, l, c, sl, MAX_HOLD_D)
                for reg in ("ทั้งหมด", region(t)):
                    res.setdefault((name, sl, reg), []).extend(tr)
    print(f"รายวันเสร็จ ({time.time() - t0:.0f}s)")

    htick = [t for t in flags if markets.get(t, set()) & HOURLY_MKTS]
    hourly = C.download_hourly(htick, period="730d")
    for t, hdf in hourly.items():
        try:
            S = hourly_signals(hdf, flags[t])
        except Exception as e:
            print(f"ข้ามชม. {t}: {e}")
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        for name, sig in S.items():
            for sl in STOPS:
                tr = simulate(sig, o, h, l, c, sl, MAX_HOLD_H)
                for reg in ("ทั้งหมด", region(t)):
                    res.setdefault((name, sl, reg), []).extend(tr)
    print(f"รายชั่วโมงเสร็จ ({time.time() - t0:.0f}s)")

    out = []
    for (name, sl, reg), tr in sorted(res.items(), key=lambda x: (x[0][2], x[0][1], x[0][0])):
        sm = summarize(tr)
        if sm:
            row = {"strategy": name, "stop": sl, "region": reg, **sm}
            out.append(row)
            print("BT|" + json.dumps(row, ensure_ascii=False))
    os.makedirs(os.path.join("site", "data"), exist_ok=True)
    with open(os.path.join("site", "data", "backtest.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "target": TARGET,
                   "max_hold_days": MAX_HOLD_D, "rows": out}, f, ensure_ascii=False)
    print(f"เสร็จทั้งหมด {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
