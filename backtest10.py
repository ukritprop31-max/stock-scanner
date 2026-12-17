# -*- coding: utf-8 -*-
"""
Backtest รอบ 10: หุ้นแกว่งแรง + วิ่งแรง (MV) ถือยาว 1 ปี — รอจังหวะ 1 ชม. / 4 ชม. / รายวัน ก่อนเข้า ดีกว่าซื้อทันทีไหม
สัญญาณ MV (สิ้นเดือน): โมเมนตัม 12-1 เดือน 20% บน + ATR 20% บน (ในตลาดเดียวกัน) + เหนือ EMA200 และ EMA200 ชี้ขึ้น
หลังสัญญาณ รอได้ไม่เกิน 21 วันทำการ แล้วเข้าที่ราคาเปิดแท่งชั่วโมงถัดไป เมื่อ:
  A    ซื้อทันที (แท่งชั่วโมงแรกหลังสิ้นเดือน) = ตัวเทียบ
  D1   รายวัน: MACD > 0 และ RSI 45–70
  D4   รายวัน + 4 ชม.: MACD > 0 และ RSI 45–70
  ALL  1 ชม. + 4 ชม. + รายวัน: MACD > 0 และ RSI 45–70
  ALLm 1 ชม. + 4 ชม. + รายวัน: MACD > 0 และ RSI-based MA 45–70
  ALLs 1 ชม. + 4 ชม. + รายวัน: Signal > 0 และ RSI-based MA 45–70
  DIP  รายวัน MACD > 0 แต่ RSI ชม. < 40 (ซื้อตอนย่อสั้นๆ ในขาขึ้น)
รายวันใช้ค่าของวันก่อนหน้า (ปิดแล้ว), 4 ชม. ใช้แท่งที่ปิดแล้ว (ไม่ดูอนาคต)
ผลถือ 365 วันปฏิทินจากวันเข้า: แตะ +60% / แตะ +10% / ลง −30% ก่อนแตะ +60% / ผลตอบแทนครบปี
บรรทัด "BT10|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS, HOURLY_MKTS

WAIT = 21
METHODS = ["A", "D1", "D4", "ALL", "ALLm", "ALLs", "DIP"]


def mv_signals(daily):
    rows = []
    for t, df in daily.items():
        if len(df) < 300:
            continue
        c, h, l = df["Close"], df["High"], df["Low"]
        e200 = C.ema(c, 200)
        pc = c.shift(1)
        tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
        f = pd.DataFrame({"t1": (c > e200) & (e200 > e200.shift(20)),
                          "mom": c.shift(21) / c.shift(252) - 1,
                          "atr": tr.rolling(14).mean() / c * 100})
        f = f[f.index >= "2023-06-01"]
        f = f.groupby(f.index.to_period("M")).tail(1)
        f["t"], f["reg"] = t, region(t)
        rows.append(f)
    A = pd.concat(rows).dropna()
    A["mon"] = A.index.to_period("M")
    A["momr"] = A.groupby(["reg", "mon"])["mom"].rank(pct=True)
    A["atrr"] = A.groupby(["reg", "mon"])["atr"].rank(pct=True)
    S = A[(A["momr"] >= 0.8) & (A["atrr"] >= 0.8) & A["t1"].astype(bool)]
    out = {}
    for d, r in S.iterrows():
        out.setdefault(r["t"], []).append(pd.Timestamp(d))
    return out


def tf_flags(close):
    """คืน (macd>0, signal>0, rsi, rsima) ของซีรีส์ราคา"""
    df = pd.DataFrame({"Close": close, "Open": close, "High": close, "Low": close, "Volume": 0.0})
    ind = C.indicators(df)
    return ind["macd"] > 0, ind["msig"] > 0, ind["rsi"], ind["rsima"]


def main():
    t0 = time.time()
    markets = {}
    for key in MARKETS:
        try:
            for t in C.get_universe(key):
                markets.setdefault(t, set()).add(key)
        except Exception as e:
            print(key, e)
    tickers = [t for t in markets if not t.startswith("^")]
    daily = C.download_prices(tickers)
    sig = mv_signals(daily)
    hts = [t for t in sig if markets.get(t, set()) & HOURLY_MKTS]
    hourly = C.download_hourly(hts, period="730d")
    print(f"รายวัน {len(daily)} · มีสัญญาณ MV {len(sig)} ตัว · รายชั่วโมง {len(hourly)} ตัว ({time.time() - t0:.0f}s)")
    acc, cnt = {}, {}
    for t, hdf in hourly.items():
        if len(hdf) < 300:
            continue
        idx = hdf.index.tz_convert(None)
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        hd = idx.normalize()
        # 1 ชม.
        m1, s1, r1, rm1 = tf_flags(hdf["Close"].reset_index(drop=True))
        # 4 ชม.: แบ่งแท่งชั่วโมงในวันเดียวกันทีละ 4 แท่งนับจากเปิดตลาด
        pos = pd.Series(np.arange(len(hdf)))
        k = pos.groupby(hd.values).cumcount().values // 4
        grp = pd.Series(list(zip(hd.values, k)))
        last_pos = pos.groupby(grp).max()
        c4 = pd.Series(c[last_pos.values])
        m4, s4, r4, rm4 = tf_flags(c4)
        to4 = pd.Series(np.nan, index=range(len(hdf)))
        to4.iloc[last_pos.values] = np.arange(len(last_pos))
        to4 = to4.ffill()
        def map4(x):
            v = x.values
            return np.array([v[int(i)] if not np.isnan(i) else np.nan for i in to4.values], dtype=float)
        M4, S4, R4, RM4 = map4(m4.astype(float)), map4(s4.astype(float)), map4(r4), map4(rm4)
        # รายวัน: ค่าวันก่อนหน้า
        dfd = daily[t]
        md, sd, rd, rmd = tf_flags(dfd["Close"].reset_index(drop=True))
        dd_ = pd.DataFrame({"m": md.values.astype(float), "s": sd.values.astype(float), "r": rd.values, "rm": rmd.values},
                           index=dfd.index.normalize()).shift(1)
        DD = dd_.reindex(hd, method="ffill")
        MD, SD, RD, RMD = DD["m"].values, DD["s"].values, DD["r"].values, DD["rm"].values
        M1, S1, R1, RM1 = m1.values.astype(float), s1.values.astype(float), r1.values, rm1.values
        inr = lambda x: (x >= 45) & (x <= 70)
        cond = {
            "D1": (MD == 1) & inr(RD),
            "D4": (MD == 1) & inr(RD) & (M4 == 1) & inr(R4),
            "ALL": (MD == 1) & inr(RD) & (M4 == 1) & inr(R4) & (M1 == 1) & inr(R1),
            "ALLm": (MD == 1) & inr(RMD) & (M4 == 1) & inr(RM4) & (M1 == 1) & inr(RM1),
            "ALLs": (SD == 1) & inr(RMD) & (S4 == 1) & inr(RM4) & (S1 == 1) & inr(RM1),
            "DIP": (MD == 1) & (R1 < 40),
        }
        days = np.unique(hd.values)
        rg = region(t)
        busy = {m: np.datetime64("1900-01-01") for m in METHODS}
        for d in sig.get(t, []):
            d64 = np.datetime64(d.normalize())
            start = np.searchsorted(hd.values, d64, side="right")
            di = np.searchsorted(days, d64, side="right")
            if start >= len(c) - 1 or di + WAIT >= len(days):
                continue
            end = np.searchsorted(hd.values, days[di + WAIT], side="left")
            ents = {"A": start}
            for m, cd in cond.items():
                w = np.nonzero(cd[start:end])[0]
                if len(w) and start + w[0] + 1 < len(c):
                    ents[m] = start + w[0] + 1
            base = None
            for m in METHODS:
                e = ents.get(m)
                key = (m, rg)
                cnt.setdefault(key, [0, 0])
                cnt[key][0] += 1
                if e is None:
                    continue
                cnt[key][1] += 1
                te = idx[e]
                if np.datetime64(te) <= busy[m]:
                    continue
                tx = te + pd.Timedelta(days=365)
                if tx > idx[-1]:
                    continue
                ex = np.searchsorted(idx.values, np.datetime64(tx), side="right") - 1
                px = o[e]
                hh, ll = h[e:ex + 1], l[e:ex + 1]
                up = np.nonzero(hh >= px * 1.6)[0]; dn = np.nonzero(ll <= px * 0.7)[0]
                up10 = np.nonzero(hh >= px * 1.1)[0]
                rec = {"hit60": len(up) > 0, "hit10": len(up10) > 0,
                       "dd30": len(dn) > 0 and (len(up) == 0 or dn[0] < up[0]),
                       "ret": c[ex] / px - 1, "vsA": None}
                if m == "A":
                    base = px
                elif base:
                    rec["vsA"] = px / base - 1
                busy[m] = np.datetime64(tx)
                for g in ("ทั้งหมด", rg):
                    acc.setdefault((m, g), []).append(rec)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for (m, g), rs in sorted(acc.items()):
        R = pd.DataFrame(rs)
        cc = cnt.get((m, g)) if g != "ทั้งหมด" else [sum(v[0] for (mm, _), v in cnt.items() if mm == m),
                                                      sum(v[1] for (mm, _), v in cnt.items() if mm == m)]
        print("BT10|" + json.dumps({"m": m, "reg": g, "n": len(R),
                                    "fill": round(cc[1] / cc[0] * 100, 1) if cc and cc[0] else None,
                                    "hit60": round(R["hit60"].mean() * 100, 1), "hit10": round(R["hit10"].mean() * 100, 1),
                                    "dd30": round(R["dd30"].mean() * 100, 1),
                                    "med": round(R["ret"].median() * 100, 1), "avg": round(R["ret"].mean() * 100, 1),
                                    "loss": round((R["ret"] < 0).mean() * 100, 1),
                                    "vsA": round(R["vsA"].dropna().mean() * 100, 2) if R["vsA"].notna().any() else None},
                                   ensure_ascii=False))


if __name__ == "__main__":
    main()
