# -*- coding: utf-8 -*-
"""
Backtest รอบ 30: เอา MACD Signal > 0 ของกราฟ 1 ชม. / 2 ชม. / 4 ชม. / รายวัน มาช่วยกรองชุดที่ดีที่สุด (ข้อมูลรายชั่วโมง ~2 ปี)
ชุดฐาน (สัญญาณตอนปิดตลาด, ดูสถานะรายชั่วโมงของแท่งสุดท้ายในวันนั้น):
  W80   : RSI-MA>70 + ชอตรายวัน + ATR 3–5% → ซื้อราคาเปิดวันถัดไป · +5%/−15%
  W75L3 : RSI-MA>75 + ชอตรายวัน + ATR 3–5% → ตั้งซื้อ −3% ภายใน 5 วัน · +5%/−10%
  SQZ   : ชอตรายวัน + ATR 2–3% + ATR บีบ → ตั้งซื้อ −5% ภายใน 5 วัน · +5%/−10%
  BKSD  : เบรกเอาต์ + ชอตรายวัน → ตั้งซื้อราคาปิดวันเบรก ภายใน 5 วัน · +10%/−10%
ตัวกรอง: ไม่กรอง / Signal>0 ของ 1h, 2h, 4h, ทั้ง 3 กรอบ / Signal<0 ของ 1h, 4h (เทียบ) / MACD>Signal 1h
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS
from backtest19 import conds

SETS = {"W80": (0.0, 0.05, 0.15), "W75L3": (3.0, 0.05, 0.10), "SQZ": (5.0, 0.05, 0.10), "BKSD": (None, 0.10, 0.10)}
FILTERS = ["ไม่กรอง", "1h>0", "2h>0", "4h>0", "1h+2h+4h>0", "1h<0", "4h<0", "1h MACD>Sig"]


def tf_state(hdf, k):
    """สถานะ MACD ของกราฟ k ชม. ณ แท่งสุดท้ายของแต่ละวัน → DataFrame(index=วัน, sig, mac)"""
    idx = hdf.index
    day = idx.normalize()
    if k == 1:
        g = hdf
    else:
        pos = pd.Series(1, index=idx).groupby(day).cumsum().values - 1
        key = pd.MultiIndex.from_arrays([day, pos // k])
        g = hdf.groupby(key).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        g.index = pd.DatetimeIndex([d for d, _ in g.index]) + pd.to_timedelta([b for _, b in g.index], unit="h")
    ind = C.indicators(g)
    d = pd.DataFrame({"sig": ind["msig"].values, "mac": ind["macd"].values}, index=g.index)
    d = d.iloc[60:]                                    # อุ่นเครื่องอินดิเคเตอร์
    return d.groupby(d.index.normalize()).last()


def trade(i, lim_px, up, dn, o, h, l, c, limit):
    n = len(c)
    if limit:
        j = next((k for k in range(i + 1, min(n, i + 6)) if l[k] <= lim_px), None)
        if j is None:
            return None
        px = min(o[j], lim_px)
    else:
        j = i + 1
        if j >= n:
            return None
        px = o[j]
    stop, tgt = px * (1 - dn), px * (1 + up)
    for k in range(j, min(n, j + 60)):
        if k > j and o[k] <= stop:
            return o[k] / px - 1
        if l[k] <= stop:
            return -dn
        if limit and k == j:
            continue
        if k > j and o[k] >= tgt:
            return o[k] / px - 1
        if h[k] >= tgt:
            return up
    if j + 60 > n:
        return None                                    # ยังไม่จบ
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
    hts = [t for t, ks in markets.items() if ks & HOURLY_MKTS and not t.startswith("^")]
    daily = C.download_prices(hts)
    hourly = C.download_hourly([t for t in hts if t in daily], period="730d")
    print(f"รายชั่วโมง {len(hourly)} ตัว ({time.time() - t0:.0f}s)")
    acc = {}
    for t, hdf in hourly.items():
        df = daily.get(t)
        if df is None or len(df) < 850 or len(hdf) < 400:
            continue
        try:
            hdf = hdf.copy(); hdf.index = hdf.index.tz_convert(None)
            S = {k: tf_state(hdf, k) for k in (1, 2, 4)}
            dix = df.index.normalize()
            st = {}
            for k in (1, 2, 4):
                s = S[k].reindex(dix)
                st[f"s{k}"] = s["sig"].values; st[f"m{k}"] = s["mac"].values
            X = conds(df)
            o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).values
            ind = C.indicators(df); rsima = ind["rsima"].values
            sd = X["SD"].values
            sig = {
                "W80": (rsima > 70) & sd & (ap >= 3) & (ap <= 5),
                "W75L3": (rsima > 75) & sd & (ap >= 3) & (ap <= 5),
                "SQZ": sd & (ap >= 2) & (ap < 3) & sqz,
            }
            bk = np.zeros(len(c), bool); bkc = np.full(len(c), np.nan)
            for d, cb in B3.k2_days(df):
                i = df.index.get_loc(d); bk[i] = True; bkc[i] = cb
            sig["BKSD"] = bk & sd
            have = ~np.isnan(st["s1"]) & ~np.isnan(st["s4"])
            rg = region(t)
            for name, (lim, up, dn) in SETS.items():
                busy = -1
                for i in np.flatnonzero(sig[name] & have):
                    if name == "BKSD":
                        if i <= busy:
                            continue
                        r = trade(i, bkc[i], up, dn, o, h, l, c, True)
                        busy = i + 5
                    elif lim:
                        r = trade(i, c[i] * (1 - lim / 100), up, dn, o, h, l, c, True)
                    else:
                        r = trade(i, 0, up, dn, o, h, l, c, False)
                    if r is None:
                        continue
                    f = {"ไม่กรอง": True, "1h>0": st["s1"][i] > 0, "2h>0": st["s2"][i] > 0, "4h>0": st["s4"][i] > 0,
                         "1h+2h+4h>0": st["s1"][i] > 0 and st["s2"][i] > 0 and st["s4"][i] > 0,
                         "1h<0": st["s1"][i] < 0, "4h<0": st["s4"][i] < 0, "1h MACD>Sig": st["m1"][i] > st["s1"][i]}
                    for fn, ok in f.items():
                        if not ok:
                            continue
                        for g in ("ทั้งหมด", rg):
                            a = acc.setdefault((name, fn, g), [])
                            a.append(r)
        except Exception as e:
            print("ข้าม", t, e)
    for (name, fn, g), lst in sorted(acc.items()):
        r = np.array(lst) * 100
        print("S|" + json.dumps({"set": name, "f": fn, "reg": g, "n": len(r), "win": round((r > 0).mean() * 100, 1),
                                 "avg": round(r.mean(), 2), "loss": round((r < 0).mean() * 100, 1)}, ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
