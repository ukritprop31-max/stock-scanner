# -*- coding: utf-8 -*-
"""
Backtest รอบ 18: ชอตเข้าซื้อ MACD/RSI (ที่เพิ่งใส่ในเว็บ) เทียบเบรกเอาต์ และใช้ร่วมกัน
จุดเข้า (ข้อมูลรายชั่วโมงจริง ~2.5 ปี):
  SD     ชอตรายวัน: RSI>50 + EMA12>26>50>100>200>800 + MACD>0 และ Signal>0 (เพิ่งเป็นจริง, ใช้ค่าวันก่อนหน้า) → เข้าราคาเปิดชั่วโมงแรกของวัน
  SH     ชอต 1 ชม.: RSI>47 + EMA เรียง (1 ชม.) + MACD>0 และ Signal>0 (1 ชม.) เพิ่งเป็นจริง → เข้าแท่งถัดไป
  SDH    ชอตรายวัน และ ชอต 1 ชม. จริงพร้อมกัน (เพิ่งเป็นจริง)
  BK     เบรกเอาต์ K2 + ตั้งซื้อที่ราคาปิดวันเบรก (ภายใน 5 วัน)
  BK+SD  เบรกเอาต์ ที่วันเบรกชอตรายวันจริงด้วย
  BK+SH  เบรกเอาต์ ที่ตอนได้ของชอต 1 ชม. จริงด้วย
วิธีขาย:
  T10  เป้า +10% ตัด −10% (≤400 แท่ง)
  UX   ชอตควรออกในเว็บ: กราฟ 1 ชม. EMA12 < EMA800 และ Signal < 0 (ขายราคาปิดแท่งนั้น, ≤1600 แท่ง)
บรรทัด "BT18|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS, HOURLY_MKTS
from backtest4 import entries

CAP = 1600


def ux_exit(e, px, c, ux):
    last = min(len(c) - 1, e + CAP)
    for j in range(e, last + 1):
        if ux[j]:
            return c[j] / px - 1, j - e + 1, j
    return c[last] / px - 1, last - e + 1, last


def main():
    t0 = time.time()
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
    B3.TARGET, B3.MAX_H = 0.10, 400
    acc = {}
    for t, hdf in hourly.items():
        df = daily.get(t)
        if df is None or len(df) < 850 or len(hdf) < 900:
            continue
        o, h, l, c = (hdf[x].values for x in ("Open", "High", "Low", "Close"))
        n = len(c)
        idx = hdf.index.tz_convert(None)
        hd = idx.normalize().values
        day_list = np.unique(hd)
        hi = C.indicators(hdf)
        E = [hi[f"ema{k}"].values for k in C.EMA_LENS]
        hrib = np.all([E[i] > E[i + 1] for i in range(5)], axis=0)
        hrib[:800] = False
        sh = hrib & (hi["rsi"].values > 47) & (hi["macd"].values > 0) & (hi["msig"].values > 0)
        ux = (hi["ema12"].values < hi["ema800"].values) & (hi["msig"].values < 0)
        ux[:800] = False
        x800 = c < hi["ema800"].values; x800[:800] = False          # ราคาปิด 1 ชม. หลุด EMA800
        e12x = hi["ema12"].values < hi["ema800"].values; e12x[:800] = False   # EMA12 ตัดลงใต้ EMA800 อย่างเดียว
        EXITS = {"UX": ux, "X800": x800, "E12": e12x}
        di = C.indicators(df)
        D = [di[f"ema{k}"] for k in C.EMA_LENS]
        drib = np.all([(D[i] > D[i + 1]).values for i in range(5)], axis=0)
        drib[:800] = False
        sdd = pd.Series(drib & (di["rsi"].values > 50) & (di["macd"].values > 0) & (di["msig"].values > 0), index=df.index.normalize())
        sd_prev = sdd.shift(1).fillna(False).astype(bool)          # ค่าวันก่อนหน้า (ปิดแล้ว)
        sd_h = sd_prev.reindex(pd.DatetimeIndex(hd), method="ffill").fillna(False).values.astype(bool)
        first_bar = np.r_[True, hd[1:] != hd[:-1]]                 # แท่งแรกของวัน
        rg = region(t)
        sig = {}
        # SD: วันแรกที่ชอตรายวันเป็นจริง → เข้าแท่งแรกของวันนั้น
        sd_start = sd_prev & ~sd_prev.shift(1).fillna(False).astype(bool)
        sd_days = set(sd_start[sd_start].index.values)
        sig["SD"] = [(j, o[j], False) for j in np.nonzero(first_bar)[0] if hd[j] in sd_days]
        tr_h = np.r_[False, sh[1:] & ~sh[:-1]]
        sig["SH"] = [(j + 1, o[j + 1], False) for j in np.nonzero(tr_h)[0] if j + 1 < n]
        both = sh & sd_h
        tr_b = np.r_[False, both[1:] & ~both[:-1]]
        sig["SDH"] = [(j + 1, o[j + 1], False) for j in np.nonzero(tr_b)[0] if j + 1 < n]
        bk, bkd, bkh, bkdh = [], [], [], []
        for d, cb in B3.k2_days(df):
            dn = pd.Timestamp(d).normalize()
            got = entries(np.datetime64(dn), cb, hd, day_list, o, l, c).get("L0")
            if not got or got[0] < 801:
                continue
            bk.append(got)
            if bool(sdd.get(dn, False)):
                bkd.append(got)
            if sh[got[0] - 1]:
                bkh.append(got)
                if bool(sdd.get(dn, False)):
                    bkdh.append(got)
        sig["BK"], sig["BK+SD"], sig["BK+SH"], sig["BK+SD+SH"] = bk, bkd, bkh, bkdh
        for name, lst in sig.items():
            for ex in ("T10", "UX", "X800", "E12", "MIX"):
                busy = -1
                for e, px, lim in lst:
                    if e < 801 or e <= busy or e >= n - 1:
                        continue
                    if ex == "T10":
                        r = B3.run_trade(e, px, o, h, l, c, 0.10, lim)
                        if r is None:
                            continue
                        res = (r[0], r[1]); busy = r[3]
                    elif ex == "MIX":        # ขาย 90% ที่ +10% ที่เหลือขายตามชอตควรออก; ถ้าชอตออกมาก่อนถึง +10% ขายหมด
                        r0 = ux_exit(e, px, c, ux)
                        hit = next((k for k in range(e + (1 if lim else 0), r0[2] + 1) if h[k] >= px * 1.10), None)
                        if hit is None:
                            res = (r0[0], r0[1]); busy = r0[2]
                        else:
                            res = (0.9 * 0.10 + 0.1 * r0[0], r0[1]); busy = hit
                    else:
                        r = ux_exit(e, px, c, EXITS[ex])
                        res = (r[0], r[1]); busy = r[2]
                    per = "ก่อน ธ.ค.68" if idx[e] < B3.SPLIT else "ปีล่าสุด"
                    for g in ("ทั้งหมด", rg):
                        for p in ("รวม", per):
                            acc.setdefault((name, ex, g, p), []).append(res)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")
    for (name, ex, g, p), tr in sorted(acc.items()):
        a = np.array([x[0] for x in tr]); b = np.array([x[1] for x in tr])
        print("BT18|" + json.dumps({"s": name, "ex": ex, "reg": g, "per": p, "n": len(tr),
                                    "win": round(float((a > 0).mean() * 100), 1), "avg": round(float(a.mean() * 100), 2),
                                    "med": round(float(np.median(a) * 100), 2), "p10": round(float(np.percentile(a, 10) * 100), 1),
                                    "p90": round(float(np.percentile(a, 90) * 100), 1), "bars": round(float(b.mean())),
                                    "per100": round(float(a.mean() / b.mean() * 10000), 2)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
