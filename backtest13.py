# -*- coding: utf-8 -*-
"""
Backtest รอบ 13: เบรกเอาต์ K2 + ตั้งซื้อที่ราคาปิดวันเบรก (ภายใน 5 วัน) แล้ว "ถือยาว 1 ปี" — โอกาสกำไรเกิน 50%
ข้อมูลรายวัน 10 ปี; เทียบกับซื้อทุกสิ้นเดือน (ทุกหุ้น) และหุ้นแกว่งแรง+วิ่งแรง (MV)
ผล 252 วันทำการจากวันที่ได้ของ: แตะ +50% / ครบปี >50% / ลง −30% ก่อนแตะ +50% / ครบปีขาดทุน / แตะ +10%
บรรทัด "BT13|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS

H, UP, DN = 252, 1.5, 0.7


def res_from(i, px, hv, lv, cv):
    hh, ll = hv[i:i + H], lv[i:i + H]
    u = np.nonzero(hh >= px * UP)[0]; d = np.nonzero(ll <= px * DN)[0]
    return {"hit": len(u) > 0, "dd": len(d) > 0 and (len(u) == 0 or d[0] < u[0]),
            "ret": cv[i + H - 1] / px - 1, "hit10": bool((hh >= px * 1.1).any())}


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
    recs, mon = [], []
    for t, df in data.items():
        if len(df) < 300:
            continue
        rg = region(t)
        o, hv, lv, cv = (df[x].values for x in ("Open", "High", "Low", "Close"))
        n = len(cv)
        pos = {d: i for i, d in enumerate(df.index)}
        last_exit = -1
        for d, cb in B3.k2_days(df):
            i = pos[d]
            for j in range(i + 1, min(i + 6, n)):
                if lv[j] <= cb:
                    px = min(o[j], cb)
                    if j + H <= n:
                        r = res_from(j, px, hv, lv, cv)
                        r.update({"s": "K2", "reg": rg, "d": d, "first": j > last_exit})
                        recs.append(r)
                        if j > last_exit:
                            last_exit = j + H
                    break
        # ตัวเทียบ: สิ้นเดือน
        c = df["Close"]; e200 = C.ema(c, 200); pc = c.shift(1)
        tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
        f = pd.DataFrame({"t1": (c > e200) & (e200 > e200.shift(20)), "mom": c.shift(21) / c.shift(252) - 1,
                          "atr": tr.rolling(14).mean() / c * 100, "i": np.arange(n)})
        f = f[(f["i"] >= 260) & (f["i"] + H < n)]
        f = f.groupby(f.index.to_period("M")).tail(1)
        for d, r0 in f.iterrows():
            i = int(r0["i"])
            r = res_from(i + 1, cv[i], hv, lv, cv)
            r.update({"reg": rg, "d": d, "t1": bool(r0["t1"]), "mom": r0["mom"], "atr": r0["atr"]})
            mon.append(r)
    K = pd.DataFrame(recs); M = pd.DataFrame(mon)
    M["mon"] = M["d"].dt.to_period("M")
    M["momr"] = M.groupby(["reg", "mon"])["mom"].rank(pct=True)
    M["atrr"] = M.groupby(["reg", "mon"])["atr"].rank(pct=True)
    sets = {"ซื้อสุ่มสิ้นเดือน": M, "แกว่งแรง+วิ่งแรง (MV)": M[M["t1"] & (M["momr"] >= .8) & (M["atrr"] >= .8)],
            "เบรกเอาต์+ตั้งซื้อ (ทุกสัญญาณ)": K, "เบรกเอาต์+ตั้งซื้อ (ไม่ซ้อน 1 ไม้/ปี/ตัว)": K[K["first"]]}
    for name, X in sets.items():
        per = np.where(X["d"] < pd.Timestamp("2021-01-01"), "2559-2563",
                       np.where(X["d"] < pd.Timestamp("2023-01-01"), "2564-2565", "2566-2568"))
        for g in ["ทั้งหมด", "สหรัฐฯ", "ไทย", "อื่นๆ"]:
            for p in ["รวม", "2559-2563", "2564-2565", "2566-2568"]:
                mk = np.ones(len(X), bool)
                if g != "ทั้งหมด":
                    mk &= (X["reg"] == g).values
                if p != "รวม":
                    mk &= per == p
                x = X[mk]
                if len(x) < 30:
                    continue
                print("BT13|" + json.dumps({"s": name, "reg": g, "per": p, "n": len(x),
                    "hit50": round(x["hit"].mean() * 100, 1), "end50": round((x["ret"] > .5).mean() * 100, 1),
                    "dd30": round(x["dd"].mean() * 100, 1), "loss": round((x["ret"] < 0).mean() * 100, 1),
                    "med": round(x["ret"].median() * 100, 1), "hit10": round(x["hit10"].mean() * 100, 1)},
                    ensure_ascii=False))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
