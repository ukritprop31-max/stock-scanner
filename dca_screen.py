# -*- coding: utf-8 -*-
"""
คัดหุ้นแม่ของ DR ไทย สำหรับ DCA ปันผลโต (รันสัปดาห์ละครั้ง → dca_dr.json)
เกณฑ์: ปันผลต่อหุ้นไม่ลดเลย 6 ปีติด (ปีเต็มล่าสุดย้อนหลัง 7 ปี) + ยอดขายโตทุกปี (งบปี 3–4 ปีล่าสุด)
เกณฑ์วอลุ่ม DR / อัตราปันผล / สัดส่วนจ่ายปันผล กรองต่อในหน้าเว็บด้วยข้อมูลล่าสุดของรอบสแกน
"""
import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yfinance as yf

import scanner_core as C

OUT = "dca_dr.json"


def one(it):
    t = it["y"]
    for attempt in range(2):
        try:
            tk = yf.Ticker(t)
            dv = tk.dividends
            if dv is None or len(dv) == 0:
                return None
            dv.index = pd.to_datetime(dv.index).tz_localize(None)
            yr = dv.groupby(dv.index.year).sum()
            last = dt.date.today().year - 1
            yrs = list(range(last - 6, last + 1))
            if any(y not in yr.index or yr[y] <= 0 for y in yrs):
                return None
            s = [float(yr[y]) for y in yrs]
            up = sum(s[i] >= s[i - 1] * 0.999 for i in range(1, len(s)))
            if up < 6:
                return None
            inc = tk.income_stmt
            row = next((k for k in ("Total Revenue", "Operating Revenue") if k in inc.index), None)
            if not row:
                return None
            rv = [float(x) for x in inc.loc[row].dropna().sort_index().values][-4:]
            if len(rv) < 3 or rv[0] <= 0:
                return None
            rup = sum(rv[i] > rv[i - 1] for i in range(1, len(rv)))
            if rup < len(rv) - 1:
                return None
            return t, {"dcagr": round(((s[-1] / s[0]) ** (1 / 6) - 1) * 100, 1), "dyears": up, "dlast": last,
                       "rcagr": round(((rv[-1] / rv[0]) ** (1 / (len(rv) - 1)) - 1) * 100, 1), "ryears": rup}
        except Exception:
            time.sleep(2)
    return None


def dr_value(drs):
    """มูลค่าซื้อขายเฉลี่ย 20 วันของ DR แต่ละตัว (ล้านบาท/วัน) → (DR ที่ซื้อขายมากสุด, มูลค่า)"""
    best = (None, 0.0)
    for s in drs:
        try:
            h = yf.Ticker(s + ".BK").history(period="2mo", auto_adjust=False)
            if len(h):
                v = float((h["Close"] * h["Volume"]).tail(20).mean()) / 1e6
                if v > best[1]:
                    best = (s, round(v, 2))
        except Exception:
            pass
    return best


def main():
    items = [x for x in C.load_dr() if not x.get("etf")]
    with ThreadPoolExecutor(6) as ex:
        res = dict(r for r in ex.map(one, items) if r)
    drs = {x["y"]: x.get("drs") or [] for x in items}
    with ThreadPoolExecutor(6) as ex:
        for t, (s, v) in zip(list(res), ex.map(lambda t: dr_value(drs.get(t, [])), list(res))):
            res[t]["drb"], res[t]["drv"] = s, v
    print("DR value:", sorted(((v["drv"], t) for t, v in res.items()), reverse=True))
    out = {"updated": dt.datetime.utcnow().strftime("%Y-%m-%d"), "checked": len(items), "stocks": res}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=0, sort_keys=True)
    print(f"DCA: ตรวจ {len(items)} ตัว ผ่าน {len(res)} ตัว")


if __name__ == "__main__":
    main()
