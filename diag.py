# DCA ปันผล ไทย vs ต่างประเทศ: ลงเดือนละ 10,000 บาท 10 ปี · ปันผลหักภาษีแล้วซื้อเพิ่ม · แปลงค่าเงินจริง
import json

import numpy as np
import pandas as pd
import yfinance as yf

START = "2016-12-01"
fx = yf.Ticker("USDTHB=X").history(start=START, auto_adjust=False)["Close"]
fx.index = fx.index.tz_localize(None).normalize()


def dca(sym, usd, taxes, start=START):
    h = yf.Ticker(sym).history(start=start, auto_adjust=False, actions=True)
    if h is None or len(h) < 500:
        return None
    h.index = h.index.tz_localize(None).normalize()
    px = h["Close"]; dv = h.get("Dividends", pd.Series(0, index=h.index)).fillna(0)
    rate = fx.reindex(h.index, method="ffill").bfill() if usd else pd.Series(1.0, index=h.index)
    out = {}
    first_days = set(px.groupby([px.index.year, px.index.month]).head(1).index)
    for tn, tax in taxes.items():
        sh, inv, flows = 0.0, 0.0, []
        divs_thb = 0.0
        for d in px.index:
            p = px[d]
            if d in first_days:
                sh += 10000 / rate[d] / p; inv += 10000; flows.append((d, -10000))
            if dv[d] > 0 and sh > 0:
                cash = sh * dv[d] * (1 - tax)
                divs_thb += cash * rate[d]
                sh += cash / p
        val = sh * px.iloc[-1] * rate.iloc[-1]
        flows.append((px.index[-1], val))
        t0 = flows[0][0]
        ts = np.array([(d - t0).days / 365.25 for d, _ in flows]); cf = np.array([c for _, c in flows])
        lo, hi = -0.9, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            npv = (cf / (1 + mid) ** ts).sum()
            lo, hi = (mid, hi) if npv > 0 else (lo, mid)
        last12 = sum(sh * 0 for _ in [0])
        dy = float(dv[dv.index >= px.index[-1] - pd.Timedelta(days=365)].sum() / px.iloc[-1] * 100)
        out[tn] = {"invested": round(inv), "value": round(val), "x": round(val / inv, 2), "irr": round(mid * 100, 1),
                   "divs_thb": round(divs_thb), "yield_now": round(dy, 2)}
    return {"sym": sym, "from": str(px.index[0].date()), "to": str(px.index[-1].date()), "r": out}


TH = {"ไทย10%": 0.10, "ไม่มีภาษี": 0.0}
US = {"US15%(W-8BEN)": 0.15, "US30%": 0.30, "ไม่มีภาษี": 0.0}
for sym, usd, tx in [("1DIV.BK", False, TH), ("TDEX.BK", False, TH), ("^SET.BK", False, {"ราคาอย่างเดียว": 0.0}),
                     ("SCHD", True, US), ("VIG", True, US), ("DGRO", True, US), ("SPY", True, US), ("VYM", True, US)]:
    try:
        print("DIAG|" + json.dumps(dca(sym, usd, tx), ensure_ascii=False))
    except Exception as e:
        print("DIAG|err", sym, e)
# ตะกร้าหุ้นปันผลโตที่มี DR (เท่ากันทุกตัว)
basket = ["MS", "JPM", "AMGN", "AXP", "KO", "PG", "PEP", "IBM"]
th_basket = ["ADVANC.BK", "PTT.BK", "SCB.BK", "KBANK.BK", "CPALL.BK", "BDMS.BK", "KTC.BK", "TISCO.BK"]
for name, syms, usd, tx in [("DR8_US", basket, True, {"US15%": 0.15, "US30%": 0.30}), ("TH8", th_basket, False, {"ไทย10%": 0.10})]:
    agg = {}
    for s in syms:
        r = dca(s, usd, tx)
        if not r:
            continue
        for tn, v in r["r"].items():
            a = agg.setdefault(tn, {"inv": 0, "val": 0, "irr": []})
            a["inv"] += v["invested"]; a["val"] += v["value"]; a["irr"].append(v["irr"])
    print("DIAG|basket " + json.dumps({"name": name, "r": {k: {"x": round(v["val"] / v["inv"], 2), "irr_avg": round(float(np.mean(v["irr"])), 1)} for k, v in agg.items()}}, ensure_ascii=False))
print("DIAG|fx", round(float(fx.iloc[0]), 2), "->", round(float(fx.iloc[-1]), 2))
