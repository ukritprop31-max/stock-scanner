# คัดหุ้น DCA: เติบโตทุกปี + ปันผลเพิ่มทุกปี (ข้อมูลจากรอบสแกน + ประวัติจาก Yahoo)
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import yfinance as yf

B = "https://ukritprop31-max.github.io/stock-scanner/"
d = requests.get(B + "data/scan.json", timeout=60).json()
print("DIAG|updated", d["updated"])
cand = []
for r in d["rows"]:
    f = r.get("fd") or {}
    dy, po, roe, fcf = r.get("dy"), f.get("po"), f.get("roe"), f.get("fcf")
    if dy is None or dy < 1.0 or dy > 9:
        continue
    if po is None or po <= 0 or po > 0.8:
        continue
    if roe is not None and roe < 0.10:
        continue
    if fcf is not None and fcf < 0:
        continue
    if (f.get("rg") or 0) <= 0:
        continue
    if (r.get("val") or 0) < 5:
        continue
    cand.append(r)
print("DIAG|prefilter", len(cand))


def check(r):
    t = r["t"]
    try:
        tk = yf.Ticker(t)
        dv = tk.dividends
        if dv is None or len(dv) == 0:
            return None
        dv.index = pd.to_datetime(dv.index).tz_localize(None)
        yr = dv.groupby(dv.index.year).sum()
        yrs = [y for y in range(2019, 2026)]
        if any(y not in yr.index for y in yrs):
            return None
        s = [float(yr[y]) for y in yrs]
        up_years = sum(s[i] >= s[i - 1] * 0.999 for i in range(1, len(s)))
        if up_years < 6:                                   # ปันผลไม่ลดเลย 6 ปีติด (2020–2025)
            return None
        dcagr = (s[-1] / s[0]) ** (1 / 6) - 1
        rev = None
        try:
            inc = tk.income_stmt
            row = next((k for k in ("Total Revenue", "Operating Revenue") if k in inc.index), None)
            if row:
                rv = inc.loc[row].dropna().sort_index()
                rv = [float(x) for x in rv.values][-4:]
                rev = (sum(rv[i] > rv[i - 1] for i in range(1, len(rv))), len(rv) - 1,
                       (rv[-1] / rv[0]) ** (1 / max(1, len(rv) - 1)) - 1 if rv[0] > 0 else None)
        except Exception:
            pass
        h = tk.history(period="6y", auto_adjust=True)["Close"]
        cagr5 = (h.iloc[-1] / h[h.index >= h.index[-1] - pd.Timedelta(days=5 * 365)].iloc[0]) ** (1 / 5) - 1 if len(h) > 1000 else None
        f = r.get("fd") or {}
        return {"t": t, "nm": r.get("nm"), "m": r["m"], "dr": (r.get("dr") or [])[:3], "c": r.get("c"), "dy": r.get("dy"),
                "dcagr": round(dcagr * 100, 1), "div_up": up_years, "rev_up": rev[0] if rev else None, "rev_n": rev[1] if rev else None,
                "rev_cagr": round(rev[2] * 100, 1) if rev and rev[2] is not None else None,
                "cagr5": round(cagr5 * 100, 1) if cagr5 is not None else None, "po": round((f.get("po") or 0) * 100),
                "roe": round((f.get("roe") or 0) * 100) if f.get("roe") is not None else None, "pe": r.get("pe"),
                "d200": r.get("d200"), "rsima": r.get("rsima")}
    except Exception as e:
        return None


with ThreadPoolExecutor(8) as ex:
    res = [x for x in ex.map(check, cand) if x]
good = [x for x in res if (x["rev_up"] is not None and x["rev_up"] >= x["rev_n"] and x["rev_n"] >= 2)]
print("DIAG|div_up_6y", len(res), "| +revenue_up_every_year", len(good))
good.sort(key=lambda x: -((x["dcagr"] or 0) + (x["dy"] or 0) + (x["cagr5"] or 0) / 2))
for x in good:
    print("DIAG|ok", json.dumps(x, ensure_ascii=False))
