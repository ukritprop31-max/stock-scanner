# คัดหุ้นสหรัฐฯ: แนวโน้มขาขึ้น + ตัวเลขบริษัทโต (เช็กลิสต์ส่วนที่ 2)
import json, time
import numpy as np, pandas as pd, yfinance as yf
import scanner_core as C
from backtest import region

C.HISTORY_PERIOD = "2y"
tick = set()
for k in ("theme", "nasdaq100", "sp500", "thai_dr", "ipo"):
    try:
        tick |= set(C.get_universe(k))
    except Exception as e:
        print(k, e)
tick = [t for t in tick if region(t) == "สหรัฐฯ" and not t.startswith("^")]
dr = {}
for x in json.load(open("thai_dr_list.json")):
    if isinstance(x, dict) and x.get("y"):
        dr[x["y"]] = x.get("drs", [])
print("หุ้น", len(tick))
data = C.download_prices(tick)
cand = []
for t, df in data.items():
    if len(df) < 120:
        continue
    c = df["Close"]
    e50 = c.ewm(span=50, adjust=False).mean().iloc[-1]
    e200 = c.ewm(span=200, adjust=False).mean().iloc[-1] if len(df) >= 200 else np.nan
    if len(df) >= 200 and not (c.iloc[-1] > e200 and e50 > e200):
        continue
    if len(df) < 200 and not c.iloc[-1] > e50:
        continue
    ind = C.indicators(df)
    pc = c.shift(1)
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    a14 = tr.rolling(14).mean()
    cand.append((t, dict(px=round(float(c.iloc[-1]), 2), rsima=round(float(ind["rsima"].iloc[-1]), 1),
                         d200=round(float((c.iloc[-1] / e200 - 1) * 100), 1) if e200 == e200 else None,
                         off=round(float((c.iloc[-1] / df.High.iloc[-250:].max() - 1) * 100), 1),
                         sqz=bool(a14.iloc[-1] < 0.8 * tr.rolling(50).mean().iloc[-1]),
                         r6m=round(float((c.iloc[-1] / c.iloc[-min(len(c), 126)] - 1) * 100), 1))))
print("ผ่านแนวโน้ม", len(cand))


def row(df, names):
    for n in names:
        if df is not None and n in df.index:
            return df.loc[n].dropna().sort_index()
    return pd.Series(dtype=float)


for t, info in cand:
    try:
        tk = yf.Ticker(t)
        qi = tk.quarterly_income_stmt; ai = tk.income_stmt; qc = tk.quarterly_cashflow
        rev = row(qi, ["Total Revenue", "Operating Revenue"])
        ni = row(qi, ["Net Income", "Net Income Common Stockholders"])
        arev = row(ai, ["Total Revenue", "Operating Revenue"])
        fcf = row(qc, ["Free Cash Flow"])
        def yoy(s, k):
            if len(s) < 5 + k:
                return None
            a, b = s.iloc[-1 - k], s.iloc[-5 - k]
            return round(float((a / b - 1) * 100), 1) if b and b > 0 else None
        g0, g1 = yoy(rev, 0), yoy(rev, 1)
        ag = round(float((arev.iloc[-1] / arev.iloc[-2] - 1) * 100), 1) if len(arev) >= 2 and arev.iloc[-2] > 0 else None
        n0 = yoy(ni, 0)
        fi = tk.fast_info
        mc = getattr(fi, "market_cap", None)
        f4 = float(fcf.iloc[-4:].sum()) if len(fcf) >= 4 else None
        try:
            inf = tk.info
        except Exception:
            inf = {}
        if g0 is None:
            g0 = round(inf.get("revenueGrowth", np.nan) * 100, 1) if inf.get("revenueGrowth") is not None else None
        if n0 is None and inf.get("earningsQuarterlyGrowth") is not None:
            n0 = round(inf["earningsQuarterlyGrowth"] * 100, 1)
        if f4 is None and inf.get("freeCashflow") is not None:
            f4 = float(inf["freeCashflow"])
        info.update(t=t, g0=g0, g1=g1, ag=ag, n0=n0, ni_last=float(ni.iloc[-1]) if len(ni) else None,
                    fcf=round(f4 / 1e9, 2) if f4 is not None else None, mc=round(mc / 1e9, 1) if mc else None,
                    gm=round(inf.get("grossMargins", np.nan) * 100, 1) if inf.get("grossMargins") is not None else None,
                    fpe=round(inf["forwardPE"], 1) if inf.get("forwardPE") else None,
                    ind=inf.get("industry"), name=inf.get("shortName"), dr=dr.get(t, []))
        ok = (g0 is not None and g0 >= 25) and (f4 is not None and f4 > 0)
        if ok:
            print("G|" + json.dumps(info, ensure_ascii=False))
        time.sleep(0.3)
    except Exception as e:
        print("ข้าม", t, str(e)[:80])
print("เสร็จ")
