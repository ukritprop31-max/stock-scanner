# -*- coding: utf-8 -*-
"""
Backtest รอบ 14: หุ้นที่ "รอด" ช่วงเฟดขึ้นดอกเบี้ย / บอนด์ยีลด์พุ่ง
ใช้ยีลด์พันธบัตรสหรัฐฯ 10 ปี (^TNX) เป็นตัวแทน; วัดผลตอบแทน "ส่วนเกินเทียบดัชนีตลาดของตัวเอง"
ช่วงยีลด์พุ่ง (ตรวจหาอัตโนมัติจาก ^TNX: จุดต่ำ→จุดสูง ที่ยีลด์ขึ้น ≥ 0.6 จุด ภายใน ≤ 300 วัน)
ตัวชี้วัดต่อหุ้น:
  yb      ความไวต่อยีลด์: ผลตอบแทนส่วนเกินรายสัปดาห์ ต่อยีลด์ขึ้น 1 จุด (regression, ใช้ข้อมูลทั้งหมด)
  ex_k    ผลตอบแทนส่วนเกินในช่วงยีลด์พุ่งช่วงที่ k
ตรวจความน่าเชื่อถือ: ความไวที่วัดจากข้อมูลก่อน 2022 ทำนายผลในช่วงยีลด์พุ่งหลังจากนั้นได้ไหม
บรรทัด "EP|" ช่วงที่พบ, "VAL|" ผลตรวจ, "NOW|" รายชื่อหุ้น
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
from backtest import region, MARKETS

IDX = {".BK": "SET.INDEX", ".HK": "^HSI", ".SS": "000300.SS", ".SZ": "000300.SS", ".DE": "^GDAXI", ".L": "^FTSE", ".T": "^N225"}


def bench_of(t):
    for s, b in IDX.items():
        if t.endswith(s):
            return b
    return "^GSPC"


def episodes(y):
    """หาช่วงยีลด์พุ่ง: จุดต่ำสุด → จุดสูงสุด ขึ้น ≥ 0.6 จุด ภายใน 300 วันทำการ ไม่ซ้อนกัน"""
    v, d = y.values, y.index
    out, i = [], 0
    while i < len(v) - 20:
        j_end = min(len(v), i + 300)
        seg = v[i:j_end]
        jmax = i + int(np.argmax(seg))
        imin = i + int(np.argmin(v[i:jmax + 1])) if jmax > i else i
        if v[jmax] - v[imin] >= 0.6 and jmax > imin:
            out.append((d[imin], d[jmax], float(v[imin]), float(v[jmax])))
            i = jmax + 1
        else:
            i += 20
    return out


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
    tickers = [t for t in markets if not t.startswith("^") and not t.endswith(".INDEX")]
    extra = ["^TNX", "^GSPC", "^HSI", "000300.SS", "^GDAXI", "^FTSE", "^N225"]
    data = C.download_prices(tickers + extra)
    try:
        data.update(C.fetch_th_indexes(["SET.INDEX"]))
    except Exception as e:
        print("SET:", e)
    tnx = data["^TNX"]["Close"]
    if tnx.median() > 20:       # บางช่วง Yahoo ให้ ×10
        tnx = tnx / 10
    eps = episodes(tnx)
    for a, b, ya, yb_ in eps:
        print("EP|" + json.dumps({"from": str(a.date()), "to": str(b.date()), "y0": round(ya, 2), "y1": round(yb_, 2)}))
    wk = lambda s: s.resample("W-FRI").last()
    dy = wk(tnx).diff()
    rows = []
    for t in tickers:
        df = data.get(t); bm = data.get(bench_of(t))
        if df is None or bm is None or len(df) < 500:
            continue
        c = df["Close"]; b = bm["Close"]
        b.index = b.index.normalize(); c.index = c.index.normalize()
        rs = wk(c).pct_change(); rb = wk(b).reindex(wk(c).index, method="ffill").pct_change()
        ex = (rs - rb)
        X = pd.concat([ex, dy.reindex(ex.index)], axis=1).dropna()
        X = X[(X.iloc[:, 0].abs() < 0.5)]
        if len(X) < 100:
            continue
        def beta(Z):
            if len(Z) < 60 or Z.iloc[:, 1].var() == 0:
                return np.nan
            return float(np.cov(Z.iloc[:, 0], Z.iloc[:, 1])[0, 1] / Z.iloc[:, 1].var())
        rec = {"t": t, "reg": region(t), "yb": beta(X), "yb_pre": beta(X[X.index < "2022-01-01"]),
               "yb_post": beta(X[X.index >= "2022-01-01"])}
        bb = b.reindex(c.index, method="ffill")
        for k, (a, z, _, _) in enumerate(eps):
            cs, bs = c[(c.index >= a) & (c.index <= z)], bb[(bb.index >= a) & (bb.index <= z)]
            if len(cs) > 20 and cs.index[0] - a < pd.Timedelta(days=10):
                rec[f"ex{k}"] = float((cs.iloc[-1] / cs.iloc[0]) - (bs.iloc[-1] / bs.iloc[0]))
        e200 = C.ema(c, 200)
        rec.update({"c": float(c.iloc[-1]), "t1": bool(c.iloc[-1] > e200.iloc[-1] and e200.iloc[-1] > e200.iloc[-21]),
                    "r1y": float(c.iloc[-1] / c.iloc[-253] - 1) if len(c) > 253 else np.nan,
                    "rb1y": float(bb.iloc[-1] / bb.iloc[-253] - 1) if len(bb) > 253 else np.nan})
        rows.append(rec)
    D = pd.DataFrame(rows)
    exk = [f"ex{k}" for k in range(len(eps))]
    print(f"หุ้น {len(D)} ตัว, ช่วงยีลด์พุ่ง {len(eps)} ช่วง ({time.time() - t0:.0f}s)")
    # ตรวจ: ความไวก่อน 2022 ทำนายผลช่วงยีลด์พุ่งหลัง 2022 ได้ไหม
    post = [k for k, e in enumerate(eps) if e[0] >= pd.Timestamp("2022-01-01")]
    for g in ["ทั้งหมด", "สหรัฐฯ", "ไทย"]:
        Z = D if g == "ทั้งหมด" else D[D["reg"] == g]
        for k in post:
            col = f"ex{k}"
            Y = Z[["yb_pre", col]].dropna()
            if len(Y) < 30:
                continue
            q = pd.qcut(Y["yb_pre"], 5, labels=False, duplicates="drop")
            print("VAL|" + json.dumps({"reg": g, "ep": f"{eps[k][0].date()}→{eps[k][1].date()}", "n": len(Y),
                                       "spearman": round(float(Y["yb_pre"].rank().corr(Y[col].rank())), 3),
                                       "q_low": round(float(Y[q == q.min()][col].mean() * 100), 1),
                                       "q_high": round(float(Y[q == q.max()][col].mean() * 100), 1)}, ensure_ascii=False))
        # ช่วงก่อนหน้าทำนายช่วงถัดไปได้ไหม (ผลจริงในช่วงยีลด์พุ่ง → ช่วงต่อไป)
        for a, b_ in zip(post[:-1], post[1:]):
            Y = Z[[f"ex{a}", f"ex{b_}"]].dropna()
            if len(Y) < 30:
                continue
            q = pd.qcut(Y[f"ex{a}"], 5, labels=False, duplicates="drop")
            print("VAL|" + json.dumps({"reg": g, "ep": f"ช่วง {a}→ช่วง {b_}", "n": len(Y),
                                       "spearman": round(float(Y[f"ex{a}"].rank().corr(Y[f"ex{b_}"].rank())), 3),
                                       "q_low": round(float(Y[q == q.min()][f"ex{b_}"].mean() * 100), 1),
                                       "q_high": round(float(Y[q == q.max()][f"ex{b_}"].mean() * 100), 1)}, ensure_ascii=False))
    # รายชื่อ: ชนะดัชนีในช่วงยีลด์พุ่งเกือบทุกช่วง + ความไวต่อยีลด์ไม่ติดลบ
    D["n_ep"] = D[exk].notna().sum(axis=1)
    D["n_win"] = (D[exk] > 0).sum(axis=1)
    D["ex_avg"] = D[exk].mean(axis=1)
    pe = C.load_pe()
    for _, r in D.sort_values("ex_avg", ascending=False).iterrows():
        rec = pe.get(r["t"]) or {}
        print("NOW|" + json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else (round(v, 4) if isinstance(v, float) else v))
                                   for k, v in {**r.to_dict(), "nm": C.NAMES.get(r["t"], ""),
                                                "pe": (r["c"] / rec["eq"]) if rec.get("eq") else None,
                                                "mk": ",".join(sorted(markets.get(r["t"], [])))}.items()},
                                  ensure_ascii=False, default=str))
    export(D, eps, exk)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


def export(D, eps, exk):
    """เขียน rate_resilient.json ให้เว็บสแกน: เฉพาะหุ้นที่ผ่านเกณฑ์ "ทนบอนด์ยีลด์"
    เกณฑ์: มีข้อมูล ≥5 ช่วง, ชนะดัชนี ≥60% ของช่วง, ช่วงล่าสุดชนะดัชนี, ความไวต่อยีลด์ (ก่อน 2022) ไม่ติดลบ
    และ (ยกเว้นหุ้นไทยที่ข้อมูลดัชนีสั้น) ความไวทั้งหมด > 0 และชนะดัชนีในช่วงก่อนล่าสุดด้วย"""
    import os
    last, prev = exk[-1], exk[-2]
    out = {}
    for _, r in D.iterrows():
        n, w = int(r["n_ep"]), int(r["n_win"])
        if n < 5 or w / n < 0.6 or not (r.get(last) > 0):
            continue
        if pd.notna(r["yb_pre"]) and r["yb_pre"] <= 0:
            continue
        if r["reg"] != "ไทย" and (not (r["yb"] > 0) or not (r.get(prev) > 0)):
            continue
        out[r["t"]] = {"w": w, "n": n, "x": round(float(r["ex_avg"]) * 100, 1), "last": round(float(r[last]) * 100, 1)}
    js = {"updated": time.strftime("%Y-%m-%d"), "count": len(out),
          "episodes": [{"from": str(a.date()), "to": str(b.date()), "y0": round(y0, 2), "y1": round(y1, 2)} for a, b, y0, y1 in eps],
          "stocks": out}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rate_resilient.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=0)
    print("ทนบอนด์ยีลด์:", len(out), "ตัว:", ", ".join(sorted(out)))


if __name__ == "__main__":
    main()
