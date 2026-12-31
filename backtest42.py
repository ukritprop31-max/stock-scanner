# -*- coding: utf-8 -*-
"""
Backtest รอบ 42: ค้นหาวิธีให้พอร์ตโต 70–100%/ปี แบบทำซ้ำได้ทุกปี (หุ้นสหรัฐฯ, จำลองต่อเนื่อง ม.ค. 2560 – ธ.ค. 2569)
ตัวแปร: ชุดสัญญาณ × จำนวนไม้ (1/2/3) × วิธีออก × ตัวกรองตลาด (S&P 500 เหนือ EMA200 จึงเปิดไม้ใหม่)
วิธีออก: std (กติกาเว็บของแต่ละชุด) · trail15/trail25 (จุดตัดเริ่ม −10/−15% แล้วไล่ตามจุดสูงสุด) · ema50 (ขายเมื่อปิดใต้ EMA50, ตัดเริ่ม −15%)
ทบต้น · ค่าคอม 0.3%/รอบ · วัดผลรายปีปฏิทิน + ช่วงคัด (60–64) / ช่วงตรวจ (65–69) · บรรทัด "S|"
"""
import json
import time
from itertools import product

import numpy as np
import pandas as pd
import yfinance as yf

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS
from backtest19 import conds

COST = 0.003
STD = {"W": (0.05, 0.15), "Q": (0.10, 0.15), "S": (0.10, 0.10), "B": (0.10, 0.10)}
PRIO = {"W": 0, "Q": 1, "S": 2, "B": 3}
SETS = {"MIX": {"W", "Q", "S", "B"}, "Q": {"Q"}, "S": {"S"}, "W": {"W"}, "B": {"B"}, "Q+S": {"Q", "S"}, "Q+W": {"Q", "W"}}
EXITS = ["std", "trail15", "trail25", "ema50"]


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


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
    tick = [t for t in markets if not t.startswith("^")]
    data = {t: df for t, df in C.download_prices(tick).items() if region(t) == "สหรัฐฯ" and len(df) >= 400}
    cal = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for df in data.values()])))
    spx = yf.download("^GSPC", period="10y", auto_adjust=False, progress=False)
    spx = spx["Close"].squeeze() if isinstance(spx.columns, pd.MultiIndex) else spx["Close"]
    spx.index = pd.to_datetime(spx.index).tz_localize(None)
    reg_up = (spx > spx.ewm(span=200, adjust=False).mean()).reindex(cal, method="ffill").fillna(True).values
    P, E50, sigs = {}, {}, {}
    for t, df in data.items():
        try:
            d = df.reindex(cal)
            P[t] = tuple(d[x].values for x in ("Open", "High", "Low", "Close"))
            E50[t] = df["Close"].ewm(span=50, adjust=False).mean().reindex(cal).values
            ind = C.indicators(df); X = conds(df); sd = X["SD"].values
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            hi250 = df["High"].rolling(250).max().values
            rsima = ind["rsima"].values
            wr = rsi(df["Close"].resample("W-FRI").last().dropna()).reindex(df.index, method="ffill").values
            mr = rsi(df["Close"].resample("ME").last().dropna()).reindex(df.index, method="ffill").values
            pos = cal.get_indexer(df.index); hh = df["High"].values
            for i in range(260, len(df) - 1):
                k = pos[i]
                if rsima[i] > 70 and sd[i] and 3 <= ap[i] <= 5:
                    sigs.setdefault(k, []).append((PRIO["W"], -rsima[i], t, "W", None))
                if rsima[i] > 60 and 3 <= ap[i] <= 5 and sqz[i] and mr[i] >= 50 and wr[i] > 49:
                    sigs.setdefault(k, []).append((PRIO["S"], -rsima[i], t, "S", None))
            for dd, cb in B3.k2_days(df):
                i = df.index.get_loc(dd)
                if i < 260:
                    continue
                k = pos[i]
                if sd[i]:
                    sigs.setdefault(k, []).append((PRIO["B"], -rsima[i], t, "B", cb))
                if sqz[max(0, i - 10):i].any() and hh[i] >= hi250[i]:
                    sigs.setdefault(k, []).append((PRIO["Q"], -rsima[i], t, "Q", cb))
        except Exception as e:
            print("ข้าม", t, e)
    for k in sigs:
        sigs[k].sort()
    print(f"หุ้น {len(P)} · วัน {len(cal)} ({time.time() - t0:.0f}s)")
    k0 = cal.searchsorted(pd.Timestamp(2017, 1, 1))
    years = sorted(set(cal[k0:].year))
    yend = {y: max(i for i in range(k0, len(cal)) if cal[i].year == y) for y in years}

    def run(setname, slots, exitm, regime):
        allowed = SETS[setname]
        cash, pos, pending = 1.0, {}, []
        eqs = {}
        trades = wins = 0
        for k in range(k0, len(cal)):
            for t in list(pos):
                p = pos[t]; o, h, l, c = P[t]
                if np.isnan(o[k]):
                    continue
                ex = None
                if o[k] <= p["stop"]:
                    ex = o[k]
                elif l[k] <= p["stop"]:
                    ex = p["stop"]
                elif p["tgt"] and o[k] >= p["tgt"]:
                    ex = o[k]
                elif p["tgt"] and h[k] >= p["tgt"]:
                    ex = p["tgt"]
                elif exitm == "ema50" and not np.isnan(E50[t][k]) and c[k] < E50[t][k]:
                    ex = c[k]
                elif k >= p["end"]:
                    ex = c[k]
                if ex is not None:
                    cash += p["sh"] * ex * (1 - COST / 2); trades += 1; wins += ex > p["px"]
                    del pos[t]; continue
                if exitm.startswith("trail") and not np.isnan(h[k]):
                    p["peak"] = max(p["peak"], h[k])
                    p["stop"] = max(p["stop"], p["peak"] * (1 - p["tr"]))
            eq = cash + sum(p["sh"] * (P[t][3][k] if not np.isnan(P[t][3][k]) else p["px"]) for t, p in pos.items())
            if not regime or reg_up[k - 1]:
                for s in sigs.get(k - 1, []):
                    _, _, t, st, lim = s
                    if st in allowed and t not in pos and all(x[0] != t for x in pending):
                        pending.append((t, st, lim, k + 5))
            newp = []
            for t, st, lim, exp in sorted(pending, key=lambda x: PRIO[x[1]]):
                if len(pos) >= slots or k > exp:
                    continue
                o, h, l, c = P[t]
                if np.isnan(o[k]):
                    newp.append((t, st, lim, exp)); continue
                if lim is None:
                    px = o[k]
                elif l[k] <= lim:
                    px = min(o[k], lim)
                else:
                    newp.append((t, st, lim, exp)); continue
                amt = min(cash, eq / slots)
                if amt <= 0:
                    continue
                cash -= amt
                if exitm == "std":
                    up, dn = STD[st]; tgt, stop, end, trl = px * (1 + up), px * (1 - dn), k + 60, 0
                elif exitm == "trail15":
                    tgt, stop, end, trl = None, px * 0.90, k + 250, 0.15
                elif exitm == "trail25":
                    tgt, stop, end, trl = None, px * 0.85, k + 250, 0.25
                else:
                    tgt, stop, end, trl = None, px * 0.85, k + 250, 0
                pos[t] = {"sh": amt * (1 - COST / 2) / px, "px": px, "stop": stop, "tgt": tgt, "end": end, "peak": px, "tr": trl}
            pending = [x for x in newp if x[0] not in pos]
            if k in yend.values():
                eqs[cal[k].year] = cash + sum(p["sh"] * (P[t][3][k] if not np.isnan(P[t][3][k]) else p["px"]) for t, p in pos.items())
        prev, yr = 1.0, {}
        for y in years:
            yr[str(int(y))] = round(float((eqs[y] / prev - 1) * 100), 1); prev = eqs[y]
        e21, e26 = eqs[2021], eqs[years[-1]]
        cagr_tr = (e21 ** (1 / 5) - 1) * 100
        cagr_te = ((e26 / e21) ** (1 / (len(years) - 5)) - 1) * 100
        cagr = (e26 ** (1 / len(years)) - 1) * 100
        return {"set": setname, "slots": slots, "exit": exitm, "regime": regime, "cagr": round(cagr, 1), "cagr_tr": round(cagr_tr, 1),
                "cagr_te": round(cagr_te, 1), "years70": int(sum(v >= 70 for v in yr.values())), "years_neg": int(sum(v < 0 for v in yr.values())),
                "worst_year": min(yr.values()), "best_year": max(yr.values()), "yr": yr, "trades_yr": round(trades / len(years), 1),
                "win": round(float(wins) / max(trades, 1) * 100, 1)}

    res = []
    for setname, slots, exitm, regime in product(SETS, (1, 2, 3), EXITS, (False, True)):
        res.append(run(setname, slots, exitm, regime))
    print(f"จำลอง {len(res)} แบบ ({time.time() - t0:.0f}s)")
    for r in sorted(res, key=lambda r: -r["cagr_tr"])[:15]:
        print("S|" + json.dumps(dict(r, tag="top_train"), ensure_ascii=False, default=float))
    for r in sorted(res, key=lambda r: -min(r["cagr_tr"], r["cagr_te"]))[:15]:
        print("S|" + json.dumps(dict(r, tag="top_both"), ensure_ascii=False, default=float))
    for r in sorted(res, key=lambda r: (-r["years70"], -r["cagr"]))[:8]:
        print("S|" + json.dumps(dict(r, tag="most70"), ensure_ascii=False, default=float))
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
