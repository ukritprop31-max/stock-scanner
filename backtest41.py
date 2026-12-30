# -*- coding: utf-8 -*-
"""
Backtest รอบ 41b: จำลองพอร์ต 1 ปี / 2 ปี (เริ่มทุกเดือน) — เดิม 3 ปี (หุ้นสหรัฐฯ) — เป้าพอร์ต +360% ใน 3 ปีทำได้ไหม
แบ่งเงิน 3 หรือ 5 ไม้ (ไม้ละ = มูลค่าพอร์ตตอนเข้า / จำนวนไม้) · ทบต้น · ค่าคอม+ส่วนต่าง 0.3% ต่อรอบซื้อขาย
แผน: 🔥 บีบตัว (+RSI เดือน≥50, สัปดาห์>49) ด้วยเป้า/ตัดต่าง ๆ · MIX = ทุกชุดตามกติกามาตรฐาน (ลำดับ 🏆 > 💥 > 🔥 > ⭐)
เริ่มพอร์ตทุก 3 เดือน (ม.ค. 2560 – ธ.ค. 2566) · เลือกสัญญาณวันละตัวตาม RSI-MA สูงสุด · ไม่ถือหุ้นซ้ำตัวเดิมพร้อมกัน
บรรทัด "S|"
"""
import json
import time

import numpy as np
import pandas as pd

import scanner_core as C
import backtest3 as B3
from backtest import region, MARKETS
from backtest19 import conds

COST = 0.003
PLANS = {"🔥 +10/−10": ("S", 0.10, 0.10, 60), "🔥 +20/−10": ("S", 0.20, 0.10, 120), "🔥 +30/−20": ("S", 0.30, 0.20, 250),
         "🔥 +50/−25": ("S", 0.50, 0.25, 250), "🔥 +100/−35": ("S", 1.00, 0.35, 500), "MIX": ("MIX", None, None, None)}
STD = {"W": (0.05, 0.15, 60), "Q": (0.10, 0.15, 60), "S": (0.10, 0.10, 60), "B": (0.10, 0.10, 60)}
PRIO = {"W": 0, "Q": 1, "S": 2, "B": 3}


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
    cal = sorted(set().union(*[set(df.index) for df in data.values()]))
    cal = pd.DatetimeIndex(cal)
    P = {}            # ticker -> (o,h,l,c arrays aligned to cal, with nan)
    sigs = {}         # date index -> list of (prio, -rsima, ticker, set, limit_price or None)
    for t, df in data.items():
        try:
            d = df.reindex(cal)
            o, h, l, c = (d[x].values for x in ("Open", "High", "Low", "Close"))
            P[t] = (o, h, l, c)
            ind = C.indicators(df); X = conds(df); sd = X["SD"].values
            pc = df["Close"].shift(1)
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
            a14 = tr.rolling(14).mean(); ap = (a14 / df["Close"] * 100).values
            sqz = (a14 < 0.8 * tr.rolling(50).mean()).fillna(False).values
            hi250 = df["High"].rolling(250).max().values
            rsima = ind["rsima"].values
            wr = rsi(df["Close"].resample("W-FRI").last().dropna()).reindex(df.index, method="ffill").values
            mr = rsi(df["Close"].resample("ME").last().dropna()).reindex(df.index, method="ffill").values
            pos = cal.get_indexer(df.index)
            hh, ll = df["High"].values, df["Low"].values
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
    print(f"หุ้น {len(P)} ตัว · วันทำการ {len(cal)} ({time.time() - t0:.0f}s)")

    def run(plan, slots, k0, k1):
        mode, up0, dn0, hz0 = PLANS[plan]
        cash, pos = 1.0, {}           # ticker -> dict(sh, px, stop, tgt, end, cost)
        pending = []                  # (ticker, set, limit, expire_k)
        peak, mdd = 1.0, 0.0
        trades = wins = 0
        for k in range(k0, k1):
            # ออก
            for t in list(pos):
                p = pos[t]; o, h, l, c = P[t]
                if np.isnan(o[k]):
                    continue
                ex = None
                if o[k] <= p["stop"]:
                    ex = o[k]
                elif l[k] <= p["stop"]:
                    ex = p["stop"]
                elif o[k] >= p["tgt"]:
                    ex = o[k]
                elif h[k] >= p["tgt"]:
                    ex = p["tgt"]
                elif k >= p["end"]:
                    ex = c[k]
                if ex is not None:
                    cash += p["sh"] * ex * (1 - COST / 2)
                    trades += 1; wins += ex > p["px"]
                    del pos[t]
            # มูลค่าพอร์ต
            eq = cash + sum(p["sh"] * (P[t][3][k] if not np.isnan(P[t][3][k]) else p["px"]) for t, p in pos.items())
            # สัญญาณจากเมื่อวาน → ซื้อวันนี้ (ราคาเปิด) หรือ ตั้งซื้อ
            for s in sorted(sigs.get(k - 1, [])):
                _, _, t, st, lim = s
                if mode == "S" and st != "S":
                    continue
                if t in pos or any(x[0] == t for x in pending):
                    continue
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
                up, dn, hz = (up0, dn0, hz0) if mode == "S" else STD[st]
                amt = min(cash, eq / slots)
                if amt <= 0:
                    continue
                cash -= amt
                pos[t] = {"sh": amt * (1 - COST / 2) / px, "px": px, "stop": px * (1 - dn), "tgt": px * (1 + up), "end": k + hz}
            pending = [x for x in newp if x[0] not in pos]
            eq = cash + sum(p["sh"] * (P[t][3][k] if not np.isnan(P[t][3][k]) else p["px"]) for t, p in pos.items())
            peak = max(peak, eq); mdd = min(mdd, eq / peak - 1)
        eq = cash + sum(p["sh"] * (P[t][3][k1 - 1] if not np.isnan(P[t][3][k1 - 1]) else p["px"]) for t, p in pos.items())
        return eq - 1, mdd, trades, wins

    starts = [cal.searchsorted(pd.Timestamp(y, m, 1)) for y in range(2017, 2026) for m in range(1, 13)]
    for yrs, L in ((1, 252), (2, 504)):
      for slots in (3,):
        for plan in PLANS:
            res = []
            for k0 in starts:
                k1 = k0 + L
                if k1 > len(cal):
                    continue
                res.append(run(plan, slots, k0, k1))
            r = np.array([x[0] for x in res]) * 100; dd = np.array([x[1] for x in res]) * 100
            tr = sum(x[2] for x in res); wn = sum(x[3] for x in res)
            ann = ((1 + r / 100) ** (1 / yrs) - 1) * 100
            print("S|" + json.dumps({"yrs": yrs, "ann_ge70": round(float((ann >= 70).mean() * 100), 1), "ann_ge100": round(float((ann >= 100).mean() * 100), 1),
                                     "ann_ge30": round(float((ann >= 30).mean() * 100), 1), "ann_med": round(float(np.median(ann)), 1),
                                     "slots": slots, "plan": plan, "windows": len(r), "med": round(float(np.median(r))),
                                     "p25": round(float(np.percentile(r, 25))), "p75": round(float(np.percentile(r, 75))),
                                     "min": round(float(r.min())), "max": round(float(r.max())), "ge360": round(float((r >= 360).mean() * 100), 1),
                                     "ge100": round(float((r >= 100).mean() * 100), 1), "neg": round(float((r < 0).mean() * 100), 1),
                                     
                                     "mdd_med": round(float(np.median(dd))), "mdd_worst": round(float(dd.min())),
                                     "trades_per_yr": round(tr / len(r) / 3, 1), "win": round(wn / max(tr, 1) * 100, 1)}, ensure_ascii=False))
    # เทียบ: ถือ S&P 500 (SPY ไม่มีใน universe → ใช้ค่าเฉลี่ยหุ้นทั้งหมดแบบเท่ากัน)
    print(f"เสร็จ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
