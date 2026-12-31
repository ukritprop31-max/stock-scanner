# -*- coding: utf-8 -*-
"""
สแกนหุ้นทุกตลาด แล้วเขียนผลเป็นไฟล์ JSON ให้หน้าเว็บ (site/) อ่าน
รันอัตโนมัติบน GitHub Actions วันละ 2 รอบ (ดู .github/workflows/scan.yml)

หน้าเว็บจะกรองตามเงื่อนไขในเบราว์เซอร์เอง ไฟล์นี้จึงเก็บค่าของทุกหุ้นไว้
"""
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import scanner_core as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site", "data")
CHART_MIN_RSIMA = 55      # เก็บไฟล์กราฟเฉพาะหุ้นที่ RSI-MA ถึงระดับนี้ (+ หุ้นตามธีม/หุ้นไทยทุกตัว)
CHART_BARS = 600          # จำนวนแท่งที่เก็บไว้แสดงในกราฟ (~2.4 ปี)
STREAK_TH = 70
R30_LEVEL = 30


def macd_days(ind):
    """จำนวนวันติดต่อกันที่ MACD อยู่เหนือ Signal (บวก) หรืออยู่ใต้ (ลบ) นับถึงวันล่าสุด"""
    diff = (ind["macd"] - ind["msig"]).dropna().values[::-1]
    if not len(diff):
        return None
    above = diff[0] > 0
    n = 0
    for v in diff:
        if (v > 0) == above:
            n += 1
        else:
            break
    return n if above else -n


# ---------------------------------------------------------------------------
# 🌟 หุ้นมีอนาคต: ตัวเลขบริษัท (อัตโนมัติทุกรอบ) + ผลวิเคราะห์เรื่องของธุรกิจ (story.json)
# ---------------------------------------------------------------------------
STORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "story.json")
PICKS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picks.json")
CYCLICAL = {"Energy", "Basic Materials"}     # โตตามราคาสินค้าโภคภัณฑ์ ไม่นับเป็นการเติบโตของธุรกิจ


def load_story():
    try:
        with open(STORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def fund_check(t, fd):
    """ตัวเลขผ่านเกณฑ์หุ้นมีอนาคตไหม -> (True/False/None ถ้าไม่มีข้อมูล, รายการเหตุผลที่ไม่ผ่าน)"""
    if not fd or fd.get("rg") is None:
        return None, ["ไม่มีข้อมูลงบ"]
    why = []
    if fd["rg"] < 0.25:
        why.append("ยอดขายโตไม่ถึง 25%")
    if fd.get("fcf") != 1:
        why.append("กระแสเงินสดอิสระไม่เป็นบวก" if fd.get("fcf") == -1 else "ไม่มีข้อมูลกระแสเงินสด")
    if fd.get("sec") in CYCLICAL:
        why.append("ธุรกิจโตตามราคาสินค้าโภคภัณฑ์")
    if "." not in t and fd.get("mc") and fd["mc"] >= 3e11:
        why.append("บริษัทใหญ่เกิน $300B")
    return not why, why


def dca_ok(r):
    """พอร์ตจาก passD ใน index.html: 🌱 DCA ปันผลโต"""
    dg = r.get("dg")
    if not dg:
        return False
    dy = r.get("dy") or 0
    if not (dy >= 1.5 or (dy >= 1 and (dg.get("dcagr") or 0) >= 15)):
        return False
    if not ((r.get("d200") or -1) > 0 and r.get("u50") is True):
        return False
    if r.get("peNeg") or (r.get("pe") is not None and r["pe"] > 30):
        return False
    po = (r.get("fd") or {}).get("po")
    if po is not None and po > 0.8:
        return False
    return (dg.get("drv") or 0) >= 0.3


def sets_of(r):
    """พอร์ตจากเงื่อนไขชุดในหน้าเว็บ (ต้องตรงกับ passW/passN/passQ/passS/passB ใน index.html)"""
    g = lambda k: r.get(k)
    num = lambda k: g(k) if isinstance(g(k), (int, float)) else None
    rsima, atr, rsi = num("rsima"), num("atr"), num("rsi")
    atr35 = atr is not None and 3 <= atr <= 5
    shot = rsi is not None and rsi > 50 and g("rib6") and (num("macd") or 0) > 0 and (num("msig") or 0) > 0
    th = r["t"].endswith(".BK")
    rs_ok = th or (num("rm") is not None and g("rm") >= 50 and num("rw") is not None and g("rw") > 49)
    bk, bkc, c = num("bk"), num("bkc"), num("c")
    bk_ok = bk is not None and bk < 5 and (bkc or 0) > 0 and not (c is not None and bkc and (1 - c / bkc) * 100 > 8)
    out = []
    if rsima is not None and rsima > 70 and shot and atr35:
        out.append("W")
    if g("nb") is not None and g("nb") < 800 and g("r3") and rsima is not None and rsima > 70 and atr35:
        out.append("N")
    if bk_ok and g("bksq") and g("bknh"):
        out.append("Q")
    if rsima is not None and rsima > 60 and atr35 and g("sqz") and rs_ok:
        out.append("S")
    if bk_ok and atr is not None and atr >= 2.5 and shot:
        out.append("B")
    return out


def pe_fields(rec, close):
    """P/E จากกำไรต่อหุ้นที่เก็บไว้ + ข้อมูลพื้นฐานสำหรับคะแนนถือยาว (fd)"""
    if not rec:
        return {}
    out = {}
    if rec.get("eq"):
        out["pe"] = round(close / rec["eq"], 1)
    elif rec.get("neg"):
        out["peNeg"] = True
    else:
        out["peNA"] = True
    f = dict(rec.get("f") or {})
    if f.get("feq"):
        f["fpe"] = round(close / f.pop("feq"), 1)
    f.pop("v", None)
    dr = f.pop("dr", None)
    if dr and close:
        out["dy"] = round(dr / close * 100, 2)           # อัตราปันผลต่อปี (%) จากราคาล่าสุด
    if f:
        out["fd"] = f
    return out


def hourly_fields(hdf):
    """ค่ารายชั่วโมงล่าสุด: RSI 14, MACD เหนือ/ใต้ Signal กี่แท่ง, MACD กำลังขึ้นไหม, เวลาแท่งล่าสุด (เวลาไทย)"""
    if hdf is None or len(hdf) < 60:
        return {}
    try:
        hi = C.indicators(hdf)
        m = hi["macd"].dropna()
        px = float(hdf["Close"].iloc[-1])
        ok800 = len(hdf) >= 800                       # EMA800 รายชั่วโมงต้องมีข้อมูลอย่างน้อย 800 แท่ง
        e = {n: float(hi[f"ema{n}"].iloc[-1]) for n in C.EMA_LENS}
        rib6 = ok800 and all(e[a] > e[b] for a, b in zip(C.EMA_LENS[:-1], C.EMA_LENS[1:]))
        sig = float(hi["msig"].iloc[-1])
        ext = {"hrib6": bool(rib6), "hmp": bool(m.iloc[-1] > 0), "hsp": bool(sig > 0),
               "hsg": C._f(sig / px * 100, 3), "he12": C._f(e[12], 4)}
        if ok800:
            below = (hi["ema12"] < hi["ema800"]).values
            ext["he800"] = C._f(e[800], 4)
            ext["hx"] = bool(below[-1] and sig < 0)   # ชอตควรออก: EMA12 อยู่ใต้ EMA800 และ Signal < 0
            if below[-1]:                             # EMA12 ตัดลงใต้ EMA800 มากี่แท่งแล้ว
                k = 0
                while k < len(below) and below[-1 - k]:
                    k += 1
                ext["hxb"] = k
        return {**ext, "hrsi": C._f(hi["rsi"].iloc[-1]), "hmb": macd_days(hi),
                "hup": bool(m.iloc[-1] > m.iloc[-4]) if len(m) > 4 else None,
                "hmz": C._f(float(m.iloc[-1] / hdf["Close"].iloc[-1] * 100), 3),
                "ht": hdf.index[-1].tz_convert("Asia/Bangkok").strftime("%d/%m %H:%M")}
    except Exception:
        return {}


def weekly_fields(df):
    """ค่ารายสัปดาห์: RSI 14, MACD 12,26,9 (เป็น % ของราคา 10 สัปดาห์ล่าสุด), จำนวนสัปดาห์ที่ MACD เหนือ/ใต้ Signal"""
    try:
        wk = C.weekly(df)
        if len(wk) < 40:
            return {}
        wi = C.indicators(wk)
        return {"wrsi": C._f(wi["rsi"].iloc[-1]), "wrsima": C._f(wi["rsima"].iloc[-1]),
                # 30 สัปดาห์ล่าสุด (ใหม่สุดอยู่หน้า): ใช้หา Shot และ "ความชัน" ของ RSI/MACD ในหน้าเว็บ
                "wmzs": [round(float(v), 3) for v in (wi["macd"] / wk["Close"] * 100).dropna().values[::-1][:30]],
                "wrs": [round(float(v), 1) for v in wi["rsi"].dropna().values[::-1][:30]],
                "wmdays": macd_days(wi)}
    except Exception:
        return {}


def closed_rsi(df):
    """RSI 14 ของสัปดาห์ / เดือนที่ปิดแล้ว (ไม่นับแท่งที่ยังไม่จบ) — ใช้กรองชุด 🔥 ตามผลทดสอบรอบ 40"""
    def _rsi(s, n=14):
        d = s.diff()
        up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
        return 100 - 100 / (1 + up / dn)
    out = {}
    try:
        last = df.index[-1]
        for key, rule in (("rw", "W-FRI"), ("rm", "ME")):
            s = df["Close"].resample(rule).last().dropna()
            s = s[s.index <= last]                       # ตัดแท่งสัปดาห์/เดือนที่ยังไม่ปิด
            if len(s) >= 20:
                out[key] = C._f(_rsi(s).iloc[-1], 1)
    except Exception:
        pass
    return out


def breakout_fields(df, ind, days=5):
    """เบรกเอาต์ (ผลทดสอบย้อนหลังดีสุด): ปิดทะลุ High 20 วัน + วอลุ่ม >1.5x เฉลี่ย 20 วัน
    + สัปดาห์ขาขึ้น (MACD>Signal, RSI 50-70) + ATR 14 ≥2.5% ของราคา
    bk = เบรกล่าสุดกี่วันทำการก่อน (0 = วันนี้, ดูย้อน 'days' วัน), bkc = ราคาปิดวันเบรก (ราคาตั้งรับ),
    bkt = หลังวันเบรกราคาเคยย่อลงมาแตะราคาตั้งรับแล้วหรือยัง, atr = ATR% ล่าสุด"""
    try:
        c, v = df["Close"], df["Volume"]
        pc = c.shift(1)
        tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean() / c * 100
        a14, a50 = tr.rolling(14).mean(), tr.rolling(50).mean()
        e20 = C.ema(c, 20)
        out = {"atr": C._f(atr.iloc[-1]),
               "sqz": bool(a14.iloc[-1] < 0.8 * a50.iloc[-1]),                     # ATR บีบตัว (ATR14 < 0.8×ATR50)
               "pb": bool(abs(c.iloc[-1] - e20.iloc[-1]) <= a14.iloc[-1])}         # ย่อใกล้ EMA20 ไม่เกิน 1 ATR
        wk = C.weekly(df)
        if df.index[-1].weekday() < 4:       # สัปดาห์นี้ยังไม่จบ -> ใช้สัปดาห์ที่ปิดแล้ว (ให้ตรงกับที่ทดสอบย้อนหลัง)
            wk = wk.iloc[:-1]
        wi = C.indicators(wk)
        w_up = ((wi["macd"] > wi["msig"]) & wi["rsi"].between(50, 70)).reindex(df.index, method="ffill").fillna(False)
        brk = (c > df["High"].shift(1).rolling(20).max()) & (v > 1.5 * v.rolling(20).mean())
        sig = (brk & w_up & (atr >= 2.5) & ind["ema200"].notna()).fillna(False).values
        sqz_s = (a14 < 0.8 * a50).fillna(False).values
        hi250 = df["High"].rolling(250).max().values
        for k in range(min(days, len(sig))):
            i = len(sig) - 1 - k
            if sig[i]:
                bkc = float(c.iloc[i])
                after = df["Low"].iloc[i + 1:]
                out.update({"bk": k, "bkc": C._f(bkc, 4), "bkt": bool(len(after) and after.min() <= bkc),
                            "bkv": C._f(float(v.iloc[i] / v.iloc[i - 20:i].mean()), 1),
                            "bksq": bool(sqz_s[max(0, i - 10):i].any()),                 # ATR บีบใน 10 วันก่อนวันเบรก
                            "bknh": bool(df["High"].iloc[i] >= hi250[i])})              # วันเบรกทำ New High 52 สัปดาห์
                break
        return out
    except Exception:
        return {}


def load_rr():
    """หุ้นทนบอนด์ยีลด์ (คำนวณสัปดาห์ละครั้งโดย backtest14.py → rate_resilient.json)"""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rate_resilient.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def load_dca():
    """หุ้นแม่ DR ที่ปันผลไม่ลด 6 ปี + ยอดขายโตทุกปี (dca_screen.py → dca_dr.json สัปดาห์ละครั้ง)"""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dca_dr.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def regime(data):
    """ทิศทางตลาด: ดัชนีปิดเหนือหรือใต้ EMA200 (SET และ S&P 500)"""
    out = {}
    src = {"SET": data.get("SET.INDEX"), "S&P 500": None}
    try:
        src["S&P 500"] = C.download_prices(["^GSPC"]).get("^GSPC")
    except Exception as e:
        print("S&P 500:", e)
    if src["SET"] is None:
        try:
            src["SET"] = C.fetch_th_indexes(["SET.INDEX"]).get("SET.INDEX")
        except Exception as e:
            print("SET:", e)
    for k, df in src.items():
        if df is None or len(df) < 210:
            continue
        e200 = float(C.ema(df["Close"], 200).iloc[-1]); c = float(df["Close"].iloc[-1])
        out[k] = {"c": round(c, 2), "e200": round(e200, 2), "up": c > e200, "d": round((c / e200 - 1) * 100, 2),
                  "date": df.index[-1].strftime("%Y-%m-%d")}
    print("ทิศทางตลาด:", out)
    return out


def months(today, d):
    return round((today - d).days / 30.44, 1) if d is not None else None


def main():
    os.makedirs(OUT, exist_ok=True)
    cdir = os.path.join(OUT, "c")
    shutil.rmtree(cdir, ignore_errors=True)
    os.makedirs(cdir)

    markets, errors, info = {}, [], []
    dr = C.refresh_dr_list()          # อัปเดตรายชื่อ DR จาก set.or.th ทุกครั้งที่สแกน
    if dr is None:
        info.append("รายชื่อ DR: ใช้ชุดล่าสุดที่เก็บไว้ (รอบนี้ดึงจาก set.or.th ไม่ได้)")
    elif dr[0] or dr[2]:
        msg = []
        if dr[1]:
            msg.append("DR ใหม่: " + ", ".join(dr[1][:30]) + (" …" if len(dr[1]) > 30 else ""))
        if dr[2]:
            msg.append("DR ที่ถอนออก: " + ", ".join(dr[2][:30]))
        info.append(" · ".join(msg))
    for key, (label, _) in C.UNIVERSES.items():
        try:
            for t in C.get_universe(key):
                markets.setdefault(t, []).append(key)
            print(f"{label}: ok")
        except Exception as e:
            errors.append(f"{label}: โหลดรายชื่อไม่ได้ ({e})")
            print(errors[-1])
    tickers = list(markets)
    print(f"รวม {len(tickers)} ตัว — กำลังดึงราคา…")

    data = C.download_prices(tickers, lambda d, t: print(f"  {d}/{t}", flush=True))
    pe_cache = C.refresh_pe(list(data.keys()))
    rr = load_rr()
    dca = load_dca()
    story = (load_story() or {}).get("stocks", {})
    dstory = (load_story() or {}).get("dca", {})
    # รายชั่วโมง: เฉพาะกลุ่มที่ใช้หาจังหวะเข้า (หุ้นธีม, SET100, หุ้นแม่ DR ไทย, Nasdaq-100)
    HOURLY_MKTS = {"theme", "set100", "thai", "thai_dr", "nasdaq100"}
    hourly = C.download_hourly([t for t in data if set(markets.get(t, [])) & HOURLY_MKTS], period="730d")
    always_chart = {"theme", "thai", "thai_dr", "set100", "th_index"}
    dr_map = {x["y"]: x for x in C.load_dr()}     # หุ้นแม่ -> รายชื่อ DR ในไทย
    rows = []
    for t, df in data.items():
        if len(df) < 20:                 # หุ้นเข้าตลาดใหม่ก็แสดงได้ (ดูกราฟ/ค้นหา) แม้ RSI-MA ยังคำนวณไม่ได้
            continue
        try:
            ind = C.indicators(df)
            rsima = C._f(ind["rsima"].iloc[-1])
            if rsima is None and len(df) >= 60:
                continue
            close = float(df["Close"].iloc[-1])
            prev = float(df["Close"].iloc[-2])
            today = df.index[-1]
            e = {n: C._f(ind[f"ema{n}"].iloc[-1], 4) for n in C.EMA_LENS}
            ribbon = all(e[a] is not None and e[b] is not None and e[a] > e[b]
                         for a, b in zip(C.EMA_LENS[:5], C.EMA_LENS[1:5]))
            rib6 = len(df) >= 800 and all(e[a] is not None and e[b] is not None and e[a] > e[b]
                                          for a, b in zip(C.EMA_LENS[:-1], C.EMA_LENS[1:]))
            nl, nh = C.lows_highs(df)
            t30 = df.index[(ind["rsima"] <= R30_LEVEL).fillna(False).values]
            r30 = t30[-1] if len(t30) else None
            streak = 0
            for v in ind["rsima"].iloc[::-1]:
                if not np.isnan(v) and v > STREAK_TH:
                    streak += 1
                else:
                    break
            # ค่าต่ำสุดสะสมของ RSI-MA ย้อนหลังจากวันนี้ -> ใช้หาว่า "ชนระดับ L ครั้งล่าสุดเมื่อไหร่" ได้ทุกระดับในหน้าเว็บ
            rmin, cur = [], 1e9
            rs = ind["rsima"].dropna()
            for dt, v in zip(rs.index[::-1], rs.values[::-1]):
                if v < cur:
                    cur = float(v)
                    rmin.append([(today - dt).days, round(cur, 2)])
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in t)
            has_chart = (rsima or 0) >= CHART_MIN_RSIMA or len(df) < 800 or any(m in always_chart for m in markets[t])
            rows.append({
                "t": t, "m": markets[t], "c": C._f(close, 4), "chg": C._f((close / prev - 1) * 100),
                "rsi": C._f(ind["rsi"].iloc[-1]), "rsima": rsima, "streak": streak, "e12": e[12],
                "macd": C._f(ind["macd"].iloc[-1], 4), "msig": C._f(ind["msig"].iloc[-1], 4),
                "mdays": macd_days(ind),
                **weekly_fields(df),
                **closed_rsi(df),
                **hourly_fields(hourly.get(t)),
                **pe_fields(pe_cache.get(t), close),
                **breakout_fields(df, ind),
                **({"rr": rr["stocks"][t]} if t in rr.get("stocks", {}) else {}),
                **({"dg": dca["stocks"][t]} if t in dca.get("stocks", {}) else {}),
                # MACD เทียบเป็น % ของราคา 10 วันล่าสุด (ใหม่สุดอยู่หน้า) ใช้หา "MACD กลับมาแตะโซน 0"
                "mzs": [round(float(v), 3) for v in (ind["macd"] / df["Close"] * 100).dropna().values[::-1][:10]],
                "d800": C._f((close / e[800] - 1) * 100) if e[800] else None,
                "d200": C._f((close / e[200] - 1) * 100) if e[200] else None,
                "u50": bool(e[50] and e[200] and e[50] > e[200]),               # EMA50 เหนือ EMA200 (แนวโน้มใหญ่ยังขึ้น)
                "ribbon": ribbon, "rib6": bool(rib6), "a800": bool(e[800] and close > e[800]),
                "nb": len(df),                                                   # จำนวนวันที่มีข้อมูล (หุ้นใหม่ < 800)
                "r3": bool(len(df) >= 50 and e[12] and e[26] and e[50] and e[12] > e[26] > e[50]),   # EMA 12>26>50
                **({"ip0": C._f(float(df["Close"].iloc[0]), 4)} if len(df) < 1200 else {}),   # ราคาปิดวันแรกที่มีข้อมูล ≈ ราคาเข้าตลาด
                "val": C._f(float(df["Volume"].tail(20).mean() or 0) * close / 1e6, 1),
                "nl_m": months(today, nl), "nh_d": (today - nh).days if nh is not None else None,
                "r30_m": months(today, r30), "rmin": rmin, "date": today.strftime("%Y-%m-%d"),
                "f": safe if has_chart else None,
            })
            fok, fwhy = fund_check(t, rows[-1].get("fd"))
            rows[-1]["fok"] = fok
            if fwhy and fok is False:
                rows[-1]["fwhy"] = fwhy
            if t in story:
                rows[-1]["st"] = story[t]
            if t in dstory:
                rows[-1]["sd"] = dstory[t]
            if t in C.NAMES:
                rows[-1]["nm"] = C.NAMES[t]
            if t in dr_map:
                rows[-1]["dr"] = dr_map[t]["drs"]
                rows[-1]["nm"] = dr_map[t]["name"].title()
            if has_chart:
                write_chart(os.path.join(cdir, safe + ".json"), t, df, ind, nl, nh, r30, hourly.get(t))
        except Exception as ex:
            print(f"ข้าม {t}: {ex}")

    # ประกบคู่หุ้นจีน A-share <-> H-share (ทั้งสองตัวต้องอยู่ในรอบสแกน)
    by_t = {r["t"]: r for r in rows}
    n_pair = 0
    for h, a in C.load_ah_pairs().items():
        if h in by_t and a in by_t:
            by_t[h].setdefault("pair", []).append(a)
            by_t[a].setdefault("pair", []).append(h)
            n_pair += 1
            for t in (h, a):          # ให้มีไฟล์กราฟทั้งคู่ เพื่อกดสลับดูได้
                r = by_t[t]
                if not r["f"]:
                    r["f"] = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in t)
                    df = data[t]
                    ind = C.indicators(df)
                    nl, nh = C.lows_highs(df)
                    t30 = df.index[(ind["rsima"] <= R30_LEVEL).fillna(False).values]
                    write_chart(os.path.join(cdir, r["f"] + ".json"), t, df, ind, nl, nh,
                                t30[-1] if len(t30) else None)
    print(f"ประกบคู่ A/H ได้ {n_pair} คู่")

    shot = [r for r in rows if r.get("mzs") and any(abs(v) <= 0.5 for v in r["mzs"][:5]) and 68 <= (r["rsi"] or 0) <= 72]
    print("SHOT (MACD แตะโซน 0 ใน 5 วัน + RSI 68-72):",
          ", ".join(f'{r["t"]}(RSI {r["rsi"]}, MACD {r["mzs"][0]:+.2f}%)' for r in sorted(shot, key=lambda r: -r["rsi"])))

    wshot = [r for r in rows if r.get("wmzs") and any(abs(v) <= 0.5 for v in r["wmzs"][:5]) and 48 <= (r.get("wrsi") or 0) <= 70]
    print(f"SHOT-W (MACD สัปดาห์แตะโซน 0 ใน 5 สัปดาห์ + RSI สัปดาห์ 48-70): {len(wshot)} ตัว:",
          ", ".join(f'{r["t"]}(RSI {r["wrsi"]}, MACD {r["wmzs"][0]:+.2f}%)' for r in sorted(wshot, key=lambda r: -r["wrsi"])))

    def slope(a, n=20):
        if not a or len(a) < n:
            return None
        y = np.array(a[:n][::-1]); return float(np.polyfit(np.arange(n), y, 1)[0])
    sl = [r for r in rows if (slope(r.get("wrs")) or -9) >= 0.8 and (r.get("wrsi") or 0) >= 60
          and (slope(r.get("wmzs")) or -9) >= 0.15 and (r.get("wmdays") or 0) >= 8]
    print(f"SLOPE-W (RSI สัปดาห์ชัน>=0.8, MACD สัปดาห์ชัน>=0.15%, เหนือ Signal>=8 สัปดาห์): {len(sl)} ตัว:",
          ", ".join(f'{r["t"]}(RSI {r["wrsi"]}, +{slope(r["wrs"]):.2f}/wk)' for r in sorted(sl, key=lambda r: -slope(r["wrs"]))[:40]))

    hs = [r for r in rows if r.get("hmb") and 1 <= r["hmb"] <= 3 and r.get("hup") and 60 <= (r.get("hrsi") or 0) <= 75]
    print(f"SHOT-H (MACD 1 ชม. ตัดขึ้นใน 3 แท่ง + กำลังขึ้น + RSI 1 ชม. 60-75): {len(hs)} ตัว:",
          ", ".join(f'{r["t"]}(RSI {r["hrsi"]}, {r["hmb"]} แท่ง, {r["ht"]})' for r in hs[:40]))

    sd = [r["t"] for r in rows if (r.get("rsi") or 0) > 50 and r.get("rib6") and (r.get("macd") or 0) > 0 and (r.get("msig") or 0) > 0]
    sh = [r["t"] for r in rows if (r.get("hrsi") or 0) > 47 and r.get("hrib6") and r.get("hmp") and r.get("hsp")]
    print(f"ชอตเข้าซื้อรายวัน {len(sd)} ตัว: {', '.join(sd[:40])}")
    print(f"ชอตเข้าซื้อ 1 ชม. {len(sh)} ตัว: {', '.join(sh[:40])}")
    print(f"มี EMA800 รายชั่วโมง {sum(1 for r in rows if r.get('he800') is not None)} ตัว · ชอตควรออก (1 ชม.) {sum(1 for r in rows if r.get('hx'))} ตัว")
    print(f"ข้อมูลพื้นฐาน {sum(1 for r in rows if r.get('fd'))} ตัว · มีปันผล {sum(1 for r in rows if r.get('dy'))} ตัว · ปันผล ≥4%: "
          + ", ".join(r["t"] for r in sorted(rows, key=lambda r: -(r.get("dy") or 0)) if (r.get("dy") or 0) >= 4)[:600])
    bk = [r for r in rows if r.get("bk") is not None]
    print(f"BREAKOUT (ทะลุ High 20 วัน + วอลุ่ม 1.5x + สัปดาห์ขึ้น + ATR≥2.5% ภายใน 5 วัน): {len(bk)} ตัว:",
          ", ".join(f'{r["t"]}({r["bk"]} วันก่อน, ตั้งรับ {r["bkc"]})' for r in sorted(bk, key=lambda r: r["bk"])[:60]))

    # รายชื่อหุ้นที่ผ่านชุดวันนี้ -> picks.json ให้ระบบวิเคราะห์เรื่องของธุรกิจทำงานต่อ (บันทึกกลับเข้า repo)
    picks = []
    for r in rows:
        ss = sets_of(r)
        if ss and (r.get("val") or 0) >= 10:
            fd = r.get("fd") or {}
            picks.append({"t": r["t"], "sets": ss, "fok": r.get("fok"), "nm": r.get("nm"), "dr": r.get("dr"),
                          "sec": fd.get("sec"), "ind": fd.get("ind"), "rg": fd.get("rg"), "val": r.get("val"),
                          "st": (r.get("st") or {}).get("d")})
    picks.sort(key=lambda x: (x["fok"] is not True, not x["dr"], -(x["val"] or 0)))
    dca_p = [{"t": r["t"], "nm": r.get("nm"), "dr": (r.get("dg") or {}).get("drb"), "dy": r.get("dy"),
              "dcagr": (r.get("dg") or {}).get("dcagr"), "pe": r.get("pe"), "sd": (r.get("sd") or {}).get("d")}
             for r in rows if dca_ok(r)]
    with open(PICKS_FILE, "w", encoding="utf-8") as f:
        json.dump({"date": max((r["date"] for r in rows), default=None), "picks": picks, "dca": dca_p},
                  f, ensure_ascii=False, indent=0)
    print(f"🌱 DCA ผ่าน {len(dca_p)} ตัว: " + ", ".join(x["t"] for x in dca_p))
    print(f"🌟 ตัวเลขผ่าน {sum(1 for r in rows if r.get('fok'))} ตัว · ผ่านชุดวันนี้ {len(picks)} ตัว "
          f"(ตัวเลขผ่าน {sum(1 for x in picks if x['fok'])} · วิเคราะห์เรื่องแล้ว {sum(1 for x in picks if x['st'])})")

    missing = len(tickers) - len(data)
    if missing:
        errors.append(f"ดึงข้อมูลไม่ได้ {missing} ตัว (ชื่อย่อผิดหรือเลิกซื้อขาย)")
    out = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "markets": {k: v[0] for k, v in C.UNIVERSES.items()},
        "count": len(rows), "errors": errors, "info": info, "drq": C.DR_QUOTES, "dca_updated": dca.get("updated"), "story_updated": (load_story() or {}).get("updated"),
        "dr_updated": json.load(open(C.DR_FILE, encoding="utf-8")).get("fetched") if os.path.exists(C.DR_FILE) else None,
        "regime": regime(data),
        "rr_info": {k: rr[k] for k in ("updated", "count", "episodes") if k in rr},
        "rows": rows,
    }
    with open(os.path.join(OUT, "scan.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"เสร็จ: {len(rows)} ตัว, กราฟ {sum(1 for r in rows if r['f'])} ไฟล์")
    if not rows:
        sys.exit("ไม่มีข้อมูลเลย — Yahoo อาจปิดกั้นชั่วคราว")


def write_chart(path, t, df, ind, nl, nh, r30, hdf=None):
    tail = df.tail(CHART_BARS)
    idx = tail.index
    times = [d.strftime("%Y-%m-%d") for d in idx]

    def ser(s, nd):
        s = s.reindex(idx)
        return [None if np.isnan(v) else round(float(v), nd) for v in s]

    obj = {
        "t": t, "time": times,
        "o": ser(tail["Open"], 4), "h": ser(tail["High"], 4), "l": ser(tail["Low"], 4),
        "c": ser(tail["Close"], 4), "v": [int(v) if not np.isnan(v) else 0 for v in tail["Volume"]],
        "ema": {str(n): ser(ind[f"ema{n}"], 4) for n in C.EMA_LENS},
        "rsi": ser(ind["rsi"], 2), "rsima": ser(ind["rsima"], 2),
        "macd": ser(ind["macd"], 4), "msig": ser(ind["msig"], 4),
        "nl": nl.strftime("%Y-%m-%d") if nl is not None and nl >= idx[0] else None,
        "nh": nh.strftime("%Y-%m-%d") if nh is not None and nh >= idx[0] else None,
        "r30": r30.strftime("%Y-%m-%d") if r30 is not None and r30 >= idx[0] else None,
    }
    try:                                    # กราฟรายสัปดาห์ (ใช้ข้อมูลทั้งหมด ~5 ปี)
        wk = C.weekly(df)
        wi = C.indicators(wk)
        wt = [d.strftime("%Y-%m-%d") for d in wk.index]
        wser = lambda s, nd: [None if np.isnan(v) else round(float(v), nd) for v in s]
        obj["w"] = {
            "time": wt, "o": wser(wk["Open"], 4), "h": wser(wk["High"], 4), "l": wser(wk["Low"], 4),
            "c": wser(wk["Close"], 4), "v": [int(v) if not np.isnan(v) else 0 for v in wk["Volume"]],
            "ema": {str(n): wser(wi[f"ema{n}"], 4) for n in C.EMA_LENS if n != 800},
            "rsi": wser(wi["rsi"], 2), "rsima": wser(wi["rsima"], 2),
            "macd": wser(wi["macd"], 4), "msig": wser(wi["msig"], 4),
        }
    except Exception:
        pass
    if hdf is not None:                     # กราฟรายชั่วโมง 300 แท่งล่าสุด (เวลาเลื่อนเป็นเวลาไทย)
        try:
            hi = C.indicators(hdf)
            tail = hdf.tail(300)
            ix = tail.index
            hser = lambda s, nd: [None if np.isnan(v) else round(float(v), nd) for v in s.reindex(ix)]
            obj["h"] = {
                "time": [int(d.timestamp()) + 7 * 3600 for d in ix],
                "o": hser(tail["Open"], 4), "h": hser(tail["High"], 4), "l": hser(tail["Low"], 4),
                "c": hser(tail["Close"], 4), "v": [int(v) if not np.isnan(v) else 0 for v in tail["Volume"]],
                "ema": {str(n): hser(hi[f"ema{n}"], 4) for n in C.EMA_LENS if n != 800},
                "rsi": hser(hi["rsi"], 2), "rsima": hser(hi["rsima"], 2),
                "macd": hser(hi["macd"], 4), "msig": hser(hi["msig"], 4),
            }
        except Exception:
            pass
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
