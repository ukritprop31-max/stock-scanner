# -*- coding: utf-8 -*-
"""ตรวจว่าชุดชนะบ่อยในเว็บเหลือกี่ตัวในแต่ละขั้น (อ่าน scan.json ที่เผยแพร่จริง)"""
import json
import urllib.request
from collections import Counter

d = json.load(urllib.request.urlopen("https://ukritprop31-max.github.io/stock-scanner/data/scan.json"))
rows = d["rows"]
print("updated", d.get("updated"), "rows", len(rows))
print("markets", Counter(m for r in rows for m in r.get("m", [])))
steps = [("RSI-MA>70", lambda r: (r.get("rsima") or 0) > 70),
         ("ชอตรายวัน", lambda r: (r.get("rsi") or 0) > 50 and r.get("rib6") and (r.get("macd") or 0) > 0 and (r.get("msig") or 0) > 0),
         ("ATR 3-5", lambda r: r.get("atr") is not None and 3 <= r["atr"] <= 5),
         ("มูลค่า ≥10", lambda r: (r.get("val") or 0) >= 10)]
cur = rows
for name, f in steps:
    cur = [r for r in cur if f(r)]
    print(f"หลัง {name}: {len(cur)}", [r["t"] for r in cur][:40])
print("has atr field:", sum(1 for r in rows if r.get("atr") is not None), "rib6:", sum(1 for r in rows if r.get("rib6")))
print("rsima>70 any:", [ (r['t'], r.get('rsima'), r.get('atr'), r.get('rib6')) for r in rows if (r.get('rsima') or 0) > 70][:30])
print("val sample:", [(r["t"], r.get("val")) for r in rows[:5]])
