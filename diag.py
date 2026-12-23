# -*- coding: utf-8 -*-
"""ตรวจว่าชุดในเว็บเหลือกี่ตัว (อ่าน scan.json ที่เผยแพร่จริง)"""
import json
import urllib.request

d = json.load(urllib.request.urlopen("https://ukritprop31-max.github.io/stock-scanner/data/scan.json"))
rows = d["rows"]
print("updated", d.get("updated"))
sd = lambda r: (r.get("rsi") or 0) > 50 and r.get("rib6") and (r.get("macd") or 0) > 0 and (r.get("msig") or 0) > 0
for th in (60, 65, 70):
    x = [r for r in rows if (r.get("rsima") or 0) > th and sd(r) and r.get("atr") and 3 <= r["atr"] <= 5]
    print(f"RSIMA>{th}+SD+ATR3-5: {len(x)}", [(r["t"], ",".join(r.get("m", []))) for r in x][:30])
x = [r for r in rows if (r.get("rsima") or 0) > 70 and r.get("sqz")]
print("RSIMA>70+SQZ:", [(r["t"], ",".join(r.get("m", []))) for r in x])
x = [r for r in rows if r.get("bk") is not None and sd(r)]
print("BK+SD:", [(r["t"], r["bk"], ",".join(r.get("m", []))) for r in x])
print("rsima>70 count:", sum(1 for r in rows if (r.get("rsima") or 0) > 70), "of", len(rows))
