# ตรวจว่าทำไมหุ้นตัวหนึ่งไม่ผ่านชุด 🏆 / ⭐ (ใช้ข้อมูลเดียวกับเว็บ)
import json
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
d = requests.get(B + "data/scan.json", timeout=60).json()
print("DIAG|updated", d["updated"])
for t in ["CSCO"]:
    r = next((x for x in d["rows"] if x["t"] == t), None)
    if not r:
        print("DIAG|", t, "not found"); continue
    keys = ["c", "chg", "rsima", "rsi", "rib6", "ribbon", "macd", "msig", "atr", "bk", "bkc", "bkv", "val", "m", "d800", "streak"]
    print("DIAG|row", json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False))
    f = d["rows"]
