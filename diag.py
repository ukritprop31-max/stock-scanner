# ทำไม RBRK ไม่เข้าชุดไหน
import json
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
d = requests.get(B + "data/scan.json", timeout=60).json()
print("DIAG|updated", d["updated"])
r = next((x for x in d["rows"] if x["t"] == "RBRK"), None)
keys = ["c", "chg", "m", "nb", "ip0", "rsima", "rsi", "rib6", "r3", "macd", "msig", "atr", "sqz", "rm", "rw", "bk", "bkc", "bksq", "bknh", "d200", "u50", "val", "pe", "dy", "dr"]
print("DIAG|row", json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False) if r else "missing")
