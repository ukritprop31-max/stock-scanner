# ตรวจหน้าเว็บ 5 ชุด + หุ้นใหม่ (ANT ฯลฯ)
import json
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
html = requests.get(B, timeout=30).text
print("DIAG|page_5sets", "passN" in html and 'data-m="n"' in html)
d = requests.get(B + "data/scan.json", timeout=60).json()
print("DIAG|updated", d["updated"], "count", d["count"], "ipo_market", d["markets"].get("ipo"))
ipo = [r for r in d["rows"] if "ipo" in r["m"]]
N = lambda r: r.get("nb") is not None and r["nb"] < 800 and r.get("r3") and (r.get("rsima") or 0) > 70 and 3 <= (r.get("atr") or 0) <= 5
print("DIAG|ipo_rows", len(ipo), [(r["t"], r.get("nb"), r.get("rsima"), r.get("atr"), r.get("r3"), r.get("ip0"), r.get("c")) for r in ipo])
print("DIAG|pass_new", [r["t"] for r in d["rows"] if N(r) and (r.get("val") or 0) >= 10])
a = next((r for r in d["rows"] if r["t"] == "ANT"), None)
print("DIAG|ANT", json.dumps({k: a.get(k) for k in ("c", "chg", "nb", "rsima", "rsi", "atr", "ip0", "f", "val")}) if a else "missing")
