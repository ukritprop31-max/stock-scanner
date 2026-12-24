# หา "ANT" ในข้อมูลสแกน + สถานะ ANET กับ 4 ชุด
import json
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
d = requests.get(B + "data/scan.json", timeout=60).json()
print("DIAG|updated", d["updated"], "count", d["count"])
hits = [r for r in d["rows"] if "ANT" in r["t"].upper() or "ANT" in (r.get("nm") or "").upper() or any("ANT" in x for x in (r.get("dr") or []))]
print("DIAG|hits", [(r["t"], r.get("nm"), r.get("dr"), r["m"]) for r in hits][:30])
shot = lambda r: (r.get("rsi") or 0) > 50 and r.get("rib6") and (r.get("macd") or 0) > 0 and (r.get("msig") or 0) > 0
for t in ["ANET"]:
    r = next((x for x in d["rows"] if x["t"] == t), None)
    if r:
        keys = ["c", "chg", "rsima", "rsi", "rib6", "macd", "msig", "atr", "sqz", "bk", "bkc", "bkv", "bksq", "bknh", "val", "m", "dr"]
        print("DIAG|row", json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False), "shot", shot(r))
    else:
        print("DIAG|", t, "not in scan")
