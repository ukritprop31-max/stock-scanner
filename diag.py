# ตรวจชุด 🔥 หลังเพิ่มตัวกรอง RSI เดือน/สัปดาห์
import json
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
html = requests.get(B, timeout=30).text
print("DIAG|page", "rsiOkS" in html)
d = requests.get(B + "data/scan.json", timeout=60).json()
DEF = {"th_index", "set100", "theme", "ipo", "thai_dr", "csi300", "nasdaq100", "sp500"}
rows = [r for r in d["rows"] if set(r["m"]) & DEF and (r.get("val") or 0) >= 10]
print("DIAG|updated", d["updated"], "has_rm", sum("rm" in r for r in d["rows"]))
base = [r for r in rows if (r.get("rsima") or 0) > 60 and 3 <= (r.get("atr") or 0) <= 5 and r.get("sqz")]
for r in base:
    th = r["t"].endswith(".BK")
    ok = th or ((r.get("rm") or 0) >= 50 and (r.get("rw") or 0) > 49)
    print("DIAG|", "PASS" if ok else "cut ", r["t"], "rm", r.get("rm"), "rw", r.get("rw"))
