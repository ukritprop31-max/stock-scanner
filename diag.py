# ตรวจหน้าเว็บที่เผยแพร่: มีชุด 🔥 และนับหุ้นที่ผ่านแต่ละชุด (ตลาดเริ่มต้น, มูลค่า ≥10 ล้าน)
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
html = requests.get(B, timeout=30).text
print("DIAG|page_4sets", "passQ" in html and 'data-m="q"' in html)
d = requests.get(B + "data/scan.json", timeout=60).json()
DEF = {"th_index", "set100", "theme", "thai_dr", "csi300", "nasdaq100", "sp500"}
shot = lambda r: (r.get("rsi") or 0) > 50 and r.get("rib6") and (r.get("macd") or 0) > 0 and (r.get("msig") or 0) > 0
atr = lambda r: r.get("atr") or 0
W = lambda r: (r.get("rsima") or 0) > 70 and shot(r) and 3 <= atr(r) <= 5
S = lambda r: (r.get("rsima") or 0) > 60 and 3 <= atr(r) <= 5 and bool(r.get("sqz"))
Bk = lambda r: r.get("bk") is not None and r["bk"] < 5 and (r.get("bkc") or 0) > 0 and atr(r) >= 2.5 and shot(r) and not (r.get("c") and (1 - r["c"] / r["bkc"]) * 100 > 8)
Q = lambda r: r.get("bk") is not None and r["bk"] < 5 and (r.get("bkc") or 0) > 0 and r.get("bksq") and r.get("bknh") and not (r.get("c") and (1 - r["c"] / r["bkc"]) * 100 > 8)
rs = [r for r in d["rows"] if set(r["m"]) & DEF and (r.get("val") or 0) >= 10]
print("DIAG|updated", d["updated"], "| W:", [r["t"] for r in rs if W(r)], "| B:", [r["t"] for r in rs if Bk(r)], "| S:", [r["t"] for r in rs if S(r)], "| Q:", [r["t"] for r in rs if Q(r)], "| has_bksq:", sum("bksq" in r for r in d["rows"]))
