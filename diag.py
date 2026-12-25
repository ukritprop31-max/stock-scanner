# ตรวจรายชื่อ 🌱 DCA ปันผลโต (DR) บนเว็บที่เผยแพร่ (ใช้เกณฑ์เดียวกับหน้าเว็บ)
import json
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
html = requests.get(B, timeout=30).text
print("DIAG|page", "drBest" in html)
d = requests.get(B + "data/scan.json", timeout=60).json()
print("DIAG|updated", d["updated"], "dca", d.get("dca_updated"))
out = []
for r in d["rows"]:
    g = r.get("dg")
    if not g:
        continue
    dy = r.get("dy") or 0; po = (r.get("fd") or {}).get("po")
    div_ok = dy >= 1.5 or (dy >= 1 and g["dcagr"] >= 15)
    ok = div_ok and not (po is not None and po > 0.8) and (g.get("drv") or 0) >= 0.3
    if ok:
        out.append((dy + g["dcagr"] / 2 + g["rcagr"] / 4, r["t"], r.get("nm"), dy, g["dcagr"], g["rcagr"], round(po * 100) if po else None, g.get("drb"), g.get("drv"), r.get("d200")))
for x in sorted(out, reverse=True):
    print("DIAG|" + json.dumps(x[1:], ensure_ascii=False))
