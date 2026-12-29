# ตรวจรายชื่อ 🌱 DCA ปันผลโต (DR) บนเว็บที่เผยแพร่ (ใช้เกณฑ์เดียวกับหน้าเว็บ)
import json
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
html = requests.get(B, timeout=30).text
print("DIAG|page", "upD" in html)
d = requests.get(B + "data/scan.json", timeout=60).json()
print("DIAG|updated", d["updated"], "dca", d.get("dca_updated"))
out = []
for r in d["rows"]:
    g = r.get("dg")
    if not g:
        continue
    dy = r.get("dy") or 0; po = (r.get("fd") or {}).get("po")
    div_ok = dy >= 1.5 or (dy >= 1 and g["dcagr"] >= 15)
    down = r.get("d200") is not None and r["d200"] < -15 and r.get("u50") is False
    pe_bad = r.get("peNeg") or (r.get("pe") is not None and r["pe"] > 30)
    up = r.get("d200") is not None and r["d200"] > 0 and r.get("u50") is True
    if up:
        print("DIAG|uptrend", r["t"], "dy", dy, "div_ok", div_ok, "pe", r.get("pe"), "po", po, "drv", g.get("drv"))
    ok = div_ok and up and not pe_bad and not (po is not None and po > 0.8) and (g.get("drv") or 0) >= 0.3
    if not ok and (g.get("drv") or 0) >= 0.3 and div_ok:
        print("DIAG|cut", r["t"], "down" if down else "", ("pe %s" % r.get("pe")) if pe_bad else "", "po" if (po is not None and po > 0.8) else "")
    if ok:
        out.append((dy * 1.5 + min(g["dcagr"], 20) / 4 + min(g["rcagr"], 20) / 4, r["t"], r.get("nm"), dy, g["dcagr"], g["rcagr"], r.get("pe"), g.get("drb"), g.get("drv"), r.get("d200"), r.get("u50")))
for x in sorted(out, reverse=True):
    print("DIAG|" + json.dumps(x[1:], ensure_ascii=False))
# rerun
