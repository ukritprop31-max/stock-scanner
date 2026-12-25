# ตรวจชุด 🌱 DCA ปันผลโต (DR) บนเว็บที่เผยแพร่
import json
import requests
B = "https://ukritprop31-max.github.io/stock-scanner/"
html = requests.get(B, timeout=30).text
print("DIAG|page_dca", "passD" in html and 'data-m="d"' in html)
d = requests.get(B + "data/scan.json", timeout=60).json()
Q = d.get("drq") or {}
print("DIAG|updated", d["updated"], "dca_updated", d.get("dca_updated"), "rows_with_dg", sum(1 for r in d["rows"] if r.get("dg")))
out = []
for r in d["rows"]:
    g = r.get("dg")
    if not g:
        continue
    drs = r.get("dr") or []
    for p in r.get("pair") or []:
        pass
    best = max(((s, (Q.get(s) or {}).get("val")) for s in drs if (Q.get(s) or {}).get("val") is not None), key=lambda x: x[1], default=None)
    po = (r.get("fd") or {}).get("po")
    ok = (r.get("dy") or 0) >= 1.5 and not (po is not None and po > 0.8) and best and best[1] >= 1
    out.append((ok, r["t"], r.get("nm"), r.get("dy"), g["dcagr"], g["rcagr"], po, best, r.get("d200")))
out.sort(key=lambda x: (not x[0], -((x[3] or 0) + x[4] / 2 + x[5] / 4)))
for x in out:
    print("DIAG|" + ("PASS " if x[0] else "---- ") + json.dumps(x[1:], ensure_ascii=False))
# rerun
