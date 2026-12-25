# ทดสอบว่า Yahoo มีประวัติราคา/วอลุ่มของ DR ไทยไหม (ไว้คิดมูลค่าซื้อขายเฉลี่ย 20 วัน)
import yfinance as yf
for s in ["NVDA80.BK", "KO80.BK", "MS06.BK", "JPMUS19.BK", "FPTVN19.BK", "TENCENT80.BK", "PNG80.BK", "AMGN06.BK"]:
    try:
        h = yf.Ticker(s).history(period="2mo", auto_adjust=False)
        if len(h):
            v = (h["Close"] * h["Volume"]).tail(20)
            print("DIAG|", s, len(h), "last", h.index[-1].date(), "avg20_mTHB", round(float(v.mean()) / 1e6, 2), "median", round(float(v.median()) / 1e6, 2))
        else:
            print("DIAG|", s, "no data")
    except Exception as e:
        print("DIAG|", s, "err", e)
