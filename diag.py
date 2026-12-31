import yfinance as yf, pandas as pd, numpy as np
import scanner_core as C
C.HISTORY_PERIOD = "10y"
d = C.download_prices(["ANET", "CSCO", "1318.HK", "^GSPC"])
for t, df in d.items():
    ind = C.indicators(df); c = df["Close"]
    E = {k: ind[f"ema{k}"].iloc[-1] for k in (12, 26, 50, 100, 200, 800)}
    pc = c.shift(1)
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1] / c.iloc[-1] * 100
    hi = df.High.iloc[-250:].max()
    print("D|", t, df.index[-1].date(), "nb", len(df), "close %.2f" % c.iloc[-1],
          "e50 %.2f d50 %+.1f%%" % (E[50], (c.iloc[-1] / E[50] - 1) * 100),
          "e200 %.2f d200 %+.1f%%" % (E[200], (c.iloc[-1] / E[200] - 1) * 100),
          "e800 %.2f" % E[800], "rsi %.1f rsima %.1f" % (ind["rsi"].iloc[-1], ind["rsima"].iloc[-1]),
          "atr %.2f" % atr, "hi250 %.2f off %+.1f%%" % (hi, (c.iloc[-1] / hi - 1) * 100),
          "e50>e200", E[50] > E[200], "rib", E[12] > E[26] > E[50] > E[100] > E[200],
          "ret20 %+.1f%% ret60 %+.1f%%" % ((c.iloc[-1] / c.iloc[-21] - 1) * 100, (c.iloc[-1] / c.iloc[-61] - 1) * 100))
