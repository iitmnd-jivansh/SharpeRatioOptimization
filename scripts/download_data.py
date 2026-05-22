import yfinance as yf
import pandas as pd
import os

tickers = ["^NSEI", "LIQUIDBEES.NS", "GOLDBEES.NS", "^INDIAVIX"]

raw = yf.download(tickers, start="2016-01-01", end="2026-01-01")

# Handle both cases safely
if isinstance(raw.columns, pd.MultiIndex):
    if "Adj Close" in raw.columns.get_level_values(0):
        data = raw["Adj Close"]
    else:
        data = raw["Close"]
else:
    data = raw

data = data.ffill().dropna()
returns = data.pct_change().dropna()

# Ensure data folder exists
os.makedirs("../data", exist_ok=True)

data.to_csv("../data/prices.csv")

print(data.head())
print("Saved prices.csv in /data/")
