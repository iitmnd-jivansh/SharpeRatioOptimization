import pandas as pd

# Load prices
prices = pd.read_csv("../data/prices.csv", index_col=0, parse_dates=True)

# Recompute returns
returns = prices.pct_change().dropna()

# Save
returns.to_csv("../data/returns.csv")

print("returns.csv updated")
