import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# LOAD DATA
# -------------------------------
prices = pd.read_csv("../data/prices.csv", index_col=0, parse_dates=True)
returns = pd.read_csv("../data/returns.csv", index_col=0, parse_dates=True)

# -------------------------------
# BASIC INFO
# -------------------------------
print("=" * 50)
print("BASIC INFO")
print("=" * 50)
print("Prices shape:", prices.shape)
print("Returns shape:", returns.shape)

print("\nColumns:", prices.columns.tolist())
print("\nDate range:", prices.index.min(), "→", prices.index.max())

# -------------------------------
# MISSING VALUES
# -------------------------------
print("\n" + "=" * 50)
print("MISSING VALUES")
print("=" * 50)
print(prices.isna().sum())

# -------------------------------
# INDEX ALIGNMENT CHECK
# -------------------------------
print("\n" + "=" * 50)
print("INDEX ALIGNMENT CHECK")
print("=" * 50)
print("Prices vs Returns index equal:",
      prices.index[1:].equals(returns.index))

# -------------------------------
# RETURN STATISTICS
# -------------------------------
print("\n" + "=" * 50)
print("RETURN STATISTICS")
print("=" * 50)
print(returns.describe())

# -------------------------------
# CORRELATION MATRIX
# -------------------------------
print("\n" + "=" * 50)
print("CORRELATION MATRIX")
print("=" * 50)
print(returns.corr())

# -------------------------------
# EXTREME VALUES
# -------------------------------
print("\n" + "=" * 50)
print("EXTREME RETURNS (OUTLIERS)")
print("=" * 50)

for col in returns.columns:
    print(f"\n{col}:")
    print("Max:", returns[col].max())
    print("Min:", returns[col].min())

# -------------------------------
# PLOTTING (FIXED)
# -------------------------------
print("\n" + "=" * 50)
print("PLOTTING")
print("=" * 50)

# 1. Normalized Prices (important fix)
prices_norm = prices / prices.iloc[0]
prices_norm.plot(title="Normalized Prices (Start = 1)", figsize=(10, 5))
plt.tight_layout()
plt.savefig("norm.png")

# 2. Returns per asset (separate plots)
returns.plot(subplots=True, figsize=(10, 8), title="Returns per Asset")
plt.tight_layout()
plt.savefig("returns.png")

# 3. Rolling volatility
rolling_vol = returns.rolling(window=20).std()
rolling_vol.plot(subplots=True, figsize=(10, 8), title="20-Day Rolling Volatility")
plt.tight_layout()
plt.savefig("rolling.png")
print("Saved norm.png, returns.png & rolling.png")
