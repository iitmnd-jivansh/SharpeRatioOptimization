import pandas as pd


def load_prices(path="../data/prices.csv"):
    prices = pd.read_csv(path, index_col=0, parse_dates=True)

    prices = prices.sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna()

    return prices


def compute_returns(prices):
    """
    Proper percentage returns
    """
    returns = prices.pct_change().dropna()
    return returns


def load_returns(normalize=True, path="../data/prices.csv"):
    """
    Returns:
        - normalized returns (for training)
        - OR raw returns (for backtest)
    """

    prices = load_prices(path)

    # ✅ CORRECT RETURNS
    returns = compute_returns(prices)

    if normalize:
        returns = (returns - returns.mean()) / returns.std()

    return returns


def load_data(normalize=True):
    """
    Main loader
    """
    prices = load_prices()
    returns = load_returns(normalize=normalize)

    # alignment check
    if not prices.index[1:].equals(returns.index):
        raise ValueError("Prices and returns are misaligned")

    return prices, returns
