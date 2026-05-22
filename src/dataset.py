import numpy as np
import torch


def build_dataset(returns, window=30):
    """
    returns: pandas DataFrame (T x N)
    window: lookback window

    Returns:
        X: (num_samples, window, num_assets)
        y: (num_samples, num_assets)
    """

    data = returns.values  # shape (T, N)

    X = []
    y = []

    for i in range(window, len(data)):
        X.append(data[i - window:i])  # past window
        y.append(data[i])             # current day return

    X = np.array(X)
    y = np.array(y)

    return torch.tensor(X, dtype=torch.float32), \
           torch.tensor(y, dtype=torch.float32)
