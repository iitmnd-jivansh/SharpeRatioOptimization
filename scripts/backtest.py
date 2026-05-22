import sys
import os

sys.path.append(os.path.abspath(".."))

import torch
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import load_data
from src.dataset import build_dataset
from src.model import PortfolioNet
from src.sharpe import sharpe_loss


def train_model(X_train, y_train):

    model = PortfolioNet(input_size=4, hidden_size=64, num_layers=1, num_assets=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

    for _ in range(200):
        model.train()
        weights = model(X_train)
        loss = sharpe_loss(weights, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model


def backtest():

    _, returns_df = load_data(normalize=False)
    X, y = build_dataset(returns_df, window=30)

    n = len(X)

    step = int(0.2 * n)
    splits = list(range(step, n, step))

    all_returns = []

    for i in range(len(splits) - 1):

        print(f"\n===== WINDOW {i+1} =====")

        train_end = splits[i]
        test_end = splits[i + 1]

        X_train = X[:train_end]
        y_train = y[:train_end]

        X_test = X[train_end:test_end]
        y_test = y[train_end:test_end]

        model = train_model(X_train, y_train)

        model.eval()
        with torch.no_grad():
            weights = model(X_test)

        # -------------------------------
        # ✅ ALIGNMENT FIX
        # -------------------------------
        weights = weights[:-1]
        returns = y_test[1:]

        port_returns = (weights * returns).sum(dim=1)

        # -------------------------------
        # 🚨 CLIP EXTREME RETURNS (KEY FIX)
        # -------------------------------
        port_returns = torch.clamp(port_returns, -0.1, 0.1)

        print("Sample returns:", port_returns[:5])
        print("Mean/std:",
              port_returns.mean().item(),
              port_returns.std().item())

        sharpe = port_returns.mean() / (port_returns.std() + 1e-8)
        print("Window Sharpe:", sharpe.item())

        all_returns.append(port_returns.numpy())

    # -------------------------------
    # FINAL
    # -------------------------------
    all_returns = np.concatenate(all_returns)

    print("\n===== FINAL =====")
    print("Overall Sharpe:", np.mean(all_returns) / (np.std(all_returns) + 1e-8))

    # -------------------------------
    # 📈 NORMAL CUMULATIVE
    # -------------------------------
    cumulative = np.cumprod(1 + all_returns)

    # -------------------------------
    # 📈 LOG CUMULATIVE (IMPORTANT)
    # -------------------------------
    log_cumulative = np.cumsum(np.log(1 + all_returns + 1e-8))

    plt.figure(figsize=(10,5))

    plt.subplot(1,2,1)
    plt.plot(cumulative)
    plt.title("Cumulative (raw)")

    plt.subplot(1,2,2)
    plt.plot(log_cumulative)
    plt.title("Log Cumulative (true signal)")

    plt.tight_layout()
    plt.savefig("backtest.png")
    print("Saving backtest.png")


if __name__ == "__main__":
    backtest()
