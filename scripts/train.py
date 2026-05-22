import sys
import os

sys.path.append(os.path.abspath(".."))

import torch
import torch.optim as optim

from src.data_loader import load_data
from src.dataset import build_dataset
from src.model import PortfolioNet
from src.sharpe import sharpe_loss


def train():

    # -------------------------------
    # LOAD DATA
    # -------------------------------
    _, returns = load_data(normalize=True)
    X, y = build_dataset(returns, window=30)

    # -------------------------------
    # TRAIN / VALIDATION SPLIT
    # -------------------------------
    split = int(0.9 * len(X))

    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # -------------------------------
    # MODEL
    # -------------------------------
    model = PortfolioNet(
        input_size=4,
        hidden_size=64,
        num_layers=1,
        num_assets=4
    )

    optimizer = optim.Adam(model.parameters(), lr=5e-4)

    # -------------------------------
    # BEST MODEL TRACKING
    # -------------------------------
    best_val_loss = float("inf")
    best_state = None

    epochs = 400

    # -------------------------------
    # TRAINING LOOP
    # -------------------------------
    for epoch in range(epochs):

        # -------------------------------
        # TRAIN
        # -------------------------------
        model.train()

        weights = model(X_train)

        train_loss = sharpe_loss(weights, y_train)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        # -------------------------------
        # VALIDATION
        # -------------------------------
        model.eval()

        with torch.no_grad():

            val_weights = model(X_val)

            val_loss = sharpe_loss(val_weights, y_val)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train: {train_loss.item():.4f} | "
            f"Val: {val_loss.item():.4f}"
        )

        # -------------------------------
        # SAVE BEST MODEL
        # -------------------------------
        val_value = val_loss.item()

        # ignore NaN validation losses
        if not torch.isnan(val_loss):

            if val_value < best_val_loss:

                best_val_loss = val_value

                # clone state dict safely
                best_state = {
                    k: v.clone()
                    for k, v in model.state_dict().items()
                }

    # -------------------------------
    # LOAD BEST MODEL
    # -------------------------------
    if best_state is not None:

        model.load_state_dict(best_state)

    else:

        print("No valid validation model found.")
        return

    # -------------------------------
    # PRINT FINAL MODEL WEIGHTS
    # -------------------------------
    model.eval()

    with torch.no_grad():

        weights = model(X)

        mean_weights = weights.mean(dim=0)

        std_weights = weights.std(dim=0)

    print("\nFinal Model Average Weights:")
    print(mean_weights)

    print("\nWeight Std (stability):")
    print(std_weights)

    # -------------------------------
    # SAVE MODEL
    # -------------------------------
    torch.save(model.state_dict(), "../models/model.pt")

    print("\nBest model saved (based on validation).")


if __name__ == "__main__":
    train()
