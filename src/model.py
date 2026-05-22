import torch
import torch.nn as nn


class PortfolioNet(nn.Module):
    def __init__(self, input_size=4, hidden_size=64, num_layers=1, num_assets=4):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, num_assets)

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        x: (batch, sequence_length, features)
        """

        # LSTM output
        out, _ = self.lstm(x)  
        # out: (batch, seq_len, hidden_size)

        # take last timestep output
        last_out = out[:, -1, :]  
        # shape: (batch, hidden_size)

        # map to weights
        weights = self.fc(last_out)  
        weights = self.softmax(weights)

        return weights
