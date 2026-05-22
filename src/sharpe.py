import torch


def sharpe_loss(weights, returns, turnover_lambda=0.1):

    # portfolio returns
    port_returns = (weights * returns).sum(dim=1)

    # sharpe
    mean = port_returns.mean()
    std = port_returns.std() + 1e-8
    sharpe = mean / std

    # turnover penalty (clean version)
    weight_diff = weights[1:] - weights[:-1]
    turnover = weight_diff.abs().mean()

    loss = -sharpe + turnover_lambda * turnover

    return loss
