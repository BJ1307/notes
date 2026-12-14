import numpy as np


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def report(y, p):
    c = np.corrcoef(p, y)[0, 1]
    b, a = np.polyfit(p, y, 1)
    return {"MSE": np.mean((y - p) ** 2), "MAE": np.mean(np.abs(y - p)), "R2": r2(y, p),
            "corr": c, "corr^2": c ** 2, "R2 after a+b*p": r2(y, a + b * p)}


def pnl_with_cost(pred, ret, cost):
    pos = np.sign(pred) * (np.abs(pred) > cost)
    return np.mean(pos * ret - np.abs(pos) * cost)


def to_returns(price):
    return price[1:] / price[:-1] - 1
