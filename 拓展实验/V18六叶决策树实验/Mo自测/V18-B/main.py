"""V18-B. V5 event rules with ordinary-window corrections."""
import numpy as np


def _price(x, coefficients):
    p = x[:, -1]
    prev = x[:, -2]
    jump = (p - prev) / prev > .09
    r3 = p / x[:, -4] - 1
    swing = np.abs(r3) > .05
    flat = p == prev
    down = (np.diff(x[:, -4:], axis=1) < 0).all(axis=1)
    gain, reversal, flat_adj, down_adj = coefficients
    delta = np.select([jump, swing, flat, down],
                      [gain, np.sign(r3)*reversal, flat_adj, down_adj], default=0.)
    return (p*(1.+delta)).reshape(-1, 1)


def predict(test_x):
    x = np.asarray(test_x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 14 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Expected positive finite prices of shape (N, 14)")
    with np.load("results/v18_b_model.npz", allow_pickle=False) as params:
        return _price(x, params["coefficients"])
