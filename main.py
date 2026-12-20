import numpy as np

_gain, _reversal = np.load('results/stock.npy', allow_pickle=False)


def predict(test_x):
    """Predict the next close independently for each 14-day window."""
    x = np.asarray(test_x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 14:
        raise ValueError('expected (N, 14)')
    price = x[:, -1]
    jump = (price - x[:, -2]) / x[:, -2] > 0.09
    ret3 = price / x[:, -4] - 1
    correction = np.where(np.abs(ret3) > 0.05, np.sign(ret3) * _reversal, 0.)
    test_y = price * (1. + np.where(jump, _gain, correction))
    return test_y.reshape(-1, 1)

