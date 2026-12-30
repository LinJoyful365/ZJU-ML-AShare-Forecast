"""V19. Five leaves for next-day prediction from a 14-price history."""
import numpy as np
import torch
from torch import nn


def ensemble(z, weights, prefix):
    total = np.zeros(len(z), dtype=np.float64)
    with torch.no_grad():
        for seed in (17, 42, 91):
            net = nn.Module()
            net.embed = nn.Linear(1, 12)
            net.pos = nn.Parameter(torch.empty(1, 13, 12))
            net.core = nn.TransformerEncoderLayer(12, 3, 24, dropout=.1)
            net.output = nn.Linear(12, 1)
            net.load_state_dict({key: torch.from_numpy(weights[prefix + str(seed) + '_' + key])
                                 for key in net.state_dict()})
            net.eval()
            for a in range(0, len(z), 512):
                h = net.embed(z[a:a+512]) + net.pos
                total[a:a+512] += net.output(net.core(h.transpose(0, 1))[-1]).reshape(-1).numpy()
    return total / 300.


def infer(test_x, w):
    x = np.asarray(test_x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 14 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("expected positive finite prices, shape (N,14)")
    torch.set_num_threads(1)
    p = x[:, -1]
    r = np.diff(x, axis=1) / x[:, :-1]
    m = p / x[:, -4] - 1
    jump = r[:, -1] > .09
    swing = (~jump) & (np.abs(m) > .05)
    normal = ~(jump | swing)
    follow = swing & ((x[:, -4] - x[:, 0]) * np.sign(m) > 0)
    leaf = np.select([jump, follow, swing], [1, 2, 3], default=5)
    y = p.copy()
    y[jump] *= 1 + w['gain']
    y[swing] *= 1 + np.sign(m[swing]) * w['base']
    sign = np.sign(m[follow])
    same1 = (r[follow, -1] * sign > 0).astype(int)
    coef = (w['count'] * w['median'] + 30 * w['base']) / (w['count'] + 30)
    y[follow] = p[follow] * (1 + sign * (coef[0, 1] + coef[1, same1]) / 2)
    if normal.any():
        z = torch.tensor(100 * r[normal].clip(-.10, .10), dtype=torch.float32).unsqueeze(-1)
        general = ensemble(z, w, 'g_')
        special = ensemble(z, w, 's_')
        agree = general * special > 0
        leaf[normal] = np.where(agree, 4, 5)
        y[normal] *= 1 + np.where(agree, float(w['alpha']) * special, 0.)
    return y.reshape(-1, 1), leaf


def predict(test_x):
    with np.load("results/v19_model.npz", allow_pickle=False) as weights:
        return infer(test_x, weights)[0]
