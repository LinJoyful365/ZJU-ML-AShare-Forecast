"""V16 with prediction shrinkage: conditional returns and an ordinary-window three-seed Transformer for 14-day windows."""
import numpy as np
import torch
from torch import nn


def predict(test_x):
    x = np.asarray(test_x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 14 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("expected positive finite prices, shape (N,14)")
    torch.set_num_threads(1)
    p = x[:, -1]
    r = np.diff(x, axis=1) / x[:, :-1]
    jump = r[:, -1] > .09
    r3 = p / x[:, -4] - 1
    swing = (~jump) & (np.abs(r3) > .05)
    normal = ~(jump | swing)
    y = p.copy()
    with np.load("results/v16_model.npz", allow_pickle=False) as weights:
        y[jump] *= 1 + weights["gain"]
        sign = np.sign(r3[swing])
        count = weights["count"]
        coeff = (count * weights["median"] + 30 * weights["base"]) / (count + 30)
        same10 = ((x[swing, -4] - x[swing, 0]) * sign > 0).astype(int)
        same1 = (r[swing, -1] * sign > 0).astype(int)
        y[swing] = (p[swing] * (1 + sign * coeff[0, same10])
                    + p[swing] * (1 + sign * coeff[1, same1])) / 2
        if normal.any():
            z = torch.tensor(100 * r[normal].clip(-.10, .10), dtype=torch.float32).unsqueeze(-1)
            out = np.zeros(len(z))
            with torch.no_grad():
                for seed in (17, 42, 91):
                    model = nn.Module()
                    model.embed = nn.Linear(1, 12)
                    model.pos = nn.Parameter(torch.empty(1, 13, 12))
                    model.core = nn.TransformerEncoderLayer(12, 3, 24, dropout=.1)
                    model.output = nn.Linear(12, 1)
                    model.load_state_dict({k: torch.from_numpy(weights[str(seed)+'_'+k])
                                           for k in model.state_dict()})
                    model.eval()
                    for a in range(0, len(z), 512):
                        seq = model.embed(z[a:a+512]) + model.pos
                        enc = model.core(seq.transpose(0, 1))
                        out[a:a+512] += model.output(enc[-1]).reshape(-1).numpy()
            y[normal] *= 1 + float(weights["alpha"]) * out / 300.
    return y.reshape(-1, 1)
