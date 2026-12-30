"""V11 条件收益拟合及 V13 分支选择。只在 predict() 推理时加载全量权重。"""
from pathlib import Path
from functools import lru_cache
import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent.parent / '本地实验'
SEEDS = (17, 42, 91)


def inputs(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 14 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("需要 (N,14) 形状、正数且有限的收盘价")
    return x


def states(x):
    p = x[:, -1]
    r1 = (p - x[:, -2]) / x[:, -2]
    r3 = p / x[:, -4] - 1
    jump = r1 > .09
    swing = ~jump & (np.abs(r3) > .05)
    sign = np.sign(r3)
    # 14 价对应 13 个日变化。前 10 次与末 3 次在第 11 个价格处分界。
    # 比较价格差的符号，平盘不算同向。
    flags = np.column_stack(((x[:, -4] - x[:, 0]) * sign > 0, r1 * sign > 0))
    return jump, swing, sign, flags


def fit(x, y):
    """估计给定训练前缀的 V5 先验、两个分组方案各自的样本数和有向收益中位数。"""
    x = inputs(x)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("训练目标应为长度 N 的正收盘价向量")
    jump, swing, sign, flags = states(x)
    z = y / x[:, -1] - 1
    gain = (np.clip(z[jump], -.06, .06).sum() + .35) / (jump.sum() + 10)
    signed = sign * z
    ns = swing.sum()
    base = np.median(signed[swing]) * ns / (ns + 150) if ns else 0.
    count = np.zeros((2, 2), dtype=int)
    median = np.zeros((2, 2))
    for j in range(2):
        for same in (0, 1):
            sample = signed[swing & (flags[:, j] == same)]
            count[j, same] = len(sample)
            if len(sample):
                median[j, same] = np.median(sample)
    return dict(gain=float(gain), base=float(base), count=count, median=median)


def branches(x, model, shrink=30):
    """返回 V5、前十日条件预测、末日条件预测、V11 以及普通窗口掩码。"""
    x = inputs(x)
    if shrink <= 0:
        raise ValueError('shrink 必须为正')
    p = x[:, -1]
    jump, swing, sign, flags = states(x)
    base = model['base']
    v5 = p * (1 + np.where(jump, model['gain'], np.where(swing, sign * base, 0.)))
    n = model['count']
    coeff = (n * model['median'] + shrink * base) / (n + shrink)
    parts = []
    for j in range(2):
        b = coeff[j, flags[swing, j].astype(int)]
        pred = v5.copy()
        pred[swing] = p[swing] * (1 + sign[swing] * b)
        parts.append(pred)
    v11 = (parts[0] + parts[1]) / 2
    return v5, parts[0], parts[1], v11, ~(jump | swing)


@lru_cache(maxsize=2)
def load_transformers(path):
    import torch
    from torch import nn
    nets = []
    with np.load(path, allow_pickle=False) as weights:
        for seed in SEEDS:
            net = nn.Module()
            net.embed = nn.Linear(1, 12)
            net.pos = nn.Parameter(torch.empty(1, 13, 12))
            net.core = nn.TransformerEncoderLayer(12, 3, 24, dropout=.1, batch_first=True)
            net.output = nn.Linear(12, 1)
            net.load_state_dict({key: torch.from_numpy(weights[f'{seed}_{key}'])
                                 for key in net.state_dict()})
            nets.append(net.eval())
    return nets


def predict(test_x, version='V13', retrained=False):
    """全量模型对新窗口推理，输出 (N,1)。评估使用 run.py 的逐折预测。"""
    if version not in ('V11', 'V12', 'V13'):
        raise ValueError('version 必须为 V11、V12 或 V13')
    x = inputs(test_x)
    with np.load(HERE / 'results' / 'rules.npz', allow_pickle=False) as model:
        v5, _, _, v11, normal = branches(x, model)
    pred = v5 if version == 'V12' else v11
    if version != 'V11' and normal.any():
        import torch
        directory = HERE / 'retrained' if retrained else ORIGINAL
        nets = load_transformers(directory / 'hybrid.npz')
        xn = x[normal]
        ret = np.diff(xn, axis=1) / xn[:, :-1]
        z = torch.tensor(ret.clip(-.10, .10) * 100, dtype=torch.float32).unsqueeze(-1)
        output = np.zeros(len(xn))
        with torch.no_grad():
            for net in nets:
                for a in range(0, len(z), 512):
                    h = net.core(net.embed(z[a:a+512]) + net.pos)
                    output[a:a+512] += net.output(h[:, -1]).flatten().numpy()
        pred[normal] = xn[:, -1] * (1 + output / (100 * len(nets)))
    return pred.reshape(-1, 1)
