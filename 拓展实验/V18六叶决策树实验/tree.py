"""V18 六叶决策树。叶节点顺序即命中优先级。"""
from pathlib import Path
import numpy as np

HOME = Path(__file__).resolve().parent
OUT = HOME / 'results'
LEAVES = ('大涨延续', '三日波动', '末日平盘', '连续三跌', '单日急跌', '沿用末价')
NEW = (2, 3, 4)
DIRECTION = np.array([-1., -1., 1.])
SHRINK = 30.


def inputs(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 14 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError('需要 (N, 14) 形状的有限正收盘价')
    return x


def route(x):
    x = inputs(x)
    p = x[:, -1]
    prev = x[:, -2]
    r1 = (p-prev)/prev
    r3 = p/x[:, -4]-1
    # 前两个条件与 V5 的原始实现相同。最后一天跌幅的浮点容差沿用形态统计。
    jump = r1 > .09
    swing = np.abs(r3) > .05
    flat = p == prev
    down = (np.diff(x[:, -4:], axis=1) < 0).all(1)
    shock = r1 <= -.03+1e-12
    leaf = np.select([jump, swing, flat, down, shock], np.arange(5), default=5)
    return leaf, np.sign(r3)


def fit(x, y):
    x = inputs(x)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('需要与输入等长的有限正价格向量')
    leaf, sign = route(x)
    z = y/x[:, -1]-1
    n = np.bincount(leaf, minlength=len(LEAVES))
    gain = (np.clip(z[leaf==0], -.06, .06).sum()+.35)/(n[0]+10)
    aligned = sign[leaf==1]*z[leaf==1]
    reversal = np.median(aligned)*n[1]/(n[1]+150) if n[1] else 0.
    median = np.array([np.median(z[leaf==j]) if n[j] else 0. for j in NEW])
    counts = n[list(NEW)]
    raw = counts/(counts+SHRINK)*median
    # 相反方向收缩到零，禁止将预设的延续分支学成反转，反之亦然。
    correction = np.where(raw*DIRECTION>0, raw, 0.)
    return dict(gain=gain, reversal=reversal, count=n, median=median,
                raw=raw, correction=correction, shrink=SHRINK)


def forecast(x, model, active=NEW, respect_direction=True):
    """固定叶节点归属。消融某一叶时，仅在该叶回退到 V5。"""
    x = inputs(x)
    leaf, sign = route(x)
    z = np.where(leaf==0, model['gain'], np.where(leaf==1, sign*model['reversal'], 0.))
    coeff = model['correction'] if respect_direction else model['raw']
    for j in active:
        if j not in NEW:
            raise ValueError('只支持启用三个新增分支')
        z[leaf==j] = coeff[j-2]
    return x[:, -1]*(1.+z)


def predict(test_x):
    """全量拟合仅用于新样本。历史回测使用各折单独拟合的参数。"""
    with np.load(OUT/'v18.npz', allow_pickle=False) as model:
        return forecast(test_x, model).reshape(-1, 1)
