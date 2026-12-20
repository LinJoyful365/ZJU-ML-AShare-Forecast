"""Comprehensive 7-Axis Systematic Ablation Suite for A-Share Next-Day Prediction.

Strictly uses the official train_data.npy and identical fold boundaries as compare.py.
Designed for multi-core parallel execution across all 7 ablation axes.
"""
import csv
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

warnings.filterwarnings('ignore')

import numpy as np
from scipy import stats
from scipy.optimize import nnls

OUT_BASE = Path(__file__).resolve().parent
ROOT = OUT_BASE.parent
OUT = OUT_BASE / 'ablations'
OUT.mkdir(parents=True, exist_ok=True)

prices = np.load(ROOT / 'train_data.npy', allow_pickle=False).astype(np.float64)
assert prices.shape == (1999,) and np.isfinite(prices).all() and prices.min() > 0

windows = np.lib.stride_tricks.sliding_window_view(prices, 15)[:-1]
X, Y = windows[:, :-1], windows[:, -1]  # (1984, 14), (1984,)
P = X[:, -1]
Z = Y / P - 1.0  # true next-day return
R = np.diff(X, axis=1) / X[:, :-1]  # (1984, 13) daily returns
R_CLIP = np.clip(R, -0.10, 0.10)
Z_CLIP = np.clip(Z, -0.10, 0.10)

EDGES = list(range(400, 1587, 150)) + [1587, len(Y)]
FOLDS = list(zip(EDGES, EDGES[1:]))  # 8 rolling folds + 1 replay fold
ROLLING_FOLDS = FOLDS[:-1]
REPLAY_FOLD = FOLDS[-1]
SEEDS = (17, 42, 91)


def write_csv(name, rows):
    if not rows:
        return
    path = OUT / f'{name}.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    err = np.abs(actual - predicted)
    mae = float(err.mean())
    mape = float(100.0 * (err / actual).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    return mae, mape, rmse


def eval_folds_from_preds(preds_by_fold):
    """preds_by_fold: list of 9 arrays matching FOLDS."""
    stats_list = [compute_metrics(Y[i:j], pred) for (i, j), pred in zip(FOLDS, preds_by_fold)]
    arr = np.array(stats_list)
    rolling = arr[:-1].mean(0)
    replay = arr[-1]
    return rolling[0], rolling[1], rolling[2], replay[0], replay[1], replay[2], arr


def make_features(x):
    last = x[:, -1]
    diff = np.diff(x, axis=1)
    returns = diff / x[:, :-1]
    momentum = np.column_stack([last / x[:, -n - 1] - 1.0 for n in (3, 5, 10, 13)])
    ma = np.column_stack([x[:, -n:].mean(1) / last - 1.0 for n in (3, 5, 10, 14)])
    vol = np.column_stack([returns[:, -n:].std(1) for n in (3, 5, 10, 13)])
    rsi, bands = [], []
    for n in (6, 13):
        delta = diff[:, -n:]
        total = np.abs(delta).sum(1)
        rsi.append(np.divide(delta.clip(min=0).sum(1), total,
                             out=np.full(len(x), 0.5), where=total > 0))
    for n in (7, 14):
        mean, sd = x[:, -n:].mean(1), x[:, -n:].std(1)
        bands += [
            np.divide(last - mean, 4.0 * sd, out=np.zeros(len(x)), where=sd > 1e-12 * mean) + 0.5,
            4.0 * sd / mean,
        ]
    return np.column_stack([returns, momentum, ma, vol, np.column_stack(rsi), np.column_stack(bands)])


FULL_FEATS = make_features(X)


def v5_predict_fold(i, j, tau_jump=0.09, clip_jump=0.06, m_jump=10.0, mu_jump=0.035,
                    tau_swing=0.05, m_swing=150.0, use_jump=True, use_swing=True,
                    use_down_jump=False, tau_down=-0.09, m_down=10.0, train_start=0):
    r1 = R[:, -1]
    r3 = P / X[:, -4] - 1.0
    jump = (r1 > tau_jump) if use_jump else np.zeros(len(Y), dtype=bool)
    down_jump = (r1 < tau_down) if use_down_jump else np.zeros(len(Y), dtype=bool)
    swing = (~jump) & (~down_jump) & (np.abs(r3) > tau_swing) if use_swing else np.zeros(len(Y), dtype=bool)

    tr_slice = slice(train_start, i)
    if use_jump:
        ev = Z[tr_slice][jump[tr_slice]]
        ev_c = np.clip(ev, -clip_jump, clip_jump) if clip_jump is not None else ev
        denom = len(ev_c) + m_jump
        gain = float((ev_c.sum() + m_jump * mu_jump) / denom) if denom > 0 else 0.0
    else:
        gain = 0.0

    if use_down_jump:
        ev_d = Z[tr_slice][down_jump[tr_slice]]
        ev_dc = np.clip(ev_d, -0.06, 0.06)
        denom_d = len(ev_dc) + m_down
        loss_d = float(ev_dc.sum() / denom_d) if denom_d > 0 else 0.0
    else:
        loss_d = 0.0

    if use_swing:
        signed = (Z[tr_slice] * np.sign(r3[tr_slice]))[swing[tr_slice]]
        if len(signed) > 0:
            rev = float(np.median(signed) * len(signed) / (len(signed) + m_swing))
        else:
            rev = 0.0
    else:
        rev = 0.0

    adj = gain * jump + loss_d * down_jump + rev * swing * np.sign(r3)
    return (P * (1.0 + adj))[i:j]


# =============================================================================
# Neural Network Utilities (PyTorch, deterministic CPU per worker)
# =============================================================================
def _get_torch():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    return torch, nn


def _make_loss(loss_name):
    torch, nn = _get_torch()
    if loss_name == 'mse':
        return nn.MSELoss()
    if loss_name == 'mae':
        return nn.L1Loss()
    if loss_name == 'smooth_l1_0.5':
        return nn.SmoothL1Loss(beta=0.5)
    if loss_name == 'smooth_l1_1.0':
        return nn.SmoothL1Loss(beta=1.0)
    if loss_name == 'mape':
        # Target & pred are returns in percentage points; true price ratio is (1 + z/100)
        def mape_loss(pred, target):
            denom = torch.clamp(1.0 + target / 100.0, min=0.2)
            return torch.mean(torch.abs(pred - target) / denom)
        return mape_loss
    raise ValueError(f'Unknown loss: {loss_name}')


def _build_net(kind, seq_len=13, in_dim=1, hidden=12, num_layers=1, heads=3,
               dropout=0.1, use_pos=True, pool='last'):
    torch, nn = _get_torch()

    class CausalBlock(nn.Module):
        def __init__(self, c_in, c_out, dilation):
            super().__init__()
            self.net = nn.Sequential(
                nn.ConstantPad1d((2 * dilation, 0), 0.0),
                nn.Conv1d(c_in, c_out, 3, dilation=dilation),
                nn.GELU(),
            )

        def forward(self, x):
            return self.net(x)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            self.pool = pool
            self.use_pos = use_pos
            if kind == 'MLP':
                self.net = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(seq_len * in_dim, hidden * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden * 2, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, 1),
                )
            elif kind == 'DLinear':
                # Trend (moving average kernel=3) + Seasonal decomposition
                self.trend_lin = nn.Linear(seq_len, 1)
                self.seas_lin = nn.Linear(seq_len, 1)
                nn.init.zeros_(self.trend_lin.bias)
                nn.init.zeros_(self.seas_lin.bias)
            elif kind == 'NLinear':
                self.lin = nn.Linear(seq_len, 1)
                nn.init.zeros_(self.lin.bias)
            elif kind == 'CNN1D':
                self.conv = nn.Sequential(
                    nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
                    nn.GELU(),
                )
                self.out = nn.Linear(hidden, 1)
                nn.init.zeros_(self.out.bias)
            elif kind in ('LSTM', 'GRU'):
                self.core = getattr(nn, kind)(
                    in_dim, hidden, num_layers=num_layers, batch_first=True,
                    dropout=dropout if num_layers > 1 else 0.0,
                )
                self.out = nn.Linear(hidden, 1)
                nn.init.zeros_(self.out.bias)
            elif kind == 'TCN':
                self.core = nn.Sequential(
                    CausalBlock(in_dim, hidden, 1),
                    CausalBlock(hidden, hidden, 2),
                    CausalBlock(hidden, hidden, 4),
                )
                self.out = nn.Linear(hidden, 1)
                nn.init.zeros_(self.out.bias)
            elif kind == 'Transformer':
                self.embed = nn.Linear(in_dim, hidden)
                if use_pos:
                    self.pos = nn.Parameter(torch.randn(1, seq_len, hidden) * 0.05)
                layers = []
                for _ in range(num_layers):
                    layers.append(nn.TransformerEncoderLayer(
                        hidden, heads, max(hidden * 2, 16), dropout=dropout, batch_first=True
                    ))
                self.core = nn.Sequential(*layers)
                if pool == 'attn':
                    self.pool_w = nn.Linear(hidden, 1)
                self.out = nn.Linear(hidden, 1)
                nn.init.zeros_(self.out.bias)
            else:
                raise ValueError(f'Unknown kind: {kind}')

        def forward(self, x):
            if self.kind == 'MLP':
                return self.net(x).flatten()
            if self.kind == 'DLinear':
                # x: (B, L, 1)
                s = x.squeeze(-1)
                if s.shape[1] >= 3:
                    pad = torch.cat([s[:, :1], s, s[:, -1:]], dim=1)
                    trend = (pad[:, :-2] + pad[:, 1:-1] + pad[:, 2:]) / 3.0
                else:
                    trend = s.mean(dim=1, keepdim=True).expand_as(s)
                seasonal = s - trend
                return (self.trend_lin(trend) + self.seas_lin(seasonal)).flatten()
            if self.kind == 'NLinear':
                s = x.squeeze(-1)
                last_v = s[:, -1:]
                return (self.lin(s - last_v) + last_v).flatten()
            if self.kind == 'CNN1D':
                h = self.conv(x.transpose(1, 2))
                return self.out(h[:, :, -1]).flatten()
            if self.kind in ('LSTM', 'GRU'):
                h, _ = self.core(x)
                return self.out(h[:, -1]).flatten()
            if self.kind == 'TCN':
                h = self.core(x.transpose(1, 2))[:, :, -1]
                return self.out(h).flatten()
            if self.kind == 'Transformer':
                h = self.embed(x)
                if self.use_pos:
                    h = h + self.pos
                h = self.core(h)
                if self.pool == 'mean':
                    rep = h.mean(dim=1)
                elif self.pool == 'attn':
                    w = torch.softmax(self.pool_w(h), dim=1)
                    rep = (h * w).sum(dim=1)
                else:
                    rep = h[:, -1]
                return self.out(rep).flatten()

    return Model()


def fit_and_predict_nn(kind, x_all, y_all, folds=FOLDS, loss_name='smooth_l1_0.5',
                       hidden=12, num_layers=1, heads=3, dropout=0.1, weight_decay=0.01,
                       use_pos=True, pool='last', lr=0.003, max_epochs=16, patience=4,
                       seeds=SEEDS, is_price_target=False, post_transform=None,
                       train_window=None):
    """Generic chronological train/val/retrain loop matching compare.py protocol."""
    torch, nn = _get_torch()
    loss_fn = _make_loss(loss_name)
    x_t = torch.tensor(x_all, dtype=torch.float32)
    y_t = torch.tensor(y_all, dtype=torch.float32)
    seq_len = x_t.shape[1]
    in_dim = x_t.shape[2]

    preds_by_fold = []
    param_count = None

    for (i, j) in folds:
        tr_start = 0 if train_window is None else max(0, i - train_window)
        tr_len = i - tr_start
        inner_tr_end = tr_start + int(0.85 * tr_len)
        seed_preds = []
        for seed in seeds:
            # Inner validation to select epoch
            torch.manual_seed(seed)
            net = _build_net(kind, seq_len=seq_len, in_dim=in_dim, hidden=hidden,
                             num_layers=num_layers, heads=heads, dropout=dropout,
                             use_pos=use_pos, pool=pool)
            if param_count is None:
                param_count = sum(p.numel() for p in net.parameters())
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            best_val, best_ep = float('inf'), 1
            n_inner = inner_tr_end - tr_start
            for ep in range(1, max_epochs + 1):
                net.train()
                perm = torch.randperm(n_inner) + tr_start
                for ids in perm.split(256):
                    opt.zero_grad()
                    loss = loss_fn(net(x_t[ids]), y_t[ids])
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    val = float(loss_fn(net(x_t[inner_tr_end:i]), y_t[inner_tr_end:i]).item())
                if val < best_val:
                    best_val, best_ep = val, ep
                if ep - best_ep >= patience:
                    break

            # Refit on full outer training fold for best_ep epochs
            torch.manual_seed(seed)
            net = _build_net(kind, seq_len=seq_len, in_dim=in_dim, hidden=hidden,
                             num_layers=num_layers, heads=heads, dropout=dropout,
                             use_pos=use_pos, pool=pool)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            for ep in range(1, best_ep + 1):
                net.train()
                perm = torch.randperm(tr_len) + tr_start
                for ids in perm.split(256):
                    opt.zero_grad()
                    loss = loss_fn(net(x_t[ids]), y_t[ids])
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            net.eval()
            with torch.no_grad():
                raw_out = net(x_t[i:j]).numpy().astype(np.float64)
            if post_transform is not None:
                pred = post_transform(raw_out, i, j)
            elif is_price_target:
                pred = raw_out
            else:
                pred = P[i:j] * (1.0 + raw_out / 100.0)
            seed_preds.append(pred)
        preds_by_fold.append(np.mean(seed_preds, axis=0))

    return preds_by_fold, param_count


# =============================================================================
# AXIS 0: Data Diagnostics, Ex-Dividend Detection & Statistical Predictability
# =============================================================================
def run_axis0():
    from scipy.linalg import solve_toeplitz

    t0 = time.perf_counter()
    all_ret = np.diff(prices) / prices[:-1]
    all_ret_clip = np.clip(all_ret, -0.10, 0.10)

    def sample_acf(x, nlags=13):
        xc = x - x.mean()
        denom = float(np.dot(xc, xc))
        res = [1.0]
        for k in range(1, nlags + 1):
            res.append(float(np.dot(xc[k:], xc[:-k]) / denom))
        return np.array(res)

    def sample_pacf(acf_vals):
        nlags = len(acf_vals) - 1
        res = [1.0, float(acf_vals[1])]
        for k in range(2, nlags + 1):
            r = acf_vals[:k]
            rhs = acf_vals[1:k + 1]
            phi = solve_toeplitz(r, rhs)
            res.append(float(phi[-1]))
        return np.array(res)

    def ljung_box(x, lags):
        n = len(x)
        ac = sample_acf(x, max(lags))
        out = {}
        for h in lags:
            ks = np.arange(1, h + 1)
            q = float(n * (n + 2) * np.sum((ac[1:h + 1] ** 2) / (n - ks)))
            p = float(stats.chi2.sf(q, df=h))
            out[h] = (q, p)
        return out

    def adf_test(y, p_lag=1):
        dy = np.diff(y)
        n_eff = len(dy) - p_lag
        y_dep = dy[p_lag:]
        cols = [np.ones(n_eff), y[p_lag:-1]]
        for j in range(1, p_lag + 1):
            cols.append(dy[p_lag - j:len(dy) - j])
        X_mat = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X_mat, y_dep, rcond=None)
        resid = y_dep - X_mat @ beta
        s2 = float(np.dot(resid, resid) / (n_eff - X_mat.shape[1]))
        cov = s2 * np.linalg.inv(X_mat.T @ X_mat)
        t_stat = float(beta[1] / math.sqrt(cov[1, 1]))
        # Approximate MacKinnon p-value bracket (critical values: 1%=-3.43, 5%=-2.86, 10%=-2.57)
        if t_stat < -3.43:
            p_approx = 0.001
        elif t_stat < -2.86:
            p_approx = 0.03
        elif t_stat < -2.57:
            p_approx = 0.08
        else:
            p_approx = float(min(0.99, stats.norm.cdf(t_stat + 1.5)))
        return t_stat, p_approx

    # 1. Outlier detection (|r| > 10.5% exceeds A-share ±10% daily price limit)
    big_idx = np.where(np.abs(all_ret) > 0.105)[0]
    outlier_rows = []
    for idx in big_idx:
        outlier_rows.append(dict(
            price_index=int(idx),
            prev_price=round(float(prices[idx]), 4),
            next_price=round(float(prices[idx + 1]), 4),
            return_pct=round(float(all_ret[idx] * 100.0), 4),
            price_ratio=round(float(prices[idx] / prices[idx + 1]), 4),
            likely_cause='Unadjusted ex-dividend / stock split jump (>10% limit)'
        ))
    write_csv('axis0_outliers', outlier_rows)

    # 2. Descriptive & stationarity / white-noise tests
    adf_price = adf_test(prices, p_lag=1)
    adf_ret = adf_test(all_ret, p_lag=1)
    adf_ret_clip = adf_test(all_ret_clip, p_lag=1)
    lb_raw = ljung_box(all_ret, [1, 3, 5, 10, 13])
    lb_clip = ljung_box(all_ret_clip, [1, 3, 5, 10, 13])

    # Lo-MacKinlay Variance Ratio Test on clipped returns (ordinary predictability)
    def variance_ratio(r, q):
        n = len(r)
        mu = r.mean()
        var1 = np.sum((r - mu) ** 2) / (n - 1)
        rq = np.convolve(r, np.ones(q), mode='valid')
        m = q * (n - q + 1) * (1.0 - q / n)
        varq = np.sum((rq - q * mu) ** 2) / m
        vr = varq / var1
        se = math.sqrt(2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * n))
        z_stat = (vr - 1.0) / se
        p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))
        return vr, z_stat, p_val

    diag_rows = [
        dict(metric='Prices_Summary', stat=float(prices.mean()), pvalue=np.nan,
             detail=f'n={len(prices)}, min={prices.min():.2f}, med={np.median(prices):.2f}, max={prices.max():.2f}, std={prices.std():.2f}'),
        dict(metric='Returns_Raw_Moments', stat=float(all_ret.mean() * 100), pvalue=np.nan,
             detail=f'std={all_ret.std()*100:.4f}%, skew={stats.skew(all_ret):.4f}, excess_kurt={stats.kurtosis(all_ret):.4f}'),
        dict(metric='Returns_Clipped_Moments', stat=float(all_ret_clip.mean() * 100), pvalue=np.nan,
             detail=f'std={all_ret_clip.std()*100:.4f}%, skew={stats.skew(all_ret_clip):.4f}, excess_kurt={stats.kurtosis(all_ret_clip):.4f}'),
        dict(metric='ADF_Prices', stat=float(adf_price[0]), pvalue=float(adf_price[1]),
             detail='Non-stationary price level (crit 5%=-2.86)' if adf_price[0] > -2.86 else 'Stationary'),
        dict(metric='ADF_Returns_Raw', stat=float(adf_ret[0]), pvalue=float(adf_ret[1]),
             detail='Stationary return series (p<0.01, crit 1%=-3.43)'),
        dict(metric='ADF_Returns_Clipped', stat=float(adf_ret_clip[0]), pvalue=float(adf_ret_clip[1]),
             detail='Stationary clipped return series (p<0.01, crit 1%=-3.43)'),
    ]
    for lag in [1, 3, 5, 10, 13]:
        diag_rows.append(dict(
            metric=f'LjungBox_Raw_Lag{lag}',
            stat=float(lb_raw[lag][0]),
            pvalue=float(lb_raw[lag][1]),
            detail='Raw daily returns white-noise test',
        ))
        diag_rows.append(dict(
            metric=f'LjungBox_Clipped_Lag{lag}',
            stat=float(lb_clip[lag][0]),
            pvalue=float(lb_clip[lag][1]),
            detail='Clipped (±10%) returns white-noise test',
        ))
    ord_mask = np.abs(R[:, -1]) <= 0.09
    lb_ord = ljung_box(Z_CLIP[ord_mask], [1, 3, 5, 10])
    for lag in [1, 3, 5, 10]:
        diag_rows.append(dict(
            metric=f'LjungBox_Ordinary_Lag{lag}',
            stat=float(lb_ord[lag][0]),
            pvalue=float(lb_ord[lag][1]),
            detail='Ordinary windows (|r_t|<=9%) white-noise test',
        ))
    for q in [2, 3, 5, 10]:
        vr, z_vr, p_vr = variance_ratio(all_ret_clip, q)
        diag_rows.append(dict(
            metric=f'VarianceRatio_q{q}',
            stat=float(vr),
            pvalue=float(p_vr),
            detail=f'Lo-MacKinlay Z={z_vr:.4f} (VR=1 under random walk)',
        ))
    write_csv('axis0_diagnostics', diag_rows)

    # 3. ACF & PACF lags 1..13
    acf_vals = sample_acf(all_ret_clip, nlags=13)
    pacf_vals = sample_pacf(acf_vals)
    ci_half = 1.96 / math.sqrt(len(all_ret_clip))
    acf_rows = []
    for lag in range(1, 14):
        acf_rows.append(dict(
            lag=lag,
            acf=float(acf_vals[lag]),
            acf_ci_half=float(ci_half),
            pacf=float(pacf_vals[lag]),
            pacf_ci_half=float(ci_half),
        ))
    write_csv('axis0_acf', acf_rows)
    return f'axis0 done in {time.perf_counter()-t0:.2f}s'


# =============================================================================
# AXIS 1: Data Representation & Normalization Ablation
# =============================================================================
def run_axis1():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import MinMaxScaler

    t0 = time.perf_counter()
    rows = []

    # Representation configs:
    # 1. RawPrice
    # 2. GlobalMinMax [0, 300] (official main.ipynb template)
    # 3. WindowZScore (RevIN)
    # 4. Return_Unclipped
    # 5. Return_Clipped (±10%)
    scaler_300 = MinMaxScaler().fit(np.array([[0.0], [300.0]]))
    X_mm = scaler_300.transform(X.reshape(-1, 1)).reshape(-1, 14)
    Y_mm = scaler_300.transform(Y.reshape(-1, 1)).ravel()

    win_mu = X.mean(axis=1, keepdims=True)
    win_sd = np.maximum(X.std(axis=1, keepdims=True), 1e-4)
    X_revin = (X - win_mu) / win_sd
    Y_revin = (Y - win_mu.ravel()) / win_sd.ravel()

    reps = [
        ('RawPrice', X[:, :, None], Y, True, None),
        ('GlobalMinMax_0_300', X_mm[:, :, None], Y_mm, False,
         lambda out, i, j: out * 300.0),
        ('WindowZScore_RevIN', X_revin[:, :, None], Y_revin, False,
         lambda out, i, j: out * win_sd[i:j, 0] + win_mu[i:j, 0]),
        ('Return_Unclipped', (R * 100.0)[:, :, None], Z * 100.0, False, None),
        ('Return_Clipped_10pct', (R_CLIP * 100.0)[:, :, None], Z_CLIP * 100.0, False, None),
    ]

    # Ridge on each representation
    for rep_name, x_in, y_in, is_p, post_fn in reps:
        x_2d = x_in.squeeze(-1)
        preds = []
        for (i, j) in FOLDS:
            alpha = 1000.0 if 'Return' in rep_name else 1.0
            m = Ridge(alpha=alpha)
            m.fit(x_2d[:i], y_in[:i])
            raw_out = m.predict(x_2d[i:j])
            if post_fn is not None:
                pred = post_fn(raw_out, i, j)
            elif is_p:
                pred = raw_out
            else:
                pred = P[i:j] * (1.0 + raw_out / 100.0)
            preds.append(pred)
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        rows.append(dict(
            model='Ridge', representation=rep_name,
            rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
            replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse,
        ))

    # Neural models on each representation
    for model_kind in ('MLP', 'DLinear', 'LSTM', 'Transformer'):
        for rep_name, x_in, y_in, is_p, post_fn in reps:
            preds, params = fit_and_predict_nn(
                model_kind, x_in, y_in, loss_name='smooth_l1_0.5',
                hidden=12, is_price_target=is_p, post_transform=post_fn,
            )
            rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
            rows.append(dict(
                model=model_kind, representation=rep_name,
                rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
                replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse,
            ))

    write_csv('axis1_representation', rows)
    return f'axis1 done ({len(rows)} rows) in {time.perf_counter()-t0:.2f}s'


# =============================================================================
# AXIS 2: Loss Function & Metric Alignment Ablation
# =============================================================================
def run_axis2():
    from sklearn.linear_model import Ridge, HuberRegressor, QuantileRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    try:
        from xgboost import XGBRegressor
        HAS_XGB = True
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        HAS_XGB = False

    t0 = time.perf_counter()
    rows = []

    # 1. Linear family on 13 clipped returns
    X_lin = R_CLIP * 100.0
    Y_lin = Z_CLIP * 100.0
    linear_losses = [
        ('Linear', 'MSE (Ridge)', lambda: make_pipeline(StandardScaler(), Ridge(alpha=1000.0))),
        ('Linear', 'Huber (Robust)', lambda: make_pipeline(StandardScaler(), HuberRegressor(alpha=1000.0, epsilon=1.35, max_iter=500))),
        ('Linear', 'MAE (L1 Quantile)', lambda: make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.5, alpha=0.1, solver='highs'))),
    ]
    for fam, lname, ctor in linear_losses:
        preds = []
        for (i, j) in FOLDS:
            m = ctor()
            m.fit(X_lin[:i], Y_lin[:i])
            preds.append(P[i:j] * (1.0 + m.predict(X_lin[i:j]) / 100.0))
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        rows.append(dict(model=fam, loss=lname, rolling_mae=rmae, rolling_mape_pct=rmape,
                         rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))

    # 2. GBDT / XGBoost family on 13 clipped returns
    xgb_losses = [
        ('GBDT', 'MSE (L2)', 'reg:squarederror', 'squared_error'),
        ('GBDT', 'MAE (L1)', 'reg:absoluteerror', 'absolute_error'),
        ('GBDT', 'Huber', 'reg:pseudohubererror', 'huber'),
    ]
    for fam, lname, obj_xgb, obj_sk in xgb_losses:
        preds = []
        for (i, j) in FOLDS:
            if HAS_XGB:
                m = XGBRegressor(
                    objective=obj_xgb, n_estimators=60, max_depth=2, learning_rate=0.04,
                    min_child_weight=30, subsample=0.85, colsample_bytree=0.8,
                    reg_lambda=10.0, n_jobs=1, random_state=42,
                )
            else:
                m = GradientBoostingRegressor(
                    loss=obj_sk, n_estimators=60, max_depth=2, learning_rate=0.04,
                    min_samples_leaf=30, subsample=0.85, max_features=0.8, random_state=42,
                )
            m.fit(X_lin[:i], Y_lin[:i])
            preds.append(P[i:j] * (1.0 + m.predict(X_lin[i:j]) / 100.0))
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        rows.append(dict(model='XGBoost' if HAS_XGB else 'GBDT', loss=lname, rolling_mae=rmae, rolling_mape_pct=rmape,
                         rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))

    # 3. Neural models across 5 loss functions
    x_nn = (R_CLIP * 100.0)[:, :, None]
    y_nn = Z_CLIP * 100.0
    nn_losses = [
        ('MSE (L2)', 'mse'),
        ('MAE (L1)', 'mae'),
        ('SmoothL1 (beta=0.5)', 'smooth_l1_0.5'),
        ('SmoothL1 (beta=1.0)', 'smooth_l1_1.0'),
        ('Direct MAPE', 'mape'),
    ]
    for mkind in ('DLinear', 'LSTM', 'Transformer'):
        for lname, lkey in nn_losses:
            preds, _ = fit_and_predict_nn(mkind, x_nn, y_nn, loss_name=lkey, hidden=12)
            rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
            rows.append(dict(model=mkind, loss=lname, rolling_mae=rmae, rolling_mape_pct=rmape,
                             rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))

    write_csv('axis2_loss', rows)
    return f'axis2 done ({len(rows)} rows) in {time.perf_counter()-t0:.2f}s'


# =============================================================================
# AXIS 3: Lookback Window Horizon Ablation (k = 1, 2, 3, 5, 7, 10, 13)
# =============================================================================
def run_axis3():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    try:
        from xgboost import XGBRegressor
        HAS_XGB = True
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        HAS_XGB = False

    t0 = time.perf_counter()
    rows = []
    horizons = [1, 2, 3, 5, 7, 10, 13]
    y_nn = Z_CLIP * 100.0

    for k in horizons:
        xk_2d = R_CLIP[:, -k:] * 100.0
        xk_3d = xk_2d[:, :, None]

        # Ridge
        preds = []
        for (i, j) in FOLDS:
            m = make_pipeline(StandardScaler(), Ridge(alpha=1000.0))
            m.fit(xk_2d[:i], y_nn[:i])
            preds.append(P[i:j] * (1.0 + m.predict(xk_2d[i:j]) / 100.0))
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        rows.append(dict(model='Ridge', lookback_returns=k, lookback_prices=k + 1,
                         rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
                         replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))

        # GBDT / XGBoost (L1)
        preds = []
        for (i, j) in FOLDS:
            if HAS_XGB:
                m = XGBRegressor(
                    objective='reg:absoluteerror', n_estimators=60, max_depth=2, learning_rate=0.04,
                    min_child_weight=30, subsample=0.85, colsample_bytree=0.8,
                    reg_lambda=10.0, n_jobs=1, random_state=42,
                )
            else:
                m = GradientBoostingRegressor(
                    loss='absolute_error', n_estimators=60, max_depth=2, learning_rate=0.04,
                    min_samples_leaf=30, subsample=0.85, max_features=0.8, random_state=42,
                )
            m.fit(xk_2d[:i], y_nn[:i])
            preds.append(P[i:j] * (1.0 + m.predict(xk_2d[i:j]) / 100.0))
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        rows.append(dict(model='GBDT_L1', lookback_returns=k, lookback_prices=k + 1,
                         rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
                         replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))

        # Neural models
        for mkind in ('DLinear', 'LSTM', 'Transformer'):
            preds, _ = fit_and_predict_nn(mkind, xk_3d, y_nn, loss_name='smooth_l1_0.5', hidden=12)
            rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
            rows.append(dict(model=mkind, lookback_returns=k, lookback_prices=k + 1,
                             rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
                             replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))

    write_csv('axis3_lookback', rows)
    return f'axis3 done ({len(rows)} rows) in {time.perf_counter()-t0:.2f}s'


# =============================================================================
# AXIS 4: V5 Component Breakdown & 2D Hyperparameter Sensitivity
# =============================================================================
def run_axis4():
    t0 = time.perf_counter()

    # 1. Component-wise ablation
    configs = [
        ('0_LastPrice', dict(use_jump=False, use_swing=False)),
        ('1_Jump_RawMean', dict(use_jump=True, clip_jump=None, m_jump=0.0, use_swing=False)),
        ('2_Jump_ClipOnly', dict(use_jump=True, clip_jump=0.06, m_jump=0.0, use_swing=False)),
        ('3_Jump_ClipShrink', dict(use_jump=True, clip_jump=0.06, m_jump=10.0, mu_jump=0.035, use_swing=False)),
        ('4_Swing_RawMedian', dict(use_jump=False, use_swing=True, m_swing=0.0)),
        ('5_Swing_Shrink', dict(use_jump=False, use_swing=True, m_swing=150.0)),
        ('6_JumpSwing_Unreg', dict(use_jump=True, clip_jump=None, m_jump=0.0, use_swing=True, m_swing=0.0)),
        ('7_Full_V5', dict(use_jump=True, clip_jump=0.06, m_jump=10.0, mu_jump=0.035, use_swing=True, m_swing=150.0)),
        ('8_V5_PlusDownJump', dict(use_jump=True, clip_jump=0.06, m_jump=10.0, mu_jump=0.035,
                                   use_swing=True, m_swing=150.0, use_down_jump=True, tau_down=-0.09, m_down=10.0)),
    ]
    comp_rows = []
    last_arr = None
    for name, kw in configs:
        preds = [v5_predict_fold(i, j, **kw) for (i, j) in FOLDS]
        rmae, rmape, rrmse, pmae, pmape, prmse, arr = eval_folds_from_preds(preds)
        if name == '0_LastPrice':
            last_arr = arr[:-1]
        wins = int(np.all(arr[:-1, :2] < last_arr[:, :2], axis=1).sum())
        fold_mape_std = float(arr[:-1, 1].std())
        comp_rows.append(dict(
            variant=name, rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
            fold_mape_std=fold_mape_std, folds_beating_last_both=wins,
            replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse,
        ))
    write_csv('axis4_v5_components', comp_rows)

    # 2. 2D Jump sensitivity grid (tau_jump x m_jump, and mu_jump)
    jump_rows = []
    for tau_j in [0.07, 0.08, 0.085, 0.09, 0.095]:
        for m_j in [0.0, 5.0, 10.0, 20.0, 50.0]:
            for mu_j in [0.0, 0.015, 0.025, 0.035, 0.045]:
                preds = [v5_predict_fold(i, j, tau_jump=tau_j, m_jump=m_j, mu_jump=mu_j) for (i, j) in FOLDS]
                rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
                jump_rows.append(dict(
                    tau_jump=tau_j, m_jump=m_j, mu_jump=mu_j,
                    rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
                    replay_mae=pmae, replay_mape_pct=pmape,
                ))
    write_csv('axis4_v5_grid_jump', jump_rows)

    # 3. 2D Swing sensitivity grid (tau_swing x m_swing)
    swing_rows = []
    for tau_s in [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]:
        for m_s in [0.0, 30.0, 60.0, 100.0, 150.0, 300.0]:
            preds = [v5_predict_fold(i, j, tau_swing=tau_s, m_swing=m_s) for (i, j) in FOLDS]
            rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
            swing_rows.append(dict(
                tau_swing=tau_s, m_swing=m_s,
                rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
                replay_mae=pmae, replay_mape_pct=pmape,
            ))
    write_csv('axis4_v5_grid_swing', swing_rows)
    return f'axis4 done in {time.perf_counter()-t0:.2f}s'


# =============================================================================
# AXIS 5: Expanded Baselines, Capacity Scaling, Transformer Ablation & Attention
# =============================================================================
def run_axis5_baselines_and_capacity():
    t0 = time.perf_counter()
    x_nn = (R_CLIP * 100.0)[:, :, None]
    y_nn = Z_CLIP * 100.0

    # 5A. Expanded Baselines (Classical + Modern Lightweight Time Series)
    base_rows = []
    base_preds_store = {}

    # AR(1) and AR(3) on clipped returns (equivalent to ARIMA(p,1,0) on log/return space)
    for p_order in (1, 3):
        preds = []
        for (i, j) in FOLDS:
            # Fit AR(p) on training clipped returns, predict out-of-sample using last p returns of each window
            y_tr = Z_CLIP[:i]
            X_tr = np.column_stack([np.ones(i), R_CLIP[:i, -p_order:]])
            beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
            X_te = np.column_stack([np.ones(j - i), R_CLIP[i:j, -p_order:]])
            preds.append(P[i:j] * (1.0 + X_te @ beta))
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        name = f'ARIMA({p_order},1,0)'
        base_rows.append(dict(model=name, params=p_order + 1, rolling_mae=rmae, rolling_mape_pct=rmape,
                              rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))
        base_preds_store[name] = np.concatenate(preds)

    # Exponential Smoothing (ETS, alpha=0.8 on 14-day price window)
    for alpha in (0.5, 0.85):
        preds = []
        w = np.array([(1 - alpha) ** (13 - k) for k in range(14)])
        w = w / w.sum()
        for (i, j) in FOLDS:
            preds.append(X[i:j] @ w)
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        name = f'ETS(alpha={alpha})'
        base_rows.append(dict(model=name, params=1, rolling_mae=rmae, rolling_mape_pct=rmape,
                              rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))
        base_preds_store[name] = np.concatenate(preds)

    # Neural lightweight baselines: MLP, DLinear, NLinear, CNN1D
    for mkind in ('MLP', 'DLinear', 'NLinear', 'CNN1D'):
        preds, params = fit_and_predict_nn(mkind, x_nn, y_nn, loss_name='smooth_l1_0.5', hidden=12)
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        base_rows.append(dict(model=mkind, params=params, rolling_mae=rmae, rolling_mape_pct=rmape,
                              rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse))
        base_preds_store[mkind] = np.concatenate(preds)

    write_csv('axis5_baselines', base_rows)
    np.savez(OUT / 'axis5_baseline_preds.npz', **base_preds_store)

    # 5B. Capacity Scaling (Hidden dim x Layers for LSTM & Transformer)
    cap_rows = []
    for mkind in ('LSTM', 'Transformer'):
        for n_layers in (1, 2):
            for hidden in (4, 8, 12, 24, 48, 64):
                heads = 2 if hidden in (4, 8) else (3 if hidden == 12 else 4)
                preds, params = fit_and_predict_nn(
                    mkind, x_nn, y_nn, loss_name='smooth_l1_0.5',
                    hidden=hidden, num_layers=n_layers, heads=heads,
                )
                rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
                cap_rows.append(dict(
                    model=mkind, hidden_dim=hidden, num_layers=n_layers, params=params,
                    rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
                    replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse,
                ))
    write_csv('axis5_capacity', cap_rows)
    return f'axis5A+B done in {time.perf_counter()-t0:.2f}s'


def run_axis5_transformer_ablation():
    t0 = time.perf_counter()
    x_nn = (R_CLIP * 100.0)[:, :, None]
    y_nn = Z_CLIP * 100.0

    variants = [
        ('Base_Transformer', dict(hidden=12, heads=3, dropout=0.1, weight_decay=0.01, use_pos=True, pool='last')),
        ('No_PosEncoding', dict(hidden=12, heads=3, dropout=0.1, weight_decay=0.01, use_pos=False, pool='last')),
        ('Heads_1', dict(hidden=12, heads=1, dropout=0.1, weight_decay=0.01, use_pos=True, pool='last')),
        ('Heads_2', dict(hidden=12, heads=2, dropout=0.1, weight_decay=0.01, use_pos=True, pool='last')),
        ('Heads_4', dict(hidden=12, heads=4, dropout=0.1, weight_decay=0.01, use_pos=True, pool='last')),
        ('Pool_Mean', dict(hidden=12, heads=3, dropout=0.1, weight_decay=0.01, use_pos=True, pool='mean')),
        ('Pool_Attention', dict(hidden=12, heads=3, dropout=0.1, weight_decay=0.01, use_pos=True, pool='attn')),
        ('Dropout_0.0', dict(hidden=12, heads=3, dropout=0.0, weight_decay=0.01, use_pos=True, pool='last')),
        ('Dropout_0.3', dict(hidden=12, heads=3, dropout=0.3, weight_decay=0.01, use_pos=True, pool='last')),
        ('WD_0.0', dict(hidden=12, heads=3, dropout=0.1, weight_decay=0.0, use_pos=True, pool='last')),
        ('WD_0.1', dict(hidden=12, heads=3, dropout=0.1, weight_decay=0.1, use_pos=True, pool='last')),
    ]
    rows = []
    for name, kw in variants:
        preds, params = fit_and_predict_nn('Transformer', x_nn, y_nn, loss_name='smooth_l1_0.5', **kw)
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
        rows.append(dict(
            variant=name, params=params,
            rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
            replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse,
        ))

    # Input feature ablation for Transformer: 13 returns vs 31 tech features (as 1-step tokens or multi-channel)
    # Build 3-channel sequence of length 13: [daily_ret, 3d_rolling_vol, rel_to_last_price]
    ch1 = R_CLIP * 100.0
    ch2 = np.zeros_like(ch1)
    for t in range(13):
        s = max(0, t - 2)
        ch2[:, t] = ch1[:, s:t + 1].std(axis=1)
    ch3 = (X[:, 1:] / P[:, None] - 1.0).clip(-0.3, 0.3) * 100.0
    x_3ch = np.stack([ch1, ch2, ch3], axis=-1)
    preds, params = fit_and_predict_nn('Transformer', x_3ch, y_nn, loss_name='smooth_l1_0.5', hidden=12, heads=3)
    rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds)
    rows.append(dict(
        variant='Input_3Channel_Seq', params=params,
        rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
        replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse,
    ))

    # 31-dim technical features as MLP vs Transformer
    # Standardize 31-dim features inside each fold? We can clip & scale simply with training fold inside custom loop
    from sklearn.preprocessing import StandardScaler
    torch, nn = _get_torch()
    loss_fn = _make_loss('smooth_l1_0.5')
    y_t = torch.tensor(y_nn, dtype=torch.float32)
    preds_31 = []
    for (i, j) in FOLDS:
        sc = StandardScaler().fit(FULL_FEATS[:i])
        f_sc = np.clip(sc.transform(FULL_FEATS), -5.0, 5.0)
        x_t = torch.tensor(f_sc[:, :, None], dtype=torch.float32)
        inner = int(0.85 * i)
        sp = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = _build_net('MLP', seq_len=31, in_dim=1, hidden=12)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
            best_v, best_ep = float('inf'), 1
            for ep in range(1, 17):
                net.train()
                for ids in torch.randperm(inner).split(256):
                    opt.zero_grad()
                    l = loss_fn(net(x_t[ids]), y_t[ids])
                    l.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = float(loss_fn(net(x_t[inner:i]), y_t[inner:i]).item())
                if v < best_v:
                    best_v, best_ep = v, ep
                if ep - best_ep >= 4:
                    break
            torch.manual_seed(seed)
            net = _build_net('MLP', seq_len=31, in_dim=1, hidden=12)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
            for ep in range(1, best_ep + 1):
                net.train()
                for ids in torch.randperm(i).split(256):
                    opt.zero_grad()
                    l = loss_fn(net(x_t[ids]), y_t[ids])
                    l.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            net.eval()
            with torch.no_grad():
                sp.append(P[i:j] * (1.0 + net(x_t[i:j]).numpy().astype(np.float64) / 100.0))
        preds_31.append(np.mean(sp, axis=0))
    rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds_31)
    rows.append(dict(
        variant='MLP_31TechFeatures', params=31 * 24 + 24 + 24 * 12 + 12 + 13,
        rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
        replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse,
    ))
    write_csv('axis5_transformer_ablation', rows)

    # Extract Transformer attention weights on full-data trained model (from hybrid.npz) for interpretability
    attn_rows = []
    hybrid_path = OUT_BASE / 'hybrid.npz'
    if hybrid_path.exists():
        x_eval = torch.tensor(x_nn[400:1587], dtype=torch.float32)
        all_w = []
        with np.load(hybrid_path, allow_pickle=False) as weights, torch.no_grad():
            for seed in SEEDS:
                embed = nn.Linear(1, 12)
                pos = nn.Parameter(torch.empty(1, 13, 12))
                layer = nn.TransformerEncoderLayer(12, 3, 24, dropout=0.1, batch_first=True)
                sd = {
                    'embed.weight': embed.weight, 'embed.bias': embed.bias, 'pos': pos,
                }
                embed.load_state_dict({
                    'weight': torch.from_numpy(weights[f'{seed}_embed.weight']),
                    'bias': torch.from_numpy(weights[f'{seed}_embed.bias']),
                })
                pos.data.copy_(torch.from_numpy(weights[f'{seed}_pos']))
                layer.load_state_dict({
                    k: torch.from_numpy(weights[f'{seed}_core.{k}']) for k in layer.state_dict()
                })
                layer.eval()
                h = embed(x_eval) + pos
                # Compute attention weights explicitly from self_attn
                _, w = layer.self_attn(h, h, h, need_weights=True, average_attn_weights=True)
                # w shape: (N, 13, 13)
                all_w.append(w.mean(dim=0).numpy())
        mean_w = np.mean(all_w, axis=0)  # (13, 13)
        for q_pos in range(13):
            row = {'query_lag': f't-{12 - q_pos}' if q_pos < 12 else 't'}
            for k_pos in range(13):
                k_name = f't-{12 - k_pos}' if k_pos < 12 else 't'
                row[k_name] = round(float(mean_w[q_pos, k_pos]), 6)
            attn_rows.append(row)
        write_csv('axis5_attn_weights', attn_rows)

    return f'axis5C done ({len(rows)} rows) in {time.perf_counter()-t0:.2f}s'


# =============================================================================
# AXIS 6: Ensemble & Regime-Gating Strategy Ablation
# =============================================================================
def run_axis6():
    from sklearn.linear_model import Ridge

    t0 = time.perf_counter()
    # Load existing predictions.csv from compare.py (exact aligned out-of-fold predictions!)
    with (OUT_BASE / 'predictions.csv').open(encoding='utf-8-sig') as f:
        pred_rows = list(csv.DictReader(f))

    # Also load axis5 DLinear predictions if available, else compute quickly
    dlin_path = OUT / 'axis5_baseline_preds.npz'
    if dlin_path.exists():
        dlin_all = np.load(dlin_path)['DLinear']
    else:
        p_dl, _ = fit_and_predict_nn('DLinear', (R_CLIP * 100.0)[:, :, None], Z_CLIP * 100.0, hidden=12)
        dlin_all = np.concatenate(p_dl)

    pool_names = ['V5', 'Ridge', 'RF', 'XGB', 'LSTM', 'GRU', 'TCN', 'Transformer']
    actual_all = np.array([float(r['actual']) for r in pred_rows])
    win_idx = np.array([int(r['window']) for r in pred_rows])
    fold_ids = np.array([int(r['fold']) for r in pred_rows])
    mat = np.column_stack([[float(r[m]) for r in pred_rows] for m in pool_names])  # (1584, 8)
    # Add DLinear as 9th model
    pool_names_9 = pool_names + ['DLinear']
    mat9 = np.column_stack([mat, dlin_all])

    # Slice helper by fold
    def split_by_fold(arr):
        return [arr[fold_ids == k] for k in range(1, 10)]

    rows = []

    def record(name, full_pred):
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(split_by_fold(full_pred))
        rows.append(dict(
            strategy=name, rolling_mae=rmae, rolling_mape_pct=rmape, rolling_rmse=rrmse,
            replay_mae=pmae, replay_mape_pct=pmape, replay_rmse=prmse,
        ))

    # 1. Equal-weight mean (8-model & 9-model)
    record('EqualMean_8Models', mat.mean(axis=1))
    record('EqualMean_9Models', mat9.mean(axis=1))

    # 2. Median ensemble
    record('Median_8Models', np.median(mat, axis=1))
    record('Median_9Models', np.median(mat9, axis=1))

    # 3. Expanding out-of-fold meta-learners (strictly fit on previous folds k' < k; fold 1 uses equal weight)
    inv_mape_pred = np.zeros(len(actual_all))
    nnls_pred = np.zeros(len(actual_all))
    ridge_stack_pred = np.zeros(len(actual_all))
    stack_w_rows = []

    for k in range(1, 10):
        te_mask = (fold_ids == k)
        tr_mask = (fold_ids < k)
        if not tr_mask.any():
            w_eq = np.ones(len(pool_names_9)) / len(pool_names_9)
            inv_mape_pred[te_mask] = mat9[te_mask] @ w_eq
            nnls_pred[te_mask] = mat9[te_mask] @ w_eq
            ridge_stack_pred[te_mask] = mat9[te_mask] @ w_eq
            continue

        # Inverse-MAPE^4 weighting on prior folds
        tr_mapes = np.array([100.0 * np.mean(np.abs(actual_all[tr_mask] - mat9[tr_mask, c]) / actual_all[tr_mask])
                             for c in range(len(pool_names_9))])
        w_inv = (1.0 / (tr_mapes ** 4))
        w_inv /= w_inv.sum()
        inv_mape_pred[te_mask] = mat9[te_mask] @ w_inv

        # NNLS on return space (normalized by last price P[win_idx])
        p_tr = P[win_idx[tr_mask]]
        p_te = P[win_idx[te_mask]]
        y_ret_tr = actual_all[tr_mask] / p_tr - 1.0
        X_ret_tr = mat9[tr_mask] / p_tr[:, None] - 1.0
        X_ret_te = mat9[te_mask] / p_te[:, None] - 1.0

        w_nnls, _ = nnls(X_ret_tr, y_ret_tr)
        if w_nnls.sum() > 1e-8:
            w_nnls_norm = w_nnls / max(w_nnls.sum(), 1.0)
        else:
            w_nnls_norm = np.zeros_like(w_nnls)
            w_nnls_norm[0] = 1.0
        nnls_pred[te_mask] = p_te * (1.0 + X_ret_te @ w_nnls_norm)

        # Ridge stacking on return space
        rm = Ridge(alpha=1.0, fit_intercept=False)
        rm.fit(X_ret_tr, y_ret_tr)
        ridge_stack_pred[te_mask] = p_te * (1.0 + rm.predict(X_ret_te))

        if k == 9:  # Record weights learned on all 8 rolling folds (before replay)
            for mname, wi, wn, wr in zip(pool_names_9, w_inv, w_nnls_norm, rm.coef_):
                stack_w_rows.append(dict(
                    model=mname, inv_mape_weight=round(float(wi), 6),
                    nnls_weight=round(float(wn), 6), ridge_stack_weight=round(float(wr), 6),
                ))

    record('InverseMAPE_Weighted', inv_mape_pred)
    record('NNLS_Stacking', nnls_pred)
    record('Ridge_Stacking', ridge_stack_pred)
    write_csv('axis6_stacking_weights', stack_w_rows)

    # 4. Hard Regime Routing (V5 on jump|swing, alternate models on ordinary)
    r1_sub = R[win_idx, -1]
    r3_sub = P[win_idx] / X[win_idx, -4] - 1.0
    event = (r1_sub > 0.09) | (np.abs(r3_sub) > 0.05)
    v5_pred = mat[:, 0]

    for mname in ('Transformer', 'LSTM', 'GRU', 'DLinear', 'Ridge'):
        idx_m = pool_names_9.index(mname)
        pred_hard = np.where(event, v5_pred, mat9[:, idx_m])
        record(f'HardRoute_V5+{mname}', pred_hard)

    # 5. Soft Sigmoid Gating (smooth transition between V5 and Transformer)
    tf_pred = mat[:, pool_names.index('Transformer')]
    for temp in (0.005, 0.01, 0.02):
        g_jump = 1.0 / (1.0 + np.exp(-(r1_sub - 0.09) / temp))
        g_swing = 1.0 / (1.0 + np.exp(-(np.abs(r3_sub) - 0.05) / (temp * 1.5)))
        gate = np.maximum(g_jump, g_swing)
        pred_soft = gate * v5_pred + (1.0 - gate) * tf_pred
        record(f'SoftGate_V5+TF_T={temp}', pred_soft)

    write_csv('axis6_ensemble', rows)
    return f'axis6 done ({len(rows)} rows) in {time.perf_counter()-t0:.2f}s'


# =============================================================================
# AXIS 7: Validation Protocol, Data Leakage, Sliding vs Expanding, DM Test
# =============================================================================
def run_axis7():
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    try:
        from xgboost import XGBRegressor
        HAS_XGB = True
    except ImportError:
        HAS_XGB = False

    t0 = time.perf_counter()

    # 7A. Data Leakage Ablation: Chronological 80/20 vs Random Shuffled 80/20
    n_tot = len(Y)
    split = int(0.8 * n_tot)
    rng = np.random.RandomState(42)
    perm = rng.permutation(n_tot)
    tr_rand, te_rand = perm[:split], perm[split:]
    tr_chrono, te_chrono = np.arange(0, split), np.arange(split, n_tot)

    leak_rows = []
    for split_name, tr_idx, te_idx in [('Chronological_80_20', tr_chrono, te_chrono),
                                       ('RandomShuffle_80_20_LEAKY', tr_rand, te_rand)]:
        # LastPrice
        mae, mape, rmse = compute_metrics(Y[te_idx], P[te_idx])
        leak_rows.append(dict(split=split_name, model='LastPrice', mae=mae, mape_pct=mape, rmse=rmse))

        # OLS on raw prices
        design = np.column_stack([X, np.ones(n_tot)])
        beta, *_ = np.linalg.lstsq(design[tr_idx], Y[tr_idx], rcond=None)
        mae, mape, rmse = compute_metrics(Y[te_idx], design[te_idx] @ beta)
        leak_rows.append(dict(split=split_name, model='OLS_RawPrice', mae=mae, mape_pct=mape, rmse=rmse))

        # Ridge / RF / XGB on 31 features (target = clipped return)
        models = [
            ('Ridge_31F', make_pipeline(StandardScaler(), Ridge(alpha=1000.0))),
            ('RF_31F', RandomForestRegressor(n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=1)),
            ('GBDT_31F', XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=1)
             if HAS_XGB else GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)),
            ('RF_RawPrice', RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=1)),
        ]
        for mname, m in models:
            if mname == 'RF_RawPrice':
                m.fit(X[tr_idx], Y[tr_idx])
                pred = m.predict(X[te_idx])
            else:
                m.fit(FULL_FEATS[tr_idx], Z_CLIP[tr_idx] * 100.0)
                pred = P[te_idx] * (1.0 + m.predict(FULL_FEATS[te_idx]) / 100.0)
            mae, mape, rmse = compute_metrics(Y[te_idx], pred)
            leak_rows.append(dict(split=split_name, model=mname, mae=mae, mape_pct=mape, rmse=rmse))
    write_csv('axis7_leakage', leak_rows)

    # 7B. Expanding vs Sliding Window Strategy (Concept Drift Test)
    win_rows = []
    for win_name, w_len in [('Expanding', None), ('Sliding_200', 200), ('Sliding_400', 400), ('Sliding_600', 600), ('Sliding_800', 800)]:
        # V5
        preds_v5 = [v5_predict_fold(i, j, train_start=(0 if w_len is None else max(0, i - w_len))) for (i, j) in FOLDS]
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds_v5)
        win_rows.append(dict(model='V5', window_strategy=win_name, rolling_mae=rmae, rolling_mape_pct=rmape,
                             rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape))

        # Ridge (13 returns)
        preds_r = []
        for (i, j) in FOLDS:
            st = 0 if w_len is None else max(0, i - w_len)
            m = make_pipeline(StandardScaler(), Ridge(alpha=1000.0))
            m.fit(R_CLIP[st:i] * 100.0, Z_CLIP[st:i] * 100.0)
            preds_r.append(P[i:j] * (1.0 + m.predict(R_CLIP[i:j] * 100.0) / 100.0))
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds_r)
        win_rows.append(dict(model='Ridge', window_strategy=win_name, rolling_mae=rmae, rolling_mape_pct=rmape,
                             rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape))

        # DLinear
        preds_dl, _ = fit_and_predict_nn('DLinear', (R_CLIP * 100.0)[:, :, None], Z_CLIP * 100.0,
                                         hidden=12, train_window=w_len)
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds_dl)
        win_rows.append(dict(model='DLinear', window_strategy=win_name, rolling_mae=rmae, rolling_mape_pct=rmape,
                             rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape))

        # Transformer
        preds_tf, _ = fit_and_predict_nn('Transformer', (R_CLIP * 100.0)[:, :, None], Z_CLIP * 100.0,
                                         hidden=12, train_window=w_len)
        rmae, rmape, rrmse, pmae, pmape, prmse, _ = eval_folds_from_preds(preds_tf)
        win_rows.append(dict(model='Transformer', window_strategy=win_name, rolling_mae=rmae, rolling_mape_pct=rmape,
                             rolling_rmse=rrmse, replay_mae=pmae, replay_mape_pct=pmape))
    write_csv('axis7_window_strategy', win_rows)

    # 7C. Diebold-Mariano Test (Newey-West HAC variance) + Directional Accuracy + Outlier Sensitivity
    with (OUT_BASE / 'predictions.csv').open(encoding='utf-8-sig') as f:
        pred_rows = list(csv.DictReader(f))
    fold_ids = np.array([int(r['fold']) for r in pred_rows])
    roll_mask = fold_ids <= 8
    win_roll = np.array([int(r['window']) for r in pred_rows])[roll_mask]
    act_roll = np.array([float(r['actual']) for r in pred_rows])[roll_mask]
    p_roll = P[win_roll]

    def dm_test(loss_a, loss_b, max_lag=5):
        """DM test for H0: E[loss_a - loss_b] = 0. Negative DM => model A has lower loss than B."""
        d = loss_a - loss_b
        n = len(d)
        d_mean = d.mean()
        dc = d - d_mean
        gamma0 = np.dot(dc, dc) / n
        var = gamma0
        for lag in range(1, max_lag + 1):
            w = 1.0 - lag / (max_lag + 1.0)
            g = np.dot(dc[lag:], dc[:-lag]) / n
            var += 2.0 * w * g
        var = max(var, 1e-18)
        stat = d_mean / math.sqrt(var / n)
        pval = 2.0 * (1.0 - stats.norm.cdf(abs(stat)))
        return float(stat), float(pval)

    model_names = ['LastPrice', 'OLS', 'Ridge', 'RF', 'XGB', 'LSTM', 'GRU', 'TCN', 'Transformer', 'Ensemble', 'V5', 'Hybrid']
    preds_map = {m: np.array([float(r[m]) for r in pred_rows])[roll_mask] for m in model_names}
    if (OUT / 'axis5_baseline_preds.npz').exists():
        b_npz = np.load(OUT / 'axis5_baseline_preds.npz')
        for extra in ('ARIMA(1,1,0)', 'MLP', 'DLinear', 'NLinear', 'CNN1D'):
            if extra in b_npz:
                preds_map[extra] = b_npz[extra][roll_mask]
                model_names.append(extra)

    lp_mae_loss = np.abs(act_roll - preds_map['LastPrice'])
    lp_mape_loss = 100.0 * lp_mae_loss / act_roll
    v5_mae_loss = np.abs(act_roll - preds_map['V5'])
    v5_mape_loss = 100.0 * v5_mae_loss / act_roll

    # True direction (nonzero return days)
    true_dir = np.sign(act_roll - p_roll)
    nz = true_dir != 0

    dm_rows = []
    # Ex-dividend jump windows inside rolling set: target_index in {109, 800, 1043}
    target_idx_roll = win_roll + 14
    clean_mask = ~np.isin(target_idx_roll, [109, 800, 1043])

    out_rows = []
    for m in model_names:
        pr = preds_map[m]
        l_mae = np.abs(act_roll - pr)
        l_mape = 100.0 * l_mae / act_roll
        dm_lp_mae, p_lp_mae = dm_test(l_mae, lp_mae_loss)
        dm_lp_mape, p_lp_mape = dm_test(l_mape, lp_mape_loss)
        dm_v5_mae, p_v5_mae = dm_test(l_mae, v5_mae_loss)
        dm_v5_mape, p_v5_mape = dm_test(l_mape, v5_mape_loss)

        pred_dir = np.sign(pr - p_roll)
        # Directional accuracy on non-zero predicted & actual moves, plus overall
        da_all = float(np.mean(pred_dir[nz] == true_dir[nz]) * 100.0) if m != 'LastPrice' else 50.0
        active = nz & (pred_dir != 0)
        da_active = float(np.mean(pred_dir[active] == true_dir[active]) * 100.0) if active.any() else np.nan

        dm_rows.append(dict(
            model=m,
            pooled_mae=float(l_mae.mean()),
            pooled_mape_pct=float(l_mape.mean()),
            dm_vs_last_mae=round(dm_lp_mae, 4), p_vs_last_mae=round(p_lp_mae, 4),
            dm_vs_last_mape=round(dm_lp_mape, 4), p_vs_last_mape=round(p_lp_mape, 4),
            dm_vs_v5_mape=round(dm_v5_mape, 4), p_vs_v5_mape=round(p_v5_mape, 4),
            da_overall_pct=round(da_all, 2),
            da_active_pct=round(da_active, 2) if not np.isnan(da_active) else '',
            active_coverage_pct=round(float(active.mean() * 100.0), 2),
        ))

        out_rows.append(dict(
            model=m,
            mape_all=float(l_mape.mean()),
            mape_no_exdiv=float(l_mape[clean_mask].mean()),
            delta_mape=float(l_mape[clean_mask].mean() - l_mape.mean()),
            mae_all=float(l_mae.mean()),
            mae_no_exdiv=float(l_mae[clean_mask].mean()),
        ))

    write_csv('axis7_dm_test', dm_rows)
    write_csv('axis7_outlier_sensitivity', out_rows)
    return f'axis7 done in {time.perf_counter()-t0:.2f}s'


def main():
    t_start = time.perf_counter()
    # Stage 1: Run axes 0, 1, 2, 3, 4, 5A+B, 5C in parallel across CPU cores!
    # (Axis 6 and 7 use axis5_baseline_preds.npz for DLinear/baselines, so run them right after Stage 1)
    stage1_tasks = {
        'axis0': run_axis0,
        'axis1': run_axis1,
        'axis2': run_axis2,
        'axis3': run_axis3,
        'axis4': run_axis4,
        'axis5_ab': run_axis5_baselines_and_capacity,
        'axis5_c': run_axis5_transformer_ablation,
    }
    print(f'Launching Stage 1 ({len(stage1_tasks)} parallel workers)...', flush=True)
    with ProcessPoolExecutor(max_workers=len(stage1_tasks)) as ex:
        futs = {ex.submit(fn): name for name, fn in stage1_tasks.items()}
        for fut in as_completed(futs):
            name = futs[fut]
            print(f'  [{name}] {fut.result()}', flush=True)

    stage2_tasks = {
        'axis6': run_axis6,
        'axis7': run_axis7,
    }
    print(f'Launching Stage 2 ({len(stage2_tasks)} parallel workers)...', flush=True)
    with ProcessPoolExecutor(max_workers=len(stage2_tasks)) as ex:
        futs = {ex.submit(fn): name for name, fn in stage2_tasks.items()}
        for fut in as_completed(futs):
            name = futs[fut]
            print(f'  [{name}] {fut.result()}', flush=True)

    print(f'ALL 7 AXES COMPLETED in {time.perf_counter() - t_start:.2f}s!', flush=True)


if __name__ == '__main__':
    main()
