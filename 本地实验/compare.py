"""Local experiment only. Run from any directory with Python 3.13."""
import csv
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
prices = np.load(ROOT / 'train_data.npy', allow_pickle=False)
assert prices.shape == (1999,) and np.isfinite(prices).all() and prices.min() > 0
# Template stops at the penultimate label. Starts and stops are zero-based.
windows = np.lib.stride_tricks.sliding_window_view(prices, 15)[:-1]
X, Y = windows[:, :-1], windows[:, -1]
P = X[:, -1]
Z = Y / P - 1
EDGES = list(range(400, 1587, 150)) + [1587, len(Y)]
FOLDS = list(zip(EDGES, EDGES[1:]))
SEEDS = (17, 42, 91)


def write(name, rows):
    with (OUT / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def features(x):
    last = x[:, -1]
    diff = np.diff(x, axis=1)
    returns = diff / x[:, :-1]
    groups = {'returns': returns}
    groups['momentum'] = np.column_stack([last / x[:, -n-1] - 1 for n in (3, 5, 10, 13)])
    groups['ma'] = np.column_stack([x[:, -n:].mean(1) / last - 1 for n in (3, 5, 10, 14)])
    groups['volatility'] = np.column_stack([returns[:, -n:].std(1) for n in (3, 5, 10, 13)])
    rsi, bands = [], []
    for n in (6, 13):
        delta = diff[:, -n:]
        total = np.abs(delta).sum(1)
        # Simple-window RSI scaled to [0, 1]. A flat window is neutral.
        rsi.append(np.divide(delta.clip(min=0).sum(1), total,
                             out=np.full(len(x), .5), where=total > 0))
    for n in (7, 14):
        mean, sd = x[:, -n:].mean(1), x[:, -n:].std(1)
        bands += [np.divide(last - mean, 4 * sd, out=np.zeros(len(x)),
                            where=sd > 1e-12 * mean) + .5, 4 * sd / mean]
    groups['rsi'], groups['bands'] = np.column_stack(rsi), np.column_stack(bands)
    return groups


G = features(X)
FULL = np.column_stack(list(G.values()))
VARIANTS = {'full': FULL, 'returns_only': G['returns']}
for key in list(G)[1:]:
    VARIANTS['without_' + key] = np.column_stack([v for k, v in G.items() if k != key])


def audit():
    assert X.shape == (1984, 14) and np.isfinite(FULL).all()
    assert np.array_equal(X[0], prices[:14]) and Y[-1] == prices[-2]
    dummy = features(np.array([[1.] * 14, list(range(1, 15)), list(range(14, 0, -1))]))
    np.testing.assert_allclose(dummy['rsi'], [[.5, .5], [1, 1], [0, 0]])
    np.testing.assert_allclose(dummy['bands'][0], [.5, 0, .5, 0])
    np.testing.assert_allclose(dummy['momentum'][1, 0], 14 / 11 - 1)
    np.testing.assert_allclose(dummy['ma'][1, 0], 13 / 14 - 1)
    for i, j in FOLDS:
        # Remove all observations after the first forecast origin.
        prefix = np.lib.stride_tricks.sliding_window_view(prices[:i+14], 14)
        for k, v in features(prefix).items():
            np.testing.assert_allclose(v, G[k][:i+1])
    for k, v in features(X * 10).items():
        np.testing.assert_allclose(v, G[k], atol=1e-10)
    write('folds', [dict(fold=k, train_rows=i, start=i, stop_exclusive=j,
                          first_target=i+14, last_target=j+13, role='rolling' if j<=1587 else 'replay')
                    for k, (i, j) in enumerate(FOLDS, 1)])
    print('audit passed', FULL.shape, {k:v.shape[1] for k,v in G.items()})


if __name__ == '__main__' and 'audit' in sys.argv:
    audit()
    sys.exit()


def conditional(i, j):
    jump = G['returns'][:, -1] > .09
    r3 = G['momentum'][:, 0]
    swing = (~jump) & (np.abs(r3) > .05)
    events = Z[:i][jump[:i]]
    gain = (events.clip(-.06, .06).sum() + .35) / (len(events) + 10)
    signed = (Z[:i] * np.sign(r3[:i]))[swing[:i]]
    rev = np.median(signed) * len(signed) / (len(signed) + 150) if len(signed) else 0.
    return (P * (1 + gain * jump + rev * swing * np.sign(r3)))[i:j]


def metrics(actual, predicted):
    e = np.abs(actual - predicted)
    return np.array([e.mean(), 100 * (e / actual).mean(), np.sqrt((e**2).mean())])


def save_predictions(name, blocks):
    rows = []
    for k, ((i, j), block) in enumerate(zip(FOLDS, blocks), 1):
        assert all(v.shape == (j-i,) and np.isfinite(v).all() for v in block.values())
        for a in range(i, j):
            rows.append(dict(fold=k, window=a, target_index=a+14, actual=Y[a],
                             **{key:v[a-i] for key,v in block.items()}))
    write(name, rows)


def traditional():
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from xgboost import XGBRegressor
    blocks = []
    design = np.column_stack([X, np.ones(len(X))])
    for i, j in FOLDS:
        block = {'LastPrice': P[i:j], 'OLS': design[i:j] @ np.linalg.lstsq(
                 design[:i], Y[:i], rcond=None)[0], 'V5': conditional(i, j)}
        for variant, data in VARIANTS.items():
            models = {
                'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=1000)),
                'RF': RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=30,
                                            max_features=.6, n_jobs=1, random_state=42),
                'XGB': XGBRegressor(n_estimators=60, max_depth=2, learning_rate=.04,
                                    min_child_weight=30, subsample=.85, colsample_bytree=.8,
                                    reg_lambda=10, n_jobs=1, random_state=42)}
            for name, model in models.items():
                model.fit(data[:i], Z[:i].clip(-.10, .10) * 100)
                pred = model.predict(data[i:j]) / 100
                key = name if variant == 'full' else name + '_' + variant
                block[key] = P[i:j] * (1 + pred)
        blocks.append(block)
    save_predictions('traditional', blocks)
    for key in blocks[0]:
        results = np.stack([metrics(Y[i:j], block[key]) for (i,j),block in zip(FOLDS,blocks)])
        print(key, results[:-1].mean(0).round(6), results[-1].round(6))


if __name__ == '__main__' and 'traditional' in sys.argv:
    traditional()
    sys.exit()


def neural(export_only=False):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # 13 one-day returns in percentage points, in chronological order.
    data = torch.tensor(G['returns'].clip(-.10, .10) * 100, dtype=torch.float32).unsqueeze(-1)
    target = torch.tensor(Z.clip(-.10, .10) * 100, dtype=torch.float32)

    class Causal(nn.Module):
        def __init__(self, channels, dilation):
            super().__init__()
            self.layer = nn.Sequential(nn.ConstantPad1d((2*dilation, 0), 0.),
                                       nn.Conv1d(channels, 12, 3, dilation=dilation), nn.GELU())

        def forward(self, x):
            return self.layer(x)

    class Net(nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.kind = kind
            if kind in ('LSTM', 'GRU'):
                self.core = getattr(nn, kind)(1, 12, batch_first=True)
            elif kind == 'TCN':
                self.core = nn.Sequential(Causal(1, 1), Causal(12, 2), Causal(12, 4))
            else:
                self.embed = nn.Linear(1, 12)
                self.pos = nn.Parameter(torch.randn(1, 13, 12) * .05)
                self.core = nn.TransformerEncoderLayer(12, 3, 24, dropout=.1, batch_first=True)
            self.output = nn.Linear(12, 1)
            nn.init.zeros_(self.output.bias)

        def forward(self, x):
            if self.kind == 'TCN':
                h = self.core(x.transpose(1, 2))[:, :, -1]
            elif self.kind == 'Transformer':
                h = self.core(self.embed(x) + self.pos)[:, -1]
            else:
                h = self.core(x)[0][:, -1]
            return self.output(h).flatten()

    loss_fn = nn.SmoothL1Loss(beta=.5)
    logs, seeds, blocks = [], [], []

    def fit(kind, seed, size, epochs, validate):
        torch.manual_seed(seed)
        net = Net(kind)
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
        best, chosen = np.inf, 0
        for epoch in range(1, epochs + 1):
            net.train()
            for ids in torch.randperm(size).split(256):
                opt.zero_grad()
                loss = loss_fn(net(data[ids]), target[ids])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
            net.eval()
            if validate:
                with torch.no_grad():
                    tr = loss_fn(net(data[:size]), target[:size]).item()
                    val = loss_fn(net(data[size:i]), target[size:i]).item()
                logs.append(dict(fold=k, model=kind, seed=seed, epoch=epoch,
                                 train_loss=tr, val_loss=val, inner_train=size, inner_stop=i))
                if val < best:
                    best, chosen = val, epoch
                if epoch - chosen >= 4:
                    break
        return net, chosen

    if export_only:
        i, k = len(Y), 10
        arrays = {}
        for seed in SEEDS:
            _, chosen = fit('Transformer', seed, int(.85*i), 16, True)
            net, _ = fit('Transformer', seed, i, chosen, False)
            for key, value in net.state_dict().items():
                arrays[str(seed) + '_' + key] = value.detach().cpu().numpy()
            print('Full-data seed and epochs', seed, chosen)
        np.savez(OUT / 'hybrid.npz', **arrays)
        return

    for k, (i, j) in enumerate(FOLDS, 1):
        block = {}
        for kind in ('LSTM', 'GRU', 'TCN', 'Transformer'):
            forecasts = []
            for seed in SEEDS:
                _, chosen = fit(kind, seed, int(.85*i), 16, True)
                net, _ = fit(kind, seed, i, chosen, False)
                with torch.no_grad():
                    pred = P[i:j] * (1 + net(data[i:j]).numpy().astype(float) / 100)
                forecasts.append(pred)
                mae, mape, rmse = metrics(Y[i:j], pred)
                seeds.append(dict(fold=k, model=kind, seed=seed, best_epoch=chosen,
                                  params=sum(p.numel() for p in net.parameters()),
                                  mae=mae, mape_pct=mape, rmse=rmse))
            block[kind] = np.mean(forecasts, axis=0)
        blocks.append(block)
        print('Completed fold', k, flush=True)
    write('loss', logs)
    write('seeds', seeds)
    save_predictions('neural', blocks)


def predict_hybrid(test_x):
    """Local candidate. Load the fixed V5 model and the three fitted Transformers."""
    import torch
    from torch import nn
    torch.set_num_threads(1)
    x = np.asarray(test_x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 14 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError('Expected positive finite prices, shape (N,14)')
    gain, reversal = np.load(ROOT / 'results' / 'stock.npy', allow_pickle=False)
    r = np.diff(x, axis=1) / x[:, :-1]
    jump = r[:, -1] > .09
    r3 = x[:, -1] / x[:, -4] - 1
    swing = np.abs(r3) > .05
    normal = ~(jump | swing)
    adj = np.where(jump, gain, np.sign(r3) * reversal * swing)
    if normal.any():
        z = torch.tensor(100 * r[normal].clip(-.1, .1), dtype=torch.float32).unsqueeze(-1)
        out = np.zeros(len(z))
        with np.load(OUT / 'hybrid.npz', allow_pickle=False) as weights, torch.no_grad():
            for seed in SEEDS:
                model = nn.Module()
                model.embed = nn.Linear(1, 12)
                model.pos = nn.Parameter(torch.empty(1,13,12))
                model.core = nn.TransformerEncoderLayer(12, 3, 24, dropout=.1, batch_first=True)
                model.output = nn.Linear(12, 1)
                model.load_state_dict({key:torch.from_numpy(weights[str(seed)+'_'+key])
                                       for key in model.state_dict()})
                model.eval()
                for a in range(0, len(z), 512):
                    h = model.core(model.embed(z[a:a+512]) + model.pos)
                    out[a:a+512] += model.output(h[:, -1]).flatten().numpy()
        adj[normal] = out / (100 * len(SEEDS))
    return (x[:, -1] * (1 + adj)).reshape(-1, 1)


def verify_candidate():
    import time
    test = np.resize(X, (19999, 14))
    start = time.perf_counter()
    pred = predict_hybrid(test)
    print('19999 rows, seconds', time.perf_counter()-start)
    assert pred.shape == (19999, 1) and np.isfinite(pred).all()
    assert predict_hybrid(test[:0]).shape == (0,1)
    np.testing.assert_allclose(predict_hybrid(test[:1]), pred[:1], rtol=1e-6)
    np.testing.assert_allclose(predict_hybrid(X[::-1])[::-1], pred[:len(X)], rtol=1e-6)
    event = (G['returns'][:, -1] > .09) | (abs(G['momentum'][:, 0]) > .05)
    np.testing.assert_allclose(pred[:len(X), 0][event], predict_v5_reference(X[event]))


def predict_v5_reference(x):
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('v5', ROOT / 'main.py')
    mod = module_from_spec(spec)
    previous = Path.cwd()
    try:
        os.chdir(ROOT)
        spec.loader.exec_module(mod)
        return mod.predict(x).ravel()
    finally:
        os.chdir(previous)


if __name__ == '__main__' and 'export' in sys.argv:
    neural(export_only=True)
    verify_candidate()
    sys.exit()


if __name__ == '__main__' and 'neural' in sys.argv:
    neural()
    sys.exit()


def read(name):
    with (OUT / (name + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def summarize():
    classic, deep = read('traditional'), read('neural')
    assert len(classic) == len(deep) == len(Y) - EDGES[0]
    deep_names = ['LSTM', 'GRU', 'TCN', 'Transformer']
    members = ['V5', 'Ridge', 'RF', 'XGB'] + deep_names
    names = ['LastPrice', 'OLS'] + members + ['Ensemble', 'Hybrid']
    curves = []
    for idx, (a, d) in enumerate(zip(classic, deep), EDGES[0]):
        for row in (a,d):
            assert int(row['window']) == idx and float(row['actual']) == Y[idx]
            assert int(row['target_index']) == idx+14
            i,j = FOLDS[int(row['fold'])-1]
            assert i <= idx < j
        a.update({k:d[k] for k in deep_names})
        a['Ensemble'] = np.mean([float(a[m]) for m in members])
        event = G['returns'][idx, -1] > .09 or abs(G['momentum'][idx, 0]) > .05
        a['Hybrid'] = a['V5'] if event else a['Transformer']
        curves.append({k:a[k] for k in ['fold','window','target_index','actual'] + names})
    write('predictions', curves)
    logs, runs = read('loss'), read('seeds')
    assert len(runs) == len(FOLDS) * len(SEEDS) * len(deep_names)
    def run_id(row):
        return (int(row['fold']), row['model'], int(row['seed']))
    assert {run_id(r) for r in runs} == {(k,m,s) for k in range(1,10) for m in deep_names for s in SEEDS}
    for run in runs:
        rows = [r for r in logs if run_id(r) == run_id(run)]
        assert int(min(rows, key=lambda r: float(r['val_loss']))['epoch']) == int(run['best_epoch'])
        assert all(int(r['inner_stop']) == FOLDS[int(r['fold'])-1][0] for r in rows)
    cases = []
    for split, start, stop in [('rolling_pooled',400,1587), ('replay',1587,len(Y))]:
        jump = G['returns'][start:stop,-1] > .09
        swing = (~jump) & (np.abs(G['momentum'][start:stop,0]) > .05)
        for label, mask in [('jump',jump), ('swing',swing), ('ordinary',~(swing|jump)), ('non_jump',~jump)]:
            for model in names:
                pred = np.array([float(row[model]) for row in curves[start-400:stop-400]])
                mae, mape, rmse = metrics(Y[start:stop][mask], pred[mask])
                cases.append(dict(split=split, group=label, model=model, count=mask.sum(),
                                  mae=mae, mape_pct=mape, rmse=rmse))
    write('regimes', cases)
    metrics_by_model, detail = {}, []
    for name in list(classic[0])[4:]:
        pred = np.array([float(a[name]) for a in classic])
        all_stats = []
        for k, (i,j) in enumerate(FOLDS,1):
            values = metrics(Y[i:j], pred[i-400:j-400])
            all_stats.append(values)
            detail.append(dict(model=name, fold=k, role='rolling' if k<=8 else 'replay',
                               mae=values[0], mape_pct=values[1], rmse=values[2]))
        metrics_by_model[name] = np.stack(all_stats)
    write('metrics_by_fold', detail)
    summary, ablations = [], []
    ref = metrics_by_model['V5'][:-1]
    for name, stats in metrics_by_model.items():
        valid, replay = stats[:-1], stats[-1]
        mae,mape,rmse = valid.mean(0)
        if name in names:
            wins = np.all(valid[:,:2] < ref[:,:2], axis=1).sum()
            summary.append(dict(model=name, rolling_mae=mae, rolling_mape_pct=mape,
                                rolling_rmse=rmse, folds_beating_V5_both=wins,
                                replay_mae=replay[0], replay_mape_pct=replay[1], replay_rmse=replay[2]))
        elif '_' in name:
            model, variant = name.split('_', 1)
            delta = (valid - metrics_by_model[model][:-1]).mean(0)
            ablations.append(dict(model=model, variant=variant, feature_count=VARIANTS[variant].shape[1],
                                  rolling_mae=mae, rolling_mape_pct=mape,
                                  delta_mae=delta[0], delta_mape_points=delta[1]))
    summary.sort(key=lambda row: row['rolling_mape_pct'])
    write('summary', summary)
    write('ablation', ablations)
    assert len(summary) == 12 and len(ablations) == 18
    for row in summary:
        print(row['model'], *(round(float(v), 6) for v in list(row.values())[1:]))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        audit()
        traditional()
        neural()
        neural(export_only=True)
        verify_candidate()
    elif sys.argv[1:] != ['summary']:
        raise SystemExit('Use audit, traditional, neural, summary or no argument for all stages.')
    summarize()
