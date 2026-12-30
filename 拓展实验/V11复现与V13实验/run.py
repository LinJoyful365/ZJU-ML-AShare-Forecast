"""重建 V11 并逐折评估 V13。默认复用原始 CSV，若有 retrained/neural.csv 则同时评估重训结果。"""
import csv
from pathlib import Path
import numpy as np
from models import ORIGINAL, HERE, branches, states, fit

OUT = HERE / 'results'
EDGES = list(range(400, 1587, 150)) + [1587, 1984]
FOLDS = list(zip(EDGES, EDGES[1:]))


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def write(name, rows):
    with (OUT / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metrics(y, p):
    error = abs(y - p)
    return np.array([error.mean(), (error / y).mean()*100, np.sqrt(np.mean(error**2))])


def bootstrap(d, length=20, reps=5000):
    # 配对循环分块：连零差值也保留。其统计口径为逐窗合并，非八折等权。
    n = len(d)
    rng = np.random.RandomState(42)
    starts = rng.randint(n, size=(reps, (n + length - 1)//length))
    idx = (starts[:, :, None] + np.arange(length)) % n
    means = d[idx.reshape(reps, -1)[:, :n]].mean(1)
    return np.percentile(means, [2.5, 97.5])


def aligned(path, y, fold):
    a = read(path)
    idx = np.arange(400, 1984)
    for key, expected in [('window', idx), ('target_index', idx+14),
                          ('actual', y), ('fold', fold)]:
        np.testing.assert_array_equal(a[key], expected)
    assert np.isfinite(a['Transformer']).all()
    return a


def evaluate():
    OUT.mkdir(exist_ok=True)
    raw = np.load(ORIGINAL.parent / 'train_data.npy', allow_pickle=False)
    windows = np.lib.stride_tricks.sliding_window_view(raw, 15)[:-1]
    X, Y = windows[:, :14], windows[:, 14]
    assert X.shape == (1984, 14)
    y = Y[400:]
    fold = np.repeat(np.arange(1, 10), np.diff(EDGES))
    a = aligned(ORIGINAL / 'predictions.csv', y, fold)
    tr = aligned(ORIGINAL / 'neural.csv', y, fold)['Transformer']
    np.testing.assert_array_equal(a['Transformer'], tr)
    np.testing.assert_array_equal(X[400:, -1], a['LastPrice'])
    jump, swing, _, _ = states(X[400:])
    ordinary = ~(jump | swing)
    groups = np.select([jump, swing], ['jump', 'swing'], default='ordinary')
    saved = []
    parts = {key: [] for key in ['V5','V10_first10','V10_last','V11_150','V11_60','V11']}
    for k, (i, j) in enumerate(FOLDS, 1):
        # 所有条件统计量仅从当前训练前缀计算。切掉预测期的价格后应得到相同的前缀。
        train = np.lib.stride_tricks.sliding_window_view(raw[:i+14], 15)
        np.testing.assert_array_equal(train, windows[:i])
        model = fit(train[:, :-1], train[:, -1])
        for lam in (150, 60, 30):
            base, long, short, both, normal = branches(X[i:j], model, lam)
            np.testing.assert_array_equal(normal, ordinary[i-400:j-400])
            parts['V11' if lam == 30 else f'V11_{lam}'].append(both)
            if lam == 60:
                parts['V5'].append(base)
                parts['V10_first10'].append(long)
                parts['V10_last'].append(short)
        for q, feature in enumerate(('first10','last')):
            for same in (0, 1):
                n, med = model['count'][q,same], model['median'][q,same]
                saved.append(dict(fold=k, train_n=i, feature=feature, same=same, n=n,
                                  median=med, gain=model['gain'], base=model['base'],
                                  shrunk=(n*med+30*model['base'])/(n+30)))
    pred = {key:np.concatenate(seq) for key,seq in parts.items()}
    np.testing.assert_allclose(pred['V5'], a['V5'], rtol=0, atol=1e-12)
    v5, v11 = pred['V5'], pred['V11']
    np.testing.assert_array_equal(v11[~swing], v5[~swing])
    np.testing.assert_allclose((pred['V10_first10']+pred['V10_last'])/2, pred['V11_60'])
    # 真正逐窗选择专家，不从指标反推预测。
    pred['V12'] = np.where(ordinary, tr, v5)
    pred['V13'] = np.where(ordinary, tr, v11)
    np.testing.assert_allclose(pred['V12'], a['Hybrid'], rtol=0, atol=1e-12)
    fresh = HERE/'retrained'/'neural.csv'
    if fresh.exists():
        local = aligned(fresh, y, fold)['Transformer']
        print('Transformer max price deviation:', np.max(abs(local-tr)))
        pred['V12_retrained'] = np.where(ordinary, local, v5)
        pred['V13_retrained'] = np.where(ordinary, local, v11)
    scores = {}
    detail = []
    for name, p in pred.items():
        scores[name] = np.array([metrics(y[fold==k], p[fold==k]) for k in range(1,10)])
        for k, (mae, mape, rmse) in enumerate(scores[name], 1):
            detail.append(dict(model=name, fold=k, n=int(sum(fold==k)), mae=mae, mape_pct=mape, rmse=rmse))
    table = []
    for name, v in scores.items():
        mae, mape, rmse = v[:8].mean(0)
        wins = {f'better_than_{b}_both': int((v[:8,:2] < scores[b][:8,:2]).all(1).sum())
                for b in ('V5','V11','V12')}
        table.append(dict(model=name, rolling_mae=mae, rolling_mape_pct=mape, rolling_rmse=rmse,
                          replay_mae=v[8,0], replay_mape_pct=v[8,1], replay_rmse=v[8,2], **wins))
        print(name, *np.round([mae,mape,rmse,*v[8]],9), *wins.values())
    # 只把日志作为复现断言，预测、参数、汇总均由数据计算。
    for name, reference in {
        'V10_first10':(.277804,1.840629), 'V10_last':(.277870,1.840961),
        'V11_150':(.277920,1.841176), 'V11_60':(.277751,1.840354),
        'V11':(.277652,1.839885)}.items():
        np.testing.assert_allclose(scores[name][:8,:2].mean(0), reference, rtol=0, atol=5e-7)
        if name.startswith('V11'):
            assert np.all(scores[name][:8,:2]<scores['V5'][:8,:2],axis=1).sum()==6
    np.testing.assert_allclose(scores['V11'][8,:2], [.108437,2.475064], rtol=0, atol=5e-7)
    np.testing.assert_allclose(scores['V13'][:,:2], (scores['V11']+scores['V12']-scores['V5'])[:,:2], atol=1e-12)
    pairs, by_group = [], []
    for segment, mask in [('rolling',fold<=8),('replay',fold==9)]:
        for group in ('jump','swing','ordinary'):
            choice = mask & (groups==group)
            for model in ['V5','V11','V12','V13']:
                err = metrics(y[choice],pred[model][choice])
                by_group.append(dict(segment=segment,group=group,n=int(choice.sum()),model=model,
                                     mae=err[0],mape_pct=err[1],rmse=err[2]))
        for ref in ('V5','V11','V12'):
            d = (abs(pred['V13']-y)-abs(pred[ref]-y))[mask]
            for key, delta in [('MAE',d), ('MAPE_pp',100*d/y[mask])]:
                for block in (10,20,40):
                    lo,hi=bootstrap(delta,block)
                    pairs.append(dict(segment=segment,contrast='V13-'+ref,metric=key,block=block,
                                      mean=delta.mean(),lo=lo,hi=hi,win=int(sum(d<0)),
                                      loss=int(sum(d>0)),tie=int(sum(d==0))))
                    if block==20:
                        print(segment,ref,key,*np.round([delta.mean(),lo,hi],8),sum(d<0),sum(d>0),sum(d==0))
    write('summary',table)
    write('by_fold',detail)
    write('by_group',by_group)
    write('coefficients',saved)
    write('bootstrap',pairs)
    write('predictions',[dict(window=i+400,fold=fold[i],group=groups[i],actual=y[i],last=X[i+400,-1],
                              Transformer=tr[i],**{key:p[i] for key,p in pred.items()}) for i in range(len(y))])
    # 全量参数只供新输入，不参与以上历史评价。
    full = fit(X, Y)
    np.testing.assert_allclose([full['gain'], full['base']], np.load(ORIGINAL.parent/'results'/'stock.npy'))
    np.savez(OUT/'rules.npz', **full)


if __name__ == '__main__':
    evaluate()
