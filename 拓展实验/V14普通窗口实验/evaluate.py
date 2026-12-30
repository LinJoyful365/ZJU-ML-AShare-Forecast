"""核验逐窗预测，并对相同测试窗口计算配对误差差值。"""
import csv
import numpy as np
import torch
from train import OUT, ORIGINAL, PREV, MODES, FOLDS, SEEDS, states, metrics, predict, write
from models import predict as old_predict
from run import bootstrap


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def column(rows, key, dtype=float):
    return np.asarray([r[key] for r in rows], dtype=dtype)


def check_inference():
    raw = np.load(ORIGINAL.parent/'train_data.npy', allow_pickle=False)
    x = np.lib.stride_tricks.sliding_window_view(raw, 15)[:-1,:14]
    j, s, _, _ = states(x)
    p = predict(x)
    assert p.shape == (1984, 1) and np.isfinite(p).all() and (p > 0).all()
    np.testing.assert_array_equal(p[j|s], old_predict(x[j|s], 'V11'))
    np.testing.assert_allclose(p, predict(x[::-1])[::-1], rtol=0, atol=1e-6)
    assert predict(x[:0]).shape == (0, 1)
    idx = np.arange(19999) % len(x)
    np.testing.assert_allclose(p[idx], predict(x[idx]), rtol=0, atol=1e-6)
    print("Inference OK")


def main():
    torch.set_num_threads(1)
    rows = table(OUT/'predictions.csv')
    old = table(PREV/'results'/'predictions.csv')
    y, group, fold = column(rows,'actual'), column(rows,'group',str), column(rows,'fold',int)
    for key in ('window','fold','actual','last','V5','V11'):
        np.testing.assert_array_equal(column(rows,key), column(old,key))
    np.testing.assert_array_equal(group, column(old,'group',str))
    normal = group == 'ordinary'
    preds = {m:column(rows,m) for m in ('V5','V11',*MODES)}
    for m in MODES:
        np.testing.assert_array_equal(preds[m][~normal], preds['V11'][~normal])
        assert np.isfinite(preds[m]).all()
    for key in ('V13','V13_retrained'):
        delta = preds['V13'] - column(old,key)
        print(key,'max abs diff',max(abs(delta)))
        np.testing.assert_allclose(delta,0,rtol=0,atol=1e-6)
    folds = []
    for k,(i,j) in enumerate(FOLDS,1):
        ix = fold == k
        np.testing.assert_array_equal(column(rows,'window',int)[ix], np.arange(i,j))
        for name,p in preds.items():
            a,b,c = metrics(y[ix],p[ix])
            folds.append(dict(fold=k,model=name,n=ix.sum(),mae=a,mape_pct=b,rmse=c))
    write('folds',folds)
    summary, pairs = [], []
    for phase,mask in [('rolling',fold<=8),('replay',fold==9)]:
        for leaf in ('all','jump','swing','ordinary'):
            ix = mask if leaf == 'all' else mask & (group==leaf)
            for name,p in preds.items():
                a,b,c = metrics(y[ix],p[ix])
                summary.append(dict(phase=phase,group=leaf,weight='window',model=name,
                                    n=ix.sum(),mae=a,mape_pct=b,rmse=c))
                if phase=='rolling' and leaf=='all':
                    a,b,c = np.mean([metrics(y[fold==k],p[fold==k]) for k in range(1,9)],0)
                    summary.append(dict(phase=phase,group=leaf,weight='fold',model=name,
                                        n=ix.sum(),mae=a,mape_pct=b,rmse=c))
                if leaf in ('all','ordinary'):
                    print(phase,leaf,name,ix.sum(),round(a,8),round(b,8),round(c,8))
        # 让连续时间块包含所有事件窗口的零差值。
        for name in ('V14','valid_only','both'):
            d = abs(preds[name]-y)-abs(preds['V13']-y)
            for metric,v in [('mae',d),('mape_pp',100*d/y)]:
                lo,hi = bootstrap(v[mask])
                u = v[mask & normal]
                pairs.append(dict(phase=phase,model=name,baseline='V13',metric=metric,
                                  window_mean=v[mask].mean(),ci_low=lo,ci_high=hi,
                                  ordinary_mean=u.mean(),ordinary_better=(u<0).sum(),
                                  ordinary_tied=(u==0).sum(),ordinary_worse=(u>0).sum(),
                                  better_folds=sum(v[fold==k].mean()<0 for k in np.unique(fold[mask]))))
                if name=='V14':
                    print(pairs[-1])
    write('summary',summary)
    write('paired',pairs)
    seeds = table(OUT/'seeds.csv')
    comparison = []
    for k in range(1,10):
        for seed in SEEDS:
            choices = {r['mode']:r for r in seeds if int(r['fold'])==k and int(r['seed'])==seed}
            assert set(choices)==set(MODES)
            a,b = choices['V13'],choices['V14']
            comparison.append(dict(fold=k,seed=seed,epoch13=a['epoch'],epoch14=b['epoch'],
                ordinary_delta_mae=float(b['ordinary_mae'])-float(a['ordinary_mae']),
                ordinary_delta_mape_pp=float(b['ordinary_mape_pct'])-float(a['ordinary_mape_pct'])))
    write('seed_pairs',comparison)
    check_inference()


if __name__ == '__main__':
    main()
