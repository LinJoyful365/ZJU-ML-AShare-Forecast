"""按同一批输入窗口比较三个叶节点，保留折等权和逐窗合并两种口径。"""
import csv
from pathlib import Path
import numpy as np
from models import ORIGINAL, states

OUT = Path(__file__).resolve().parent / 'results'


def read(name):
    with (OUT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = read('predictions.csv')
    w = np.array([int(r['window']) for r in rows])
    folds = np.array([int(r['fold']) for r in rows])
    np.testing.assert_array_equal(w, np.arange(400, 1984))
    prices = np.load(ORIGINAL.parent / 'train_data.npy', allow_pickle=False)
    x = prices[w[:, None] + np.arange(14)]
    y = prices[w + 14]
    np.testing.assert_array_equal(y, [float(r['actual']) for r in rows])
    jump, swing, _, _ = states(x)
    groups = np.select([jump, swing], ['jump', 'swing'], default='ordinary')
    np.testing.assert_array_equal(groups, [r['group'] for r in rows])
    names = {'jump':'单日大涨', 'swing':'三日波动', 'ordinary':'普通窗口'}
    preds = {k: np.array([float(r[k]) for r in rows]) for k in ('V5','V12','V13')}
    err = {k: abs(p-y) for k,p in preds.items()}
    source = {(r['segment'],r['group'],r['model']): r for r in read('by_group.csv')}
    summary = {r['model']: r for r in read('summary.csv')}
    metrics, pairs, per_fold = [], [], []
    for period, fs in [('rolling',range(1,9)),('replay',[9])]:
        use = np.isin(folds, fs)
        wt = np.zeros(len(y))
        for k in fs:
            wt[folds==k] = 1/(len(fs)*sum(folds==k))
        for group, label in names.items():
            m = use & (groups == group)
            for model, errors in err.items():
                loss = errors[m]
                mae, mape, rmse = loss.mean(), (loss/y[m]).mean()*100, np.sqrt(np.mean(loss**2))
                old = source[period,group,model]
                np.testing.assert_allclose([mae,mape,rmse],[float(old[k]) for k in ('mae','mape_pct','rmse')],atol=1e-12,rtol=0)
                metrics.append(dict(阶段=period,叶节点=label,样本数=int(m.sum()),占比百分数=100*m.sum()/use.sum(),
                                    模型=model,MAE=mae,MAPE百分数=mape,RMSE=rmse))
            for ref in ('V5','V12'):
                d = err[ref]-err['V13']
                changed = (preds[ref][m] != preds['V13'][m]).sum()
                if (ref=='V12' and group!='swing') or group=='jump':
                    assert changed==0
                wins, losses, ties = int(sum(d[m]>0)), int(sum(d[m]<0)), int(sum(d[m]==0))
                ae = d[m].mean()
                ape = (100*d[m]/y[m]).mean()
                contribution = {}
                for metric, delta, col in [('MAE',d,'mae'),('MAPE',100*d/y,'mape_pct')]:
                    total = (wt*delta).sum()
                    key = period+'_'+col
                    np.testing.assert_allclose(total,float(summary[ref][key])-float(summary['V13'][key]),atol=1e-12)
                    benefit = (wt[m]*delta[m]).sum()
                    contribution[metric+'对总体降幅的贡献'] = benefit
                    contribution[metric+'贡献占比百分数'] = 100*benefit/total if total else None
                pairs.append(dict(阶段=period,叶节点=label,对照=ref,预测值不同=int(changed),V13胜=wins,V13负=losses,
                                  平=ties,组内MAE降幅=ae,组内MAPE降幅百分点=ape,**contribution))
                for k in fs:
                    sub = m & (folds==k)
                    if sub.any():
                        per_fold.append(dict(阶段=period,折=k,叶节点=label,对照=ref,样本数=int(sub.sum()),
                                             MAE降幅=d[sub].mean(),MAPE降幅百分点=(100*d[sub]/y[sub]).mean()))
                print(period, label, ref, wins,losses,ties, 'drops',ae,ape, 'shares',list(contribution.values()))
    save('leaf_metrics.csv',metrics)
    save('leaf_comparison.csv',pairs)
    save('leaf_folds.csv',per_fold)


if __name__ == '__main__':
    main()
