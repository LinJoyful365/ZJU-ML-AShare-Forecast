"""固定六叶决策树，按时间扩展训练，用上一版逐窗记录校准基线。"""
import csv
import sys
from itertools import combinations
import numpy as np
from tree import HOME, OUT, LEAVES, NEW, route, fit, forecast, predict

sys.path.insert(0,str(HOME.parent/'V11复现与V13实验'))
from run import FOLDS, metrics, bootstrap
from models import ORIGINAL


def write(name, rows):
    with (OUT/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def check_interface(x, entire):
    for ids in (np.arange(0), np.arange(1), np.arange(len(x))[::-1], np.arange(19999)%len(x)):
        p = predict(x[ids])
        assert p.shape==(len(ids),1) and np.isfinite(p).all() and (p>0).all()
        np.testing.assert_array_equal(p[:,0],forecast(x[ids],entire))
    endings = [[100,100,100,110],[100,106,106,106],[100,101,100,100],
               [100,99.9,99.8,96],[100,101,100,97],[100,100,101,102]]
    cases = np.array([[100]*10+v for v in endings])
    np.testing.assert_array_equal(route(cases)[0],np.arange(6))
    only_last = np.array([[100.]*14])
    m = fit(only_last, np.array([101.]))
    assert not m['correction'].any() and m['reversal']==0


def main():
    OUT.mkdir(exist_ok=True)
    data = np.load(ORIGINAL.parent/'train_data.npy',allow_pickle=False)
    win = np.lib.stride_tricks.sliding_window_view(data,15)[:-1]
    x,y = win[:,:14],win[:,14]
    assert x.shape==(1984,14)
    with (HOME.parent/'V17分支消融实验'/'results'/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        prior=list(csv.DictReader(f))
    def old(key):
        return np.array([float(r[key]) for r in prior])
    fs=np.repeat(np.arange(1,10),[j-i for i,j in FOLDS])
    for key,values in [('window',np.arange(400,len(y))),('fold',fs),('actual',y[400:]),('last',x[400:,-1])]:
        np.testing.assert_array_equal(old(key),values)
    configs={'V5':()}
    for size in (1,2):
        for keep in combinations(NEW,size):
            configs['+'.join(LEAVES[j] for j in keep)]=keep
    configs['V18']=NEW
    configs['不限制修正方向']=NEW
    pred={key:[] for key in configs}
    params=[]
    def log_params(model,k,i):
        row=dict(fold=k,train_n=i,gain=model['gain'],reversal=model['reversal'],shrink=model['shrink'])
        for t,j in enumerate(NEW):
            row[LEAVES[j]+'_n']=model['count'][j]
            row[LEAVES[j]+'_median']=model['median'][t]
            row[LEAVES[j]+'_correction']=model['correction'][t]
        params.append(row)

    for k,(i,j) in enumerate(FOLDS,1):
        prefix=np.lib.stride_tricks.sliding_window_view(data[:i+14],15)
        np.testing.assert_array_equal(prefix,win[:i])
        model=fit(prefix[:,:14],prefix[:,14])
        log_params(model,k,i)
        for key,active in configs.items():
            pred[key].append(forecast(x[i:j],model,active,respect_direction=key!='不限制修正方向'))
    pred={key:np.concatenate(seq) for key,seq in pred.items()}
    np.testing.assert_array_equal(old('V5'),pred['V5'])
    leaf=route(x[400:])[0]
    for j,group in enumerate(('jump','swing','ordinary')):
        np.testing.assert_array_equal(np.minimum(leaf,2)==j,[r['group']==group for r in prior])
    ref=pred['V5']
    fixed=~np.isin(leaf,NEW)
    np.testing.assert_array_equal(pred['V18'][fixed],ref[fixed])
    actual=y[400:]
    err=abs(actual-ref)
    np.testing.assert_allclose(sum(err-abs(actual-pred[LEAVES[j]]) for j in NEW),
                               err-abs(actual-pred['V18']),atol=1e-14,rtol=0)
    # 三个新增条件不重复计入。保留重叠标记以核对优先级。
    overlap=(leaf==3)&((x[400:,-1]/x[400:,-2]-1)<=-.03+1e-12)
    write('predictions',[dict(window=n+400,fold=fs[n],leaf=LEAVES[leaf[n]],
        overlap_down_shock=int(overlap[n]),last=x[n+400,-1],actual=actual[n],
        **{key:q[n] for key,q in pred.items()}) for n in range(len(fs))])
    print('n by leaf',np.bincount(leaf),'overlap',overlap.sum())
    summary,leaves,folds,intervals,branch_intervals=[],[],[],[],[]
    for key,q in pred.items():
        for fold in range(1,10):
            m=fs==fold
            a,b,c=metrics(actual[m],q[m])
            folds.append(dict(model=key,fold=fold,n=m.sum(),mae=a,mape_pct=b,rmse=c))
    for phase,mask in [('rolling',fs<=8),('replay',fs==9),('all',fs>0)]:
        for key,q in pred.items():
            if phase=='rolling':
                a,b,c=np.mean([metrics(actual[fs==f],q[fs==f]) for f in range(1,9)],0)
            else:
                a,b,c=metrics(actual[mask],q[mask])
            d=err-abs(actual-q)
            summary.append(dict(phase=phase,model=key,n=mask.sum(),weight='fold' if phase=='rolling' else 'window',
                mae=a,mape_pct=b,rmse=c,better=(d[mask]>0).sum(),worse=(d[mask]<0).sum(),tied=(d[mask]==0).sum(),
                better_mae_folds=sum(d[fs==f].mean()>0 for f in np.unique(fs[mask])),
                better_mape_folds=sum((d[fs==f]/actual[fs==f]).mean()>0 for f in np.unique(fs[mask]))))
        q=pred['V18']
        d=err-abs(actual-q)
        for j,name in enumerate(LEAVES):
            m=mask&(leaf==j)
            if not m.any():
                continue
            a,b,_=metrics(actual[m],ref[m])
            u,v,_=metrics(actual[m],q[m])
            leaves.append(dict(phase=phase,leaf=name,n=m.sum(),overlap=overlap[m].sum(),
                V5_mae=a,V18_mae=u,V5_mape_pct=b,V18_mape_pct=v,drop_pp=b-v,
                contribution_pp=100*(d[m]/actual[m]).sum()/mask.sum(),
                better=(d[m]>0).sum(),worse=(d[m]<0).sum(),tied=(d[m]==0).sum()))
        for metric,delta in [('mae',d),('mape_pp',100*d/actual)]:
            for length in (10,20,40):
                lo,hi=bootstrap(delta[mask],length=length)
                intervals.append(dict(phase=phase,metric=metric,length=length,
                                      V5_minus_V18=delta[mask].mean(),low=lo,high=hi))
            for subset in [(2,),(3,),(4,),(2,3)]:
                # 对整体的贡献保留未触发窗口的零差值，按原时间顺序分块。
                gain=np.where(np.isin(leaf,subset),delta,0.)[mask]
                branch='+'.join(LEAVES[t] for t in subset)
                lo,hi=bootstrap(gain)
                branch_intervals.append(dict(phase=phase,branch=branch,metric=metric,
                                             contribution=gain.mean(),low=lo,high=hi))
    for name,rows in [('summary',summary),('leaves',leaves),('folds',folds),('intervals',intervals),
                      ('branch_intervals',branch_intervals)]:
        write(name,rows)
    # 先完成所有历史预测，最后用全部数据导出参数。
    entire=fit(x,y)
    np.testing.assert_allclose([entire['gain'],entire['reversal']],np.load(ORIGINAL.parent/'results'/'stock.npy'),rtol=0,atol=1e-12)
    log_params(entire,10,len(y))
    write('rules',params)
    np.savez(OUT/'v18.npz',**entire)
    check_interface(x,entire)
    print('All checks passed. Full fit',entire)


if __name__=='__main__':
    main()
