"""汇总 V17 的分支消融结果，打包并校验本地 Mo 推理入口。"""
import csv
import importlib.util
import os
import shutil
import numpy as np
import torch
from train_v17 import HOME, V16, OUT, ORIGINAL, write, states, metrics, ALPHA
from run import bootstrap
from train import predict as predict_v14


def analyze():
    with (OUT/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    def col(key):
        return np.array([float(r[key]) for r in rows])
    y,k,p=col('actual'),col('fold'),col('V17')
    groups=np.array([r['group'] for r in rows])
    summary,paired,folds,leaves=[],[],[],[]
    for phase,mask in [('rolling',k<=8),('replay',k==9),('all',k>0)]:
        for name in ('V5','V11','V16','V17'):
            q=col(name)
            if phase=='rolling':
                per_fold=[]
                for i in range(1,10):
                    a,m,r=metrics(y[k==i],q[k==i])
                    folds.append(dict(fold=i,model=name,n=(k==i).sum(),mae=a,mape_pct=m,rmse=r))
                    if i<9:
                        per_fold.append((a,m,r))
                a,m,r=np.mean(per_fold,axis=0)
            else:
                a,m,r=metrics(y[mask],q[mask])
            print(phase,name,'MAE,MAPE,RMSE',a,m,r)
            summary.append(dict(phase=phase,model=name,n=mask.sum(),weight='fold' if phase=='rolling' else 'window',
                                mae=a,mape_pct=m,rmse=r))
            for leaf in ('jump','swing','ordinary'):
                sel=mask & (groups==leaf)
                a,m,r=metrics(y[sel],q[sel])
                leaves.append(dict(phase=phase,model=name,group=leaf,n=sel.sum(),mae=a,mape_pct=m,rmse=r))
            if name!='V17':
                d=abs(y-p)-abs(y-q)
                for metric,v in [('mae',d),('mape_pp',d*100/y)]:
                    lo,hi=bootstrap(v[mask])
                    paired.append(dict(phase=phase,baseline=name,metric=metric,pooled_mean=v[mask].mean(),
                                       low=lo,high=hi,better=(v[mask]<0).sum(),tied=(v[mask]==0).sum(),
                                       worse=(v[mask]>0).sum(),
                                       better_folds=sum(v[k==i].mean()<0 for i in np.unique(k[mask]))))
    # V16 换掉两个分支产生的绝对误差差值，应与两个独立替换的差值之和相同。
    np.testing.assert_allclose(abs(col('V16')-y)+abs(col('V5')-y),
                               abs(p-y)+abs(col('V11')-y),rtol=0,atol=1e-12)
    write('summary',summary)
    write('paired',paired)
    write('folds',folds)
    write('leaves',leaves)


def package():
    dest=HOME/'Mo自测'
    (dest/'results').mkdir(parents=True,exist_ok=True)
    code=(V16/'Mo自测'/'main.py').read_text(encoding='utf-8-sig')
    head=code[code.index('import numpy'):code.index('        sign = np.sign(r3[swing])')]
    tail=code[code.index('        if normal.any():'):]
    code=('"""V17: V5 rules for events and a shrunk Transformer for ordinary windows."""\n'
          +head.replace('v16_model','v17_model')
          +'        y[swing] *= 1 + np.sign(r3[swing]) * weights["base"]\n'+tail)
    (dest/'main.py').write_text(code,encoding='utf-8',newline='\n')
    shutil.copyfile(OUT/'v17.npz',dest/'results'/'v17_model.npz')
    x=np.lib.stride_tricks.sliding_window_view(np.load(ORIGINAL.parent/'train_data.npy'),14)
    jump,swing,_,_=states(x)
    gain,base=np.load(ORIGINAL.parent/'results'/'stock.npy')
    last=x[:,-1]
    v5=last*(1+np.where(jump,gain,np.where(swing,np.sign(last/x[:,-4]-1)*base,0)))
    ref=np.where(jump|swing,v5,last+ALPHA*(predict_v14(x).ravel()-last))
    spec=importlib.util.spec_from_file_location('mo_v17',dest/'main.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cwd=os.getcwd()
    try:
        os.chdir(dest)
        for ids in (np.arange(0),np.arange(1),np.flatnonzero(jump|swing),np.arange(len(x)),
                    np.arange(len(x))[::-1],np.arange(19999)%len(x)):
            result=module.predict(test_x=x[ids])
            assert result.shape==(len(ids),1) and np.isfinite(result).all()
            np.testing.assert_allclose(result[:,0],ref[ids],atol=1e-6,rtol=0)
            print('Mo input',len(ids),'max diff',np.max(abs(result[:,0]-ref[ids]),initial=0))
    finally:
        os.chdir(cwd)


if __name__=='__main__':
    torch.set_num_threads(1)
    analyze()
    package()
