"""计算配对差值，将 V16 打包到本地 Mo自测 目录并验证推理。"""
import csv
import os
import importlib.util
import shutil
import torch
import numpy as np
from train_v16 import V14, HOME, OUT, ORIGINAL, write, metrics, blend
from train import predict as predict_v14
from models import predict as predict_rules
from run import bootstrap


def analyze():
    with (OUT/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    def col(key):
        return np.array([float(r[key]) for r in rows])
    y,k,p=col('actual'),col('fold'),col('V16')
    tables,paired=[],[]
    for phase,mask in [('rolling',k<=8),('replay',k==9),('all',k>0)]:
        for name in ('V5','V11','V13','V14','V15','V16'):
            q=col(name)
            if phase=='rolling':
                a,m,r=np.mean([metrics(y[k==i],q[k==i]) for i in range(1,9)],axis=0)
            else:
                a,m,r=metrics(y[mask],q[mask])
            tables.append(dict(phase=phase,model=name,n=mask.sum(),weight='fold' if phase=='rolling' else 'window',
                               mae=a,mape_pct=m,rmse=r))
            if name in ('V14','V15','V11'):
                d=abs(y-p)-abs(y-q)
                for metric,v in [('mae',d),('mape_pp',d*100/y)]:
                    lo,hi=bootstrap(v[mask])
                    paired.append(dict(phase=phase,baseline=name,metric=metric,pooled_mean=v[mask].mean(),
                                       low=lo,high=hi,better=(v[mask]<0).sum(),tied=(v[mask]==0).sum(),
                                       worse=(v[mask]>0).sum(),
                                       better_folds=sum(v[k==i].mean()<0 for i in np.unique(k[mask]))))
    write('summary',tables)
    write('paired',paired)


def package():
    dest=HOME/'Mo自测'
    (dest/'results').mkdir(parents=True,exist_ok=True)
    code=(V14/'Mo自测'/'main.py').read_text(encoding='utf-8-sig')
    assert code.count('1 + out / 300.')==1 and 'v14_model.npz' in code
    code=code.replace('V14:', 'V16 with prediction shrinkage:').replace('v14_model','v16_model')
    code=code.replace('1 + out / 300.', '1 + float(weights["alpha"]) * out / 300.')
    (dest/'main.py').write_text(code,encoding='utf-8',newline='\n')
    shutil.copyfile(OUT/'v16.npz',dest/'results'/'v16_model.npz')
    with np.load(OUT/'v16.npz',allow_pickle=False) as data:
        alpha=float(data['alpha'])
    assert 0<alpha<1
    x=np.lib.stride_tricks.sliding_window_view(np.load(ORIGINAL.parent/'train_data.npy'),14)
    ref=blend(predict_rules(x,'V11'),predict_v14(x),alpha)
    spec=importlib.util.spec_from_file_location('mo_v16',dest/'main.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cwd=os.getcwd()
    try:
        os.chdir(dest)
        for ids in (np.arange(0),np.arange(1),np.arange(len(x)),np.arange(len(x))[::-1],np.arange(19999)%len(x)):
            result=module.predict(test_x=x[ids])
            assert result.shape==(len(ids),1) and np.isfinite(result).all()
            np.testing.assert_allclose(result,ref[ids],atol=1e-6,rtol=0)
            print('Mo input',len(ids),'max diff',np.max(abs(result-ref[ids]),initial=0))
    finally:
        os.chdir(cwd)


if __name__=='__main__':
    torch.set_num_threads(1)
    analyze()
    package()
