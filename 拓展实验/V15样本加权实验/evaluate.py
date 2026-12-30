"""汇总相同窗口的误差，生成 Mo 入口并核对与本地模型的一致性。"""
import csv
import json
import os
import shutil
import numpy as np
import torch
from train_v15 import HERE, OUT, V14, ORIGINAL, SEEDS, Net, returns_tensor, weighted_loss, metrics, write
from models import branches
from run import bootstrap


def analyze():
    with (OUT/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    def col(name,dtype=float):
        return np.array([row[name] for row in rows],dtype=dtype)
    y,k,normal=col('actual'),col('fold',int),col('group',str)=='ordinary'
    p=col('V15')
    np.testing.assert_array_equal(col('window',int),np.arange(400,1984))
    assert np.isfinite(p).all() and (p>0).all()
    summary,paired=[],[]
    for phase,mask in [('rolling',k<=8),('replay',k==9),('all',k>0)]:
        for model in ['V5','V11','V13','V14','V15']:
            q=col(model)
            vals=metrics(y[mask],q[mask])
            if phase=='rolling':
                vals=np.mean([metrics(y[k==i],q[k==i]) for i in range(1,9)],axis=0)
                if model=='V15':
                    selected=json.loads((OUT/'selected.json').read_text())
                    np.testing.assert_allclose(vals,[selected[key] for key in ('mae','mape_pct','rmse')],atol=1e-12,rtol=0)
            summary.append(dict(phase=phase,model=model,n=mask.sum(),weight='fold' if phase=='rolling' else 'window',
                                mae=vals[0],mape_pct=vals[1],rmse=vals[2]))
            print(phase,model,vals)
            if model in ('V13','V14'):
                d=abs(y-p)-abs(y-q)
                np.testing.assert_array_equal(p[~normal],q[~normal])
                for metric,v in [('mae',d),('mape_pp',d*100/y)]:
                    lo,hi=bootstrap(v[mask])
                    paired.append(dict(phase=phase,baseline=model,metric=metric,pooled_mean=v[mask].mean(),
                                       low=lo,high=hi,better=(v[mask]<0).sum(),tied=(v[mask]==0).sum(),
                                       worse=(v[mask]>0).sum(),
                                       better_folds=sum(v[k==i].mean()<0 for i in np.unique(k[mask]))))
    write('summary',summary)
    write('paired',paired)


def package():
    dest=HERE/'Mo自测'
    (dest/'results').mkdir(parents=True,exist_ok=True)
    source=(V14/'Mo自测'/'main.py').read_text(encoding='utf-8-sig')
    assert 'v14_model.npz' in source
    code='"""V15 weighted training, three Transformer seeds and two rule branches."""\n'+source[source.index('import numpy'):]
    (dest/'main.py').write_text(code.replace('v14_model.npz','v15_model.npz'),encoding='utf-8',newline='\n')
    shutil.copyfile(OUT/'v15.npz',dest/'results'/'v15_model.npz')
    raw=np.load(ORIGINAL.parent/'train_data.npy')
    x=np.lib.stride_tricks.sliding_window_view(raw,14)
    with np.load(OUT/'v15.npz',allow_pickle=False) as w,torch.no_grad():
        _,_,_,p,mask=branches(x,w)
        preds=[]
        for seed in SEEDS:
            net=Net()
            net.load_state_dict({key:torch.from_numpy(w[str(seed)+'_'+key]) for key in net.state_dict()})
            preds.append(net.eval()(returns_tensor(x[mask])).numpy().astype(float))
        p[mask]*=1+np.mean(preds,axis=0)/100
    import importlib.util
    spec=importlib.util.spec_from_file_location('mo_v15',dest/'main.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cwd=os.getcwd()
    try:
        os.chdir(dest)
        for ids in (np.arange(0),np.arange(1),np.arange(len(x)),np.arange(len(x))[::-1],np.arange(19999)%len(x)):
            result=module.predict(test_x=x[ids])
            assert result.shape==(len(ids),1) and np.isfinite(result).all()
            np.testing.assert_allclose(result[:,0],p[ids],atol=1e-6,rtol=0)
            print('Mo input',len(ids),'max diff',np.max(abs(result[:,0]-p[ids]),initial=0))
    finally:
        os.chdir(cwd)


if __name__=='__main__':
    torch.set_num_threads(1)
    v=torch.tensor([1.,2.,3.],requires_grad=True)
    w=torch.tensor([.2,.5,1.])
    torch.testing.assert_close(weighted_loss(v,torch.ones_like(w)),v.mean())
    loss=weighted_loss(v,w)
    loss.backward()
    torch.testing.assert_close(v.grad,w/w.sum())
    analyze()
    package()
