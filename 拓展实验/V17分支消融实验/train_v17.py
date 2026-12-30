"""V17 复训 V5 两个规则和 V16 普通窗口分支。固定 alpha，不再次搜索。"""
from pathlib import Path
import csv
import sys

import numpy as np
import torch

HOME = Path(__file__).resolve().parent
OUT = HOME/'results'
V16 = HOME.parent/'V16预测收缩实验'
sys.path.insert(0, str(HOME.parent/'V14普通窗口实验'))
from train import ORIGINAL, SEEDS, FOLDS, train_net, returns_tensor, select, states, fit, metrics

ALPHA = .9


def write(name, rows):
    with (OUT/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(sys.version.split()[0], np.__version__, torch.__version__)
    raw = np.load(ORIGINAL.parent/'train_data.npy',allow_pickle=False)
    windows = np.lib.stride_tricks.sliding_window_view(raw,15)[:-1]
    x,y = windows[:,:14],windows[:,14]
    assert x.shape==(1984,14)
    jump,swing,sign,_ = states(x)
    ordinary = ~(jump|swing)
    z = returns_tensor(x)
    target = torch.tensor((y/x[:,-1]-1).clip(-.1,.1)*100,dtype=torch.float32)
    scores,logs,epochs,params = [],[],[],[]
    for k,(i,j) in enumerate(FOLDS+[(len(x),len(x))],1):
        np.testing.assert_array_equal(np.lib.stride_tricks.sliding_window_view(raw[:i+14],15),windows[:i])
        rules = fit(x[:i],y[:i])
        weights = dict(gain=rules['gain'],base=rules['base'],alpha=ALPHA)
        params.append(dict(fold=k,train_n=i,**weights))
        split = int(.85*i)
        tr = select(ordinary,0,split,True)
        val = select(ordinary,split,i,False)
        refit = select(ordinary,0,i,True)
        assert tr.max()<val.min() and val.max()<i and refit.max()<i
        ps = []
        for seed in SEEDS:
            _,chosen,hist = train_net(z,target,seed,tr,16,val)
            logs.extend(dict(fold=k,seed=seed,**r) for r in hist)
            epochs.append(dict(fold=k,seed=seed,train_stop=i,inner_n=len(tr),val_n=len(val),
                               refit_n=len(refit),epoch=chosen))
            net,_,_ = train_net(z,target,seed,refit,chosen)
            if i==j:
                weights.update({str(seed)+'_'+name:t.detach().numpy() for name,t in net.state_dict().items()})
            else:
                with torch.no_grad():
                    ps.append(x[i:j,-1]*(1+net(z[i:j]).numpy().astype(float)/100))
        print('fold',k,'refit',len(refit),'epochs',[r['epoch'] for r in epochs[-3:]],flush=True)
        if i==j:
            break
        p = x[i:j,-1]
        v5 = p * (1+np.where(jump[i:j],rules['gain'],np.where(swing[i:j],sign[i:j]*rules['base'],0.)))
        pred = np.where(ordinary[i:j],p+ALPHA*(np.mean(ps,axis=0)-p),v5)
        scores.extend(pred)

    # 历史预测和全量权重仅在拟合结束后用于一致性检查。
    with np.load(V16/'results'/'v16.npz',allow_pickle=False) as prev:
        assert set(prev.files)-{'median','count'}==set(weights)
        for key in weights:
            np.testing.assert_array_equal(prev[key],weights[key])
    np.testing.assert_allclose([weights['gain'],weights['base']],np.load(ORIGINAL.parent/'results'/'stock.npy'),
                               rtol=0,atol=1e-12)
    with (V16/'results'/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(scores)==1584
    folds = np.repeat(np.arange(1,10),[j-i for i,j in FOLDS])
    for offset,(r,pred) in enumerate(zip(rows,scores)):
        n = offset+400
        group = 'jump' if jump[n] else 'swing' if swing[n] else 'ordinary'
        assert int(r['window'])==n and int(r['fold'])==folds[offset] and r['group']==group
        assert float(r['actual'])==y[n] and float(r['last'])==x[n,-1]
        assert pred==float(r['V16'] if ordinary[n] else r['V5'])
        r['V17']=pred
    np.savez(OUT/'v17.npz',**weights)
    write('predictions',rows)
    write('seeds',epochs)
    write('rules',params)
    write('loss',logs)
    print('V5/V16 branch check OK',np.bincount((jump[400:]+2*swing[400:]).astype(int)))
    print('pooled MAE, MAPE, RMSE',metrics(y[400:],np.asarray(scores)))


if __name__=='__main__':
    main()
