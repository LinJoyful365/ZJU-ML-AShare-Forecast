"""V16 复训普通窗口 Transformer，按八折 MAPE 选择预测收缩比例。"""
from pathlib import Path
import csv
import sys
import json
import numpy as np
import torch

HOME = Path(__file__).resolve().parent
OUT = HOME/'results'
V14 = HOME.parent/'V14普通窗口实验'
V15 = HOME.parent/'V15样本加权实验'
sys.path.insert(0, str(V14))
from train import ORIGINAL, SEEDS, FOLDS, train_net, returns_tensor, select, states, fit, branches, metrics


def write(name, rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def blend(baseline, expert, alpha):
    # 两个特殊分支在 V11 和 V14 中完全相同。
    if alpha==1:
        return expert.copy()
    return baseline+alpha*(expert-baseline)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(sys.version.split()[0], np.__version__, torch.__version__)
    raw = np.load(ORIGINAL.parent/'train_data.npy',allow_pickle=False)
    wins = np.lib.stride_tricks.sliding_window_view(raw,15)[:-1]
    x,y = wins[:,:14],wins[:,14]
    assert x.shape==(1984,14)
    jump,swing,_,_ = states(x)
    ordinary = ~(jump|swing)
    z = returns_tensor(x)
    target = torch.tensor((y/x[:,-1]-1).clip(-.1,.1)*100,dtype=torch.float32)
    logs,epochs = [],[]

    def run(k,i,j):
        split = int(.85*i)
        np.testing.assert_array_equal(np.lib.stride_tricks.sliding_window_view(raw[:i+14],15),wins[:i])
        rules = fit(x[:i],y[:i])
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
                rules.update({str(seed)+'_'+name:t.detach().numpy() for name,t in net.state_dict().items()})
            else:
                with torch.no_grad():
                    ps.append(x[i:j,-1]*(1+net(z[i:j]).numpy().astype(float)/100))
        print('fold',k,'refit',len(refit),'epochs',[r['epoch'] for r in epochs[-3:]],flush=True)
        if i==j:
            return rules
        _,_,_,base,mask = branches(x[i:j],rules)
        np.testing.assert_array_equal(mask,ordinary[i:j])
        return base,np.where(mask,np.mean(ps,axis=0),base)

    parts = [run(k,i,j) for k,(i,j) in enumerate(FOLDS[:8],1)]
    grid,folds = [],[]
    for t in range(11):
        alpha = t/10
        scores = []
        for k,((i,j),(b,e)) in enumerate(zip(FOLDS[:8],parts),1):
            a,m,r = metrics(y[i:j],blend(b,e,alpha))
            scores.append((a,m,r))
            folds.append(dict(alpha=alpha,fold=k,n=j-i,mae=a,mape_pct=m,rmse=r))
        a,m,r = np.mean(scores,axis=0)
        grid.append(dict(alpha=alpha,mae=a,mape_pct=m,rmse=r))
    key = lambda r:(r['mape_pct'],r['mae'],r['alpha'])
    chosen = min(grid[1:-1],key=key)
    best = min(grid,key=key)
    alpha = chosen['alpha']
    write('grid',grid)
    write('folds',folds)
    (OUT/'selected.json').write_text(json.dumps(dict(V16=chosen,including_controls=best),indent=2),encoding='utf-8')
    print('locked',chosen,'including controls',best,flush=True)
    parts.append(run(9,*FOLDS[8]))
    b,e = [np.concatenate(seq) for seq in zip(*parts)]
    p = blend(b,e,alpha)
    with (V15/'results'/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(p)==1584
    for name,expected in [('window',np.arange(400,1984)),('actual',y[400:]),('last',x[400:,-1]),
                          ('fold',np.repeat(np.arange(1,10),[j-i for i,j in FOLDS])),
                          ('V11',b),('V14',e)]:
        np.testing.assert_array_equal([float(r[name]) for r in rows],expected)
    np.testing.assert_array_equal(p[~ordinary[400:]],e[~ordinary[400:]])
    for r,pred in zip(rows,p):
        r['V16']=pred
    write('predictions',rows)
    print('replay MAE MAPE RMSE',metrics(y[1587:],p[-397:]),'pooled',metrics(y[400:],p))
    weights = run(10,len(x),len(x))
    with np.load(V14/'results'/'v14.npz',allow_pickle=False) as prior:
        assert set(prior.files)==set(weights)
        for name in prior.files:
            np.testing.assert_array_equal(prior[name],weights[name])
    np.savez(OUT/'v16.npz',alpha=alpha,**weights)
    write('seeds',epochs)
    write('loss',logs)
    print('V14 predictions and all full-data weights matched exactly')


if __name__=='__main__':
    main()
