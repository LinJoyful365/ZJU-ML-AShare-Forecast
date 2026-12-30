"""V15 只调整训练时的样本权重。用八折等权 MAPE 选参，锁定后再做回放及全量拟合。"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
V14 = HERE.parent / 'V14普通窗口实验'
sys.path.insert(0, str(V14))
from train import Net, returns_tensor, SEEDS, FOLDS, ORIGINAL, states, fit, branches, metrics

GRID = [(0.2,0.5), (0.2,0.25), (0.2,0.75), (0.05,0.5), (0.5,0.5)]


def write(name, rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def weighted_loss(errors, weights):
    return (errors * weights).sum() / weights.sum()


def train_net(data, target, weights, seed, n, epochs, val_end=None):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    loss_fn = nn.SmoothL1Loss(beta=.5,reduction='none')
    best, chosen, hist = np.inf, 0, []
    for epoch in range(1,epochs+1):
        net.train()
        for idx in torch.randperm(n).split(256):
            opt.zero_grad()
            err = loss_fn(net(data[idx]), target[idx])
            loss = weighted_loss(err,weights[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        if val_end is not None:
            with torch.no_grad():
                tr = weighted_loss(loss_fn(net(data[:n]),target[:n]), weights[:n]).item()
                # 与 V13 和 V14 一样，早停使用全类型、不加权的验证损失。
                val = loss_fn(net(data[n:val_end]),target[n:val_end]).mean().item()
            hist.append(dict(epoch=epoch,train_loss=tr,val_loss=val))
            if val < best:
                best, chosen = val, epoch
            if epoch-chosen>=4:
                break
    return net,chosen,hist


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print('Python',sys.version.split()[0],'NumPy',np.__version__,'PyTorch',torch.__version__)
    raw = np.load(ORIGINAL.parent/'train_data.npy',allow_pickle=False)
    windows = np.lib.stride_tricks.sliding_window_view(raw,15)[:-1]
    x,y = windows[:,:14],windows[:,14]
    assert x.shape==(1984,14)
    data = returns_tensor(x)
    target = torch.tensor((y/x[:,-1]-1).clip(-.1,.1)*100,dtype=torch.float32)
    jump,swing,_,_ = states(x)
    ordinary = ~(jump|swing)
    groups = np.select([jump,swing],['jump','swing'],default='ordinary')
    logs,epochs,folds,grid = [],[],[],[]
    candidates = {}

    def run_fold(k,i,j,pair):
        a,b = pair
        export = i==j
        split = int(.85*i)
        np.testing.assert_array_equal(np.lib.stride_tricks.sliding_window_view(raw[:i+14],15),windows[:i])
        rules = fit(x[:i],y[:i])
        weights = torch.tensor(np.select([jump[:i],swing[:i]],[a,b],default=1.),dtype=torch.float32)
        assert len(weights)==i and 0<split<i and (weights>0).all()
        pred = []
        for seed in SEEDS:
            _,chosen,hist = train_net(data,target,weights,seed,split,16,i)
            assert chosen==min(hist,key=lambda r:r['val_loss'])['epoch']
            tag = dict(jump=a,swing=b,fold=k,seed=seed)
            epochs.append(dict(**tag,n_train=i,inner_split=split,epoch=chosen))
            logs.extend(dict(**tag,**r) for r in hist)
            net,_,_ = train_net(data,target,weights,seed,i,chosen)
            if export:
                rules.update({str(seed)+'_'+key:t.detach().numpy() for key,t in net.state_dict().items()})
            else:
                with torch.no_grad():
                    pred.append(x[i:j,-1]*(1+net(data[i:j]).numpy().astype(float)/100))
        if export:
            np.savez(OUT/'v15.npz',**rules)
            return
        _,_,_,v11,mask = branches(x[i:j],rules)
        np.testing.assert_array_equal(mask,ordinary[i:j])
        p = np.where(mask,np.mean(pred,axis=0),v11)
        mae,mape,rmse = metrics(y[i:j],p)
        folds.append(dict(jump=a,swing=b,fold=k,n=j-i,mae=mae,mape_pct=mape,rmse=rmse))
        return p

    for pair in GRID:
        predictions = [run_fold(k,i,j,pair) for k,(i,j) in enumerate(FOLDS[:8],1)]
        candidates[pair] = np.concatenate(predictions)
        row = dict(jump=pair[0],swing=pair[1],ordinary=1.,
                   **{key:np.mean([r[key] for r in folds[-8:]]) for key in ('mae','mape_pct','rmse')})
        grid.append(row)
        write('grid',grid)
        print('rolling',pair,'MAPE',row['mape_pct'],'MAE',row['mae'],flush=True)

    chosen = min(grid,key=lambda r:(r['mape_pct'],r['mae']))
    best = chosen['jump'],chosen['swing']
    (OUT/'selected.json').write_text(json.dumps(chosen,indent=2),encoding='utf-8')
    print('locked',best,flush=True)
    replay = run_fold(9,*FOLDS[8],best)
    p = np.concatenate([candidates[best],replay])
    run_fold(10,len(x),len(x),best)
    write('folds',folds)
    write('seeds',epochs)
    write('loss',logs)
    with (V14/'results'/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        base = list(csv.DictReader(f))
    assert len(base)==len(p)==1584
    rows = []
    for offset,r in enumerate(base):
        n = offset+400
        assert int(r['window'])==n and r['group']==groups[n] and float(r['actual'])==y[n]
        if not ordinary[n]:
            assert p[offset]==float(r['V13'])==float(r['V14'])
        rows.append(dict(**{key:r[key] for key in ('window','fold','group','actual','last','V5','V11','V13','V14')},
                         V15=p[offset]))
    write('predictions',rows)
    print('replay',metrics(y[1587:],replay),'all',metrics(y[400:],p))
    print('export epochs',[r['epoch'] for r in epochs[-3:]],'groups',jump.sum(),swing.sum(),ordinary.sum())


if __name__=='__main__':
    main()
