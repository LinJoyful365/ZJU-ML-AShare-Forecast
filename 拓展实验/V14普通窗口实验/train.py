"""V14 配对实验。按时间先划分，再筛选训练样本或选轮样本。"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HOME = Path(__file__).resolve().parent
PREV = HOME.parent / "V11复现与V13实验"
sys.path.insert(0, str(PREV))
from models import ORIGINAL, SEEDS, states, fit, branches, inputs, load_transformers
from run import FOLDS, aligned, metrics

OUT = HOME / "results"
# 标记依次表示是否限制训练样本、选轮样本为普通窗口。
MODES = {"V13": (False, False), "V14": (True, False),
         "valid_only": (False, True), "both": (True, True)}


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(1, 12)
        self.pos = nn.Parameter(torch.randn(1, 13, 12) * .05)
        self.core = nn.TransformerEncoderLayer(12, 3, 24, dropout=.1, batch_first=True)
        self.output = nn.Linear(12, 1)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        h = self.core(self.embed(x) + self.pos)[:, -1]
        return self.output(h).flatten()


def returns_tensor(x):
    r = np.diff(x, axis=1) / x[:, :-1]
    return torch.tensor(100 * r.clip(-.1, .1), dtype=torch.float32).unsqueeze(-1)


def select(ordinary, start, stop, restrict):
    indices = np.arange(start, stop)
    if restrict:
        indices = indices[ordinary[indices]]
    assert len(indices) and np.all((indices >= start) & (indices < stop))
    return torch.from_numpy(indices)


def train_net(data, target, seed, ids, epochs, val=None):
    torch.manual_seed(seed)
    net = Net()
    loss_fn = nn.SmoothL1Loss(beta=.5)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    best, chosen, history = np.inf, 0, []
    for epoch in range(1, epochs+1):
        net.train()
        for batch in torch.randperm(len(ids)).split(256):
            idx = ids[batch]
            opt.zero_grad()
            loss = loss_fn(net(data[idx]), target[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        net.eval()
        if val is not None:
            with torch.no_grad():
                tr = loss_fn(net(data[ids]), target[ids]).item()
                score = loss_fn(net(data[val]), target[val]).item()
            history.append(dict(epoch=epoch, train_loss=tr, val_loss=score))
            if score < best:
                best, chosen = score, epoch
            if epoch - chosen >= 4:
                break
    return net, chosen, history


def predict(test_x):
    """用于新输入。V14 的两个规则分支以及三套 Transformer 均从本目录权重加载。"""
    x = inputs(test_x)
    path = OUT / 'v14.npz'
    with np.load(path, allow_pickle=False) as weights:
        _, _, _, pred, normal = branches(x, weights)
    if normal.any():
        z = returns_tensor(x[normal])
        models = load_transformers(path)
        with torch.no_grad():
            scores = []
            for model in models:
                batches = [model.output(model.core(model.embed(b)+model.pos)[:, -1]).flatten()
                           for b in z.split(512)]
                scores.append(torch.cat(batches).numpy().astype(float))
        pred[normal] *= 1 + np.mean(scores, axis=0)/100
    return pred.reshape(-1, 1)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    series = np.load(ORIGINAL.parent / 'train_data.npy', allow_pickle=False)
    windows = np.lib.stride_tricks.sliding_window_view(series, 15)[:-1]
    X, Y = windows[:, :14], windows[:, 14]
    assert X.shape == (1984, 14)
    data = returns_tensor(X)
    target = torch.tensor((Y/X[:, -1]-1).clip(-.1, .1)*100, dtype=torch.float32)
    jump, swing, _, _ = states(X)
    ordinary = ~(jump | swing)
    folds = np.repeat(np.arange(1,10),[j-i for i,j in FOLDS])
    old = aligned(PREV/'retrained'/'neural.csv', Y[400:], folds)
    forecast, logs, seeds, sizes = [], [], [], []
    print('Python',sys.version.split()[0],'NumPy', np.__version__,'PyTorch',torch.__version__)
    # 最后一轮仅拟合供未来调用的权重。先完成全部九段的样本外预测。
    for k,(i,j) in enumerate(FOLDS+[(len(X),len(X))], 1):
        export = i == j
        split = int(.85*i)
        rules = fit(X[:i],Y[:i])
        v5, _, _, v11, normal = branches(X[i:j], rules)
        np.testing.assert_array_equal(normal, ordinary[i:j])
        preds = dict(V5=v5,V11=v11)
        weights = dict(rules)
        for mode,(train_filter,valid_filter) in MODES.items():
            if export and mode != 'V14':
                continue
            train = select(ordinary,0,split,train_filter)
            val = select(ordinary,split,i,valid_filter)
            refit = select(ordinary,0,i,train_filter)
            assert train.max() < val.min() and val.max() < i and refit.max() < i
            sizes.append(dict(fold=k,mode=mode,split=split,train_stop=i,test_stop=j,
                              inner_train=len(train),inner_val=len(val),refit=len(refit),
                              ordinary_test=int(normal.sum())))
            forecasts = []
            for seed in SEEDS:
                _, chosen, hist = train_net(data,target,seed,train,16,val)
                logs.extend(dict(fold=k,mode=mode,seed=seed,**r) for r in hist)
                net, _, _ = train_net(data,target,seed,refit,chosen)
                entry = dict(fold=k,mode=mode,seed=seed,epoch=chosen,ordinary_mae='',ordinary_mape_pct='')
                if export:
                    weights.update({str(seed)+'_'+a:b.detach().numpy() for a,b in net.state_dict().items()})
                else:
                    with torch.no_grad():
                        p = X[i:j,-1] * (1+net(data[i:j]).numpy().astype(float)/100)
                    forecasts.append(p)
                    entry['ordinary_mae'],entry['ordinary_mape_pct'],_ = metrics(Y[i:j][normal],p[normal])
                seeds.append(entry)
            if export:
                np.savez(OUT/'v14.npz',**weights)
                continue
            tr = np.mean(forecasts,axis=0)
            if mode == 'V13':
                np.testing.assert_allclose(tr,old['Transformer'][i-400:j-400],atol=1e-6,rtol=0)
            preds[mode] = np.where(normal,tr,v11)
        if not export:
            for a in range(i,j):
                group = 'jump' if jump[a] else 'swing' if swing[a] else 'ordinary'
                forecast.append(dict(window=a,fold=k,group=group,actual=Y[a],last=X[a,-1],
                                     **{name:p[a-i] for name,p in preds.items()}))
        print('fold',k,'train prefix',i,'ordinary',int(ordinary[:i].sum()),'test',j-i,flush=True)
    write('predictions',forecast)
    write('sizes',sizes)
    write('seeds',seeds)
    write('loss',logs)


if __name__ == '__main__':
    main()
