"""复用原先的种子和选轮结果，分折重建神经网络，保存注意力、IG 和单日遮挡。"""
from common import *
import torch
from torch import nn
from functools import lru_cache

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
A=torch.tensor(R.clip(-.1,.1)*100,dtype=torch.float32).unsqueeze(-1)
B=torch.tensor(Z.clip(-.1,.1)*100,dtype=torch.float32)
epochs={(int(r['fold']),r['model'],int(r['seed'])):int(r['best_epoch']) for r in read(SRC/'seeds.csv')}
epochs.update({(int(r['fold']),KIND[-1],int(r['seed'])):int(r['epoch']) for r in read(ROOT/'V14普通窗口实验'/'results'/'seeds.csv') if r['mode']=='V14' and int(r['fold'])<10})
assert len(epochs)==135

class Causal(nn.Module):
    def __init__(self,channels,dilation):
        super().__init__()
        self.layer=nn.Sequential(nn.ConstantPad1d((2*dilation,0),0.),nn.Conv1d(channels,12,3,dilation=dilation),nn.GELU())
    def forward(self,x):return self.layer(x)

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind in ('LSTM','GRU'): self.core=getattr(nn,kind)(1,12,batch_first=True)
        elif kind=='TCN': self.core=nn.Sequential(Causal(1,1),Causal(12,2),Causal(12,4))
        else:
            self.embed=nn.Linear(1,12)
            self.pos=nn.Parameter(torch.randn(1,13,12)*.05)
            self.core=nn.TransformerEncoderLayer(12,3,24,dropout=.1,batch_first=True)
        self.output=nn.Linear(12,1)
        nn.init.zeros_(self.output.bias)
    def forward(self,x):
        if self.kind=='TCN': h=self.core(x.transpose(1,2))[:,:,-1]
        elif self.kind in ('LSTM','GRU'):h=self.core(x)[0][:,-1]
        else:h=self.core(self.embed(x)+self.pos)[:,-1]
        return self.output(h).flatten()

def fit_net(kind,seed,n,stop):
    torch.manual_seed(seed)
    model=Net(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    loss=nn.SmoothL1Loss(beta=.5)
    ids=torch.from_numpy(np.flatnonzero(normal[:stop])) if kind==KIND[-1] else torch.arange(stop)
    for epoch in range(n):
        model.train()
        for b in torch.randperm(len(ids)).split(256):
            t=ids[b];opt.zero_grad()
            loss(model(A[t]),B[t]).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
    return model.requires_grad_(False)

@lru_cache(None)
def quad(n):
    from numpy.polynomial.legendre import leggauss
    a,w=leggauss(n)
    return torch.tensor((a+1)/2,dtype=torch.float32),torch.tensor(w/2,dtype=torch.float64)

def integral(net,x,n):
    a,w=quad(n)
    out=[]
    for batch in x.split(max(1,1536//n)):
        q=(batch[:,None,:,:]*a[None,:,None,None]).reshape(-1,13,1).requires_grad_(True)
        grad=torch.autograd.grad(net(q).sum(),q)[0].reshape(len(batch),n,13)
        out.append((grad*w[None,:,None]).sum(1)*batch[:,:,0])
    return torch.cat(out).numpy()

def explain(net,x):
    with torch.no_grad():
        p=net(x).numpy().astype(float)
        zero=net(torch.zeros_like(x)).numpy().astype(float)
        masks=x[:,None,:,:]*(1-torch.eye(13)[None,:,:,None])
        muted=torch.cat([net(z) for z in masks.flatten(0,1).split(512)]).numpy().reshape(-1,13)
        att=None
        if net.kind in KIND[3:]:
            h=net.embed(x)+net.pos
            block=net.core
            a,att=block.self_attn(h,h,h,need_weights=True,average_attn_weights=False)
            v=block.norm1(a+h)
            h2=block.norm2(v+block.linear2(block.activation(block.linear1(v))))
            np.testing.assert_allclose(net.output(h2[:,-1]).flatten().numpy(),p,atol=1e-5,rtol=0)
            att=att.numpy()
            np.testing.assert_allclose(att.sum(-1),1.,atol=1e-6)
    ig=integral(net,x,40)
    for n in [128,384]:
        redo=np.flatnonzero(abs(ig.sum(1)-(p-zero))>0.0002)
        if not len(redo):break
        ig[redo]=integral(net,x[redo],n)
    return p,zero,p[:,None]-muted,ig,att

def main():
    for k,(i,j) in enumerate(FOLDS,1):
        path=RAW/f'neural_{k}.npz'
        archive=RAW/f'weights_{k}.npz'
        if '--resume' in sys.argv and path.exists() and archive.exists():continue
        d={};weights={}
        for h,kind in enumerate(KIND):
            data=[]
            for seed in SEEDS:
                net=fit_net(kind,seed,epochs[k,kind,seed],i)
                weights.update({f'm{h}_{seed}_'+key:v.detach().numpy() for key,v in net.state_dict().items()})
                data.append(explain(net,A[i:j]))
            for key,values in zip(['y','base','occ','ig','att'],zip(*data)):
                if values[0] is not None:d[f'{kind}_{key}']=np.stack(values,axis=1)
            diff=d[kind+'_ig'].sum(-1)-d[kind+'_y']+d[kind+'_base']
            price=P[i:j]*(1+d[kind+'_y'].mean(1)/100)
            source=OLD[kind if kind!=KIND[-1] else 'V14'][i-400:j-400]
            sel=normal[i:j] if kind==KIND[-1] else np.ones(j-i,dtype=bool)
            print(k,kind,'max price deviation',float(abs(price-source)[sel].max()),'max IG residual',float(abs(diff).max()),flush=True)
        np.savez_compressed(archive,**weights)
        np.savez_compressed(path,**d)
    print('finished',torch.__version__)

if __name__=='__main__':main()
