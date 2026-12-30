"""Transformer 的最后一个查询决定输出。沿积分路径定位 ReLU 切换点，再逐段做高斯积分。"""
from neural import *
import torch.nn.functional as f

def last(net,x,pre=False):
    # 单层后归一化编码器，可省去其余 12 个查询。键、值仍包含全部 13 次变化。
    layer=net.core
    m=layer.self_attn
    h=net.embed(x)+net.pos
    q,k,v=f.linear(h,m.in_proj_weight,m.in_proj_bias).reshape(-1,13,3,3,4).unbind(2)
    att=((q[:,-1:]*k).sum(-1)/2).softmax(1)
    val=m.out_proj((att[:,:,:,None]*v).sum(1).reshape(-1,12))
    mid=layer.norm1(h[:,-1]+val)
    before=layer.linear1(mid)
    if pre:return before
    return net.output(layer.norm2(mid+layer.linear2(f.relu(before)))).flatten()

def refine(net,x,grid,degree):
    # 取每个样本最后一行的 24 个前馈单元的过零点作为积分区间分界。
    with torch.no_grad():
        t=torch.linspace(0,1,grid+1,dtype=torch.float64)
        vals=torch.cat([last(net,s,True) for s in (x[:,None]*t[None,:,None,None]).reshape(-1,13,1).split(2048)])
        vals=vals.reshape(len(x),grid+1,-1)
        ids,a,neuron=torch.where((vals[:,1:]>0)!=(vals[:,:-1]>0))
        low=t[a];high=t[a+1]
        active=vals[ids,a,neuron]>0
        for _ in range(17):
            mid=(low+high)/2
            pos=last(net,x[ids]*mid[:,None,None],True)[torch.arange(len(ids)),neuron]>0
            low,high=torch.where(pos==active,mid,low),torch.where(pos==active,high,mid)
        ids=torch.cat([torch.arange(len(x)),ids,torch.arange(len(x))])
        nodes=torch.cat([torch.zeros(len(x)),(low+high)/2,torch.ones(len(x))])
        order=(ids*2+nodes).argsort()
        nodes,ids=nodes[order],ids[order]
        valid=(ids[:-1]==ids[1:])&(nodes[1:]>nodes[:-1])
        start=nodes[:-1][valid];width=nodes[1:][valid]-start
        idx=ids[:-1][valid]
        pts,ws=quad(degree)
        t=(start[:,None]+width[:,None]*pts.double()).flatten()
        weights=(width[:,None]*ws).flatten()
        idx=idx.repeat_interleave(degree)
    total=torch.zeros_like(x)
    for a in range(0,len(t),1024):
        b=slice(a,a+1024)
        u=(x[idx[b]]*t[b,None,None]).requires_grad_(True)
        grad=torch.autograd.grad(last(net,u).sum(),u)[0]
        total.index_add_(0,idx[b],grad*weights[b,None,None])
    return (total*x)[:,:,0].numpy()

def main():
    for k,(i,j) in enumerate(FOLDS,1):
        weights=load_np(f'weights_{k}');data=load_np(f'neural_{k}')
        x=A[i:j].double()
        store={}
        for h in [3,4]:
            m=KIND[h]
            result=[]
            for s,seed in enumerate(SEEDS):
                net=Net(m)
                net.load_state_dict({key:torch.from_numpy(weights[f'm{h}_{seed}_'+key]) for key in net.state_dict()})
                net.double().eval().requires_grad_(False)
                np.testing.assert_allclose(last(net,x).numpy(),data[m+'_y'][:,s],rtol=0,atol=3e-6)
                diff=last(net,x).numpy()-last(net,torch.zeros_like(x)).numpy()
                val=refine(net,x,48,8)
                for size in [160,512]:
                    ids=np.flatnonzero(abs(val.sum(1)-diff)>1e-6)
                    if len(ids):val[ids]=refine(net,x[ids],size,16)
                result.append(val)
            store[m+'_ig']=np.stack(result,axis=1)
            err=abs(store[m+'_ig'].sum(2)-data[m+'_y']+data[m+'_base'])
            print(k,m,'residual max, mean',float(err.max()),float(err.mean()),flush=True)
        np.savez_compressed(RAW/f'refined_{k}.npz',**store)

if __name__=='__main__':main()
