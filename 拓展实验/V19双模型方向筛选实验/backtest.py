"""用九折样本外权重重放平台推理，打包全量 V19。仅本地运行。"""
from pathlib import Path
import os, sys, csv, json, importlib.util
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'模型可解释性分析'))
import common as c
import numpy as np
MO = HERE/'Mo自测'
RES = HERE/'results'
RES.mkdir(exist_ok=True)
(MO/'results').mkdir(exist_ok=True)

def load(folder):
    spec=importlib.util.spec_from_file_location('model_'+folder.name,folder/'Mo自测'/'main.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def run(folder,x):
    old=os.getcwd()
    try:
        os.chdir(folder/'Mo自测')
        return load(folder).predict(x)
    finally:
        os.chdir(old)

def save(name,rows):
    with (RES/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def merge(src,pre,w):
    for k,v in src.items():
        if k.startswith(('17_','42_','91_')):
            w[pre+k]=v

def compare(q,ref,tol=1e-6):
    np.testing.assert_allclose(q,ref,atol=tol,rtol=0)
    return float(np.max(np.abs(q-ref)))

def test():
    general=ROOT/'V11复现与V13实验'
    special=ROOT/'V17分支消融实验'
    entry=load(HERE)
    x=c.X[c.WIN]
    p=x[:,-1]
    y=c.Y[c.WIN]
    v5,v16=c.OLD['V5'],c.OLD['V16']
    follow=(c.GROUP==1)&c.flags[c.WIN,0]
    agree=(c.GROUP==2)&((c.OLD['Transformer']-p)*(v16-p)>0)
    ref=np.where(agree|follow,v16,v5)
    pred=[];leaf=[]
    for k,(i,j) in enumerate(c.FOLDS,1):
        w=c.rules.fit(c.X[:i],c.Y[:i])
        w['alpha']=.9
        pars=c.load_np(f'weights_{k}')
        for prefix,tag in [('m3_','g_'),('m4_','s_')]:
            merge({s[len(prefix):]:v for s,v in pars.items() if s.startswith(prefix)},tag,w)
        q,l=entry.infer(c.X[i:j],w)
        pred.append(q[:,0]);leaf.append(l)
    q=np.concatenate(pred);l=np.concatenate(leaf)
    np.testing.assert_array_equal(l,np.select([c.GROUP==0,follow,c.GROUP==1,agree],[1,2,3,4],default=5))
    checks={'max_fold_price_diff':compare(q,ref),'leaf_counts':np.bincount(l)[1:].tolist()}
    assert checks['leaf_counts']==[15,197,183,852,337]
    pool={'LastPrice':p,'V5':v5,'V16':v16,'V19':q}
    scores=[];folds=[]
    for name,v in pool.items():
        vals=[]
        for f in range(1,10):
            s=c.FOLD==f
            a,b,d=c.metric(y[s],v[s])
            vals.append([a,b,d])
            folds.append(dict(model=name,fold=f,n=int(s.sum()),MAE=a,MAPE_pct=b,RMSE=d))
        for tag,values in [('八折等权',np.mean(vals[:8],0)),('滚动逐窗',c.metric(y[c.FOLD<9],v[c.FOLD<9])),('回放',vals[-1]),('合并',c.metric(y,v))]:
            scores.append(dict(model=name,stage=tag,MAE=values[0],MAPE_pct=values[1],RMSE=values[2]))
    save('summary',scores);save('folds',folds)
    save('predictions',[dict(window=idx,fold=c.FOLD[t],leaf=l[t],actual=y[t],general=c.OLD['Transformer'][t],
        **{k:v[t] for k,v in pool.items()}) for t,idx in enumerate(c.WIN)])
    leafrows=[]
    for j,tag in enumerate(['单日大涨','三日波动且前后同向','三日波动其余','普通且模型同向','普通其余'],1):
        s=l==j
        gain=np.abs(v5[s]-y[s])-np.abs(q[s]-y[s])
        leafrows.append(dict(leaf=j,name=tag,n=s.sum(),better=sum(gain>1e-10),worse=sum(gain< -1e-10),
            equal=sum(abs(gain)<=1e-10),V5_MAPE=c.metric(y[s],v5[s])[1],V19_MAPE=c.metric(y[s],q[s])[1],
            MAPE_drop_total=np.sum(100*gain/y[s])/len(y)))
    save('leaves',leafrows)
    sample=(np.random.default_rng(42).integers(len(y),size=(5000,80,1))+np.arange(20))%len(y)
    ids=sample.reshape(5000,-1)[:,:len(y)]
    pairs=[]
    for model in ['V5','V16']:
        gain=abs(y-pool[model])-abs(y-q)
        for tag,v in [('MAE',gain),('MAPE_pp',100*gain/y)]:
            low,high=np.percentile(v[ids].mean(1),[2.5,97.5])
            pairs.append(dict(reference=model,metric=tag,drop=v.mean(),lower=low,upper=high))
    save('paired',pairs)
    # 独立核验打包用的全量权重和全量规则，只用于给新输入推理。
    w=c.rules.fit(c.X,c.Y)
    with np.load(general/'Mo自测/results/v13_model.npz',allow_pickle=False) as g, np.load(special/'Mo自测/results/v17_model.npz',allow_pickle=False) as s:
        for key in list(w):np.testing.assert_allclose(w[key],g[key])
        for key in ['gain','base']:np.testing.assert_allclose(w[key],s[key])
        assert float(s['alpha'])==.9
        w['alpha']=s['alpha']
        merge(g,'g_',w);merge(s,'s_',w)
    np.savez_compressed(MO/'results/v19_model.npz',**w)
    full=c.X
    a,b=run(general,full)[:,0],run(special,full)[:,0]
    f=c.swing&c.flags[:,0]
    keep=c.normal&((a-c.P)*(b-c.P)>0)
    target=np.where(f,a,np.where(c.normal&~keep,c.P,b))
    ans=run(HERE,full)
    checks['max_full_diff']=compare(ans[:,0],target)
    checks['full_ordinary_agree']=int(keep.sum())
    checks['full_ordinary_total']=int(c.normal.sum())
    assert run(HERE,full[:0]).shape==(0,1)
    checks['single']=compare(run(HERE,full[3:4]),ans[3:4])
    checks['reverse']=compare(run(HERE,full[::-1].copy())[::-1],ans)
    ix=np.arange(19999)%len(full)
    large=run(HERE,full[ix])
    assert large.shape==(19999,1)
    checks['large']=compare(large,ans[ix])
    checks['MAPE_pct']=float(c.metric(y,q)[1])
    assert abs(checks['MAPE_pct']-1.99360611)<1e-7
    (RES/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print(checks,flush=True)

if __name__=='__main__':test()
