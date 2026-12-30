"""V5 参数扫描与按时间选参。参数为百分数，收益和内部计算用小数。"""
import csv
import itertools
import json
from pathlib import Path
from typing import NamedTuple
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SRC=ROOT.parent.parent
EDGES=list(range(400,1587,150))+[1587,1984]
FOLDS=list(zip(EDGES,EDGES[1:]))
N=8

class Params(NamedTuple):
    jump:float=9
    cap:float=6
    prior:float=3.5
    strength:float=10
    lag:int=3
    swing:float=5
    shrink:float=150

BASE=Params()
LABELS=dict(jump='单日大涨阈值',cap='次日收益截断幅度',prior='大涨先验收益率',strength='大涨伪样本数',
            lag='累计收益周期',swing='累计波动阈值',shrink='反转伪样本数',gain='固定大涨延续系数',reversal='固定反转系数')
GRIDS=dict(jump=np.arange(50,111)/10,cap=np.arange(2,25)/2,prior=np.arange(49)/4,
           strength=[0,1,2]+list(range(5,101,5))+[150,200,300,500,750,1000],lag=list(range(1,14)),
           swing=np.arange(4,49)/4,shrink=list(range(0,1001,25)),
           gain=np.arange(-4,41)/4,reversal=np.arange(-20,21)/20)
# 联合扫描采用较粗网格，预先列出。包括 V5 本身。不根据回放调参。
JOINT=([7,8,8.5,9,9.5,9.8,9.9,10,10.5],[2,4,6,8,10],[0,1.5,2.5,3.5,4.5,5.5,6.5,7.5],
       [0,5,10,30,100],[1,2,3,4,5,7,10,13],list(range(2,11)),[0,30,75,150,300,600])
YKEY=['mae','mape_pct','rmse']

def save(name, rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def load():
    raw=np.load(SRC/'train_data.npy',allow_pickle=False)
    w=np.lib.stride_tricks.sliding_window_view(raw,15)[:-1]
    assert w.shape==(1984,15) and np.isfinite(w).all() and np.min(w)>0
    x,y=w[:,:14],w[:,14]
    for i,j in FOLDS:
        np.testing.assert_array_equal(np.lib.stride_tricks.sliding_window_view(raw[:i+14],15),w[:i])
    return x,y

X,Y=load()
P=X[:,-1]
R1=(P-X[:,-2])/X[:,-2]
RET={k:P/X[:,-k-1]-1 for k in range(1,14)}
Z=Y/P-1

def masks(c):
    jump=R1>c.jump/100
    r=RET[c.lag]
    return jump,(~jump)&(abs(r)>c.swing/100),np.sign(r)

def coefficients(c,i,ms=None):
    j,s,sign=masks(c) if ms is None else ms
    h=Z[:i][j[:i]]
    t=(sign[:i]*Z[:i])[s[:i]]
    g=(np.clip(h,-c.cap/100,c.cap/100).sum()+c.strength*(c.prior/100))/(len(h)+c.strength) if len(h)+c.strength else 0.
    b=np.median(t)*len(t)/(len(t)+c.shrink) if len(t) else 0.
    return g,b,len(h),len(t)

def score(y,p):
    d=abs(y-p)
    return np.array([d.mean(),100*(d/y).mean(),np.sqrt(np.mean(d**2))])

def test(c,k,override=None,ms=None):
    i,j=FOLDS[k]
    jump,swing,sign=ms if ms is not None else masks(c)
    g,b,n1,n2=coefficients(c,i,(jump,swing,sign))
    if override is not None:
        name,val=override
        if name=='gain': g=val/100
        else: b=val/100
    a=jump[i:j]; d=swing[i:j]
    p=P[i:j]*(1+np.where(a,g,np.where(d,sign[i:j]*b,0.)))
    return p,score(Y[i:j],p),dict(gain_pct=100*g,reversal_pct=100*b,n_jump=n1,n_swing=n2,
                                  test_jump=int(a.sum()),test_swing=int(d.sum()))

def evaluate(c,override=None):
    ms=masks(c)
    return list(zip(*(test(c,k,override,ms) for k in range(9))))

def closest(values,scores,origin):
    # 如有等分，取最接近原值的点。固定系数扫描没有唯一的逐折基准系数。
    low=np.min(scores)
    return min(np.flatnonzero(scores<=low+1e-12),key=lambda a:abs(values[a]-origin))

def fields(a,prefix):
    return {prefix+key:val for key,val in zip(YKEY,a)}

def verify():
    pred,s,info=evaluate(BASE)
    with (SRC/'本地实验'/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    for key,v in [('window',np.arange(400,len(P))),('actual',Y[400:]),('V5',np.concatenate(pred))]:
        np.testing.assert_allclose([float(r[key]) for r in rows],v,atol=1e-12,rtol=0)
    full=coefficients(BASE,len(P))
    np.testing.assert_allclose(full[:2],np.load(SRC/'results'/'stock.npy'),atol=1e-14,rtol=0)
    save('baseline',[dict(fold=k+1,train_n=i,n=j-i,**info[k],**fields(s[k],'')) for k,(i,j) in enumerate(FOLDS)])
    print('V5 matched all 1584 windows. Full model',full)
    return np.array(s)

def scan(base):
    rows,details,summary=[],[],[]
    candidates=[]
    for name,values in GRIDS.items():
        scores=[]
        direct=name not in BASE._fields
        center=0 if direct else getattr(BASE,name)
        for v in values:
            v=int(v) if name=='lag' else float(v)
            c=BASE if direct else BASE._replace(**{name:v})
            if not direct and c!=BASE: candidates.append(c)
            _,s,info=evaluate(c,(name,v) if direct else None)
            a=np.array(s)
            scores.append(a)
            for f in range(9):
                details.append(dict(key=name,value=v,fold=f+1,**info[f],**fields(a[f],'')))
            rows.append(dict(key=name,label=LABELS[name],value=v,base='' if direct else center,
                    **fields(a[:N].mean(0),'rolling_'),**fields(a[N],'replay_'),
                    **fields(np.delete(a[:N],2,axis=0).mean(0),'without3_'),
                    jump_hits=sum(j['test_jump'] for j in info[:N]),swing_hits=sum(j['test_swing'] for j in info[:N]),
                    replay_jump=info[N]['test_jump'],replay_swing=info[N]['test_swing']))
        scores=np.stack(scores)
        means=scores[:,:N].mean(1)
        lite=np.delete(scores[:,:N],2,axis=1).mean(1)
        if not direct:np.testing.assert_allclose(scores[list(values).index(center)],base,atol=1e-14,rtol=0)
        for col in (1,0):
            best=closest(values,means[:,col],center)
            robust=closest(values,lite[:,col],center)
            bests=[values[closest(values,np.delete(scores[:,:N,col],f,axis=1).mean(1),center)] for f in range(N)]
            summary.append(dict(key=name,label=LABELS[name],metric=YKEY[col],base='' if direct else center,
                       best=values[best],rolling=means[best,col],rolling_drop=base[:N,col].mean()-means[best,col],
                       replay=scores[best,N,col],replay_drop=base[N,col]-scores[best,N,col],
                       winning_folds=int((scores[best,:N,col]<base[:N,col]-1e-12).sum()),
                       losing_folds=int((scores[best,:N,col]>base[:N,col]+1e-12).sum()),
                       without3_best=values[robust],without3_drop=np.delete(base[:N,col],2).mean()-lite[robust,col],
                       without3_drop_at_original_best=np.delete(base[:N,col],2).mean()-lite[best,col],
                       min_leave_one_best=min(bests),max_leave_one_best=max(bests)))
    save('curves',rows);save('sweep_by_fold',details);save('best_single',summary)
    return [BASE]+candidates

def distance(c):
    return (sum(a!=b for a,b in zip(c,BASE)),sum(abs(a-b)/b for a,b in zip(c,BASE)),c)

def choose(options,indices):
    if not len(indices):return BASE
    mean=options[:,indices].mean(1)
    ids=np.flatnonzero(mean[:,1]<=mean[:,1].min()+1e-12)
    ids=ids[mean[ids,0]<=mean[ids,0].min()+1e-12]
    return ids

def joint_grid():
    # 大涨阈值固定时，两类修正落在互斥窗口。以末日价误差为基准，可加总两部分的 MAE、MAPE 差。
    g_list=sorted(itertools.product(*JOINT[1:4]),key=lambda t:distance(Params(9,*t)))
    s_list=sorted(itertools.product(*JOINT[4:]),key=lambda t:distance(Params(*BASE[:4],*t)))
    groups=[]
    for v in JOINT[0]:
        base=BASE._replace(jump=v)
        ref=np.array([test(base,k)[1][:2] for k in range(N)])
        def subset(group):
            return np.stack([[test(c,k)[1][:2] for k in range(N)] for c in group])
        gp=[Params(v,*a,*BASE[4:]) for a in g_list]
        sp=[Params(v,*BASE[1:4],*b) for b in s_list]
        ga=subset(gp)
        sb=subset(sp)
        # 拆分结果与直接重算的得分核对。
        for i,j in [(1,5),(len(gp)-1,len(sp)-1)]:
            c=Params(v,*g_list[i],*s_list[j])
            exact=np.array([test(c,k)[1][:2] for k in range(N)])
            np.testing.assert_allclose(ga[i]+sb[j]-ref,exact,atol=1e-12,rtol=0)
        groups.append((v,ga,sb,ref))
    def select(indices):
        if not len(indices):return BASE
        pairs=[]
        for v,ga,sb,ref in groups:
            a=choose(ga,indices)[0]
            b=choose(sb,indices)[0]
            pairs.append((Params(v,*g_list[a],*s_list[b]),ga[a]+sb[b]-ref))
        ids=choose(np.stack([s for c,s in pairs]),indices)
        return min((pairs[j][0] for j in ids),key=distance)
    return select

def strategies(singles):
    singles.sort(key=distance)
    single_scores=np.array([[test(c,k)[1][:2] for k in range(N)] for c in singles])
    def extended(indices):
        return singles[choose(single_scores,indices)[0]] if len(indices) else BASE
    # 8% 与 100 是第一轮扫描上限。扩展的两条曲线供形状诊断，保留原网格的逐折选参路径。
    keep=[i for i,c in enumerate(singles) if c.prior<=8 and c.strength<=100]
    def single(indices):
        return singles[keep[choose(single_scores[keep],indices)[0]]] if len(indices) else BASE
    joint=joint_grid()
    print('unique single settings',len(singles),'joint combinations',int(np.prod(list(map(len,JOINT)))))
    rules={'V5':lambda t:BASE,'single':single,'expanded':extended,'joint':joint}
    history,summary,preds,stability=[],[],{},[]
    for mode,select in rules.items():
        locked=select(list(range(N)))
        print('selected on 8 folds',mode,locked)
        for omit in range(N):
            rest=[j for j in range(N) if j!=omit]
            c=select(rest)
            stability.append(dict(strategy=mode,omitted=omit+1,**c._asdict()))
        for way in (['fixed'] if mode=='V5' else ['retrospective','past_only']):
            key=mode+'_'+way
            path=[];scores=[]
            for k,(i,j) in enumerate(FOLDS):
                # 第 1 折无以往验证，沿用原规则。第 9 段只用前八折选参。
                c=select(list(range(k))) if way=='past_only' else locked
                if k==8: assert c==locked
                pred,score_k,info=test(c,k)
                path.append(pred)
                scores.append(score_k)
                history.append(dict(strategy=key,fold=k+1,**c._asdict(),**info,**fields(score_k,'')))
            preds[key]=np.concatenate(path)
            s=np.stack(scores)
            summary.append(dict(strategy=key,**fields(s[:N].mean(0),'rolling_'),**fields(s[N],'replay_'),
                                **fields(np.delete(s[:N],2,axis=0).mean(0),'without3_')))
    save('strategies',summary);save('selection_by_fold',history);save('leave_one_out',stability)
    save('predictions',[dict(window=i,actual=Y[i],**{m:p[i-400] for m,p in preds.items()}) for i in range(400,len(Y))])
    (OUT/'joint_grid.json').write_text(json.dumps(dict(zip(BASE._fields,JOINT)),indent=2),encoding='utf-8')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    baseline=verify()
    singles=scan(baseline)
    strategies(singles)
