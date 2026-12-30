"""数值复核与事后敏感性诊断。不得将观察过的 397 窗当成独立测试。"""
import sys
from sensitivity import (ROOT,OUT,BASE,Params,FOLDS,N,GRIDS,JOINT,score,save,fields,evaluate,coefficients,
                         X,Y,P,Z,RET,R1,np,csv)
sys.path.insert(0,str(ROOT.parent/'V11复现与V13实验'))
from run import bootstrap

def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))

def ideal_bound():
    """固定 V5 路由，允许每折看完答案后任取两个实数系数。加权中位数给出绝对误差最小值。"""
    def wmedian(r,w):
        if not len(r): return 0.
        order=np.argsort(r)
        return r[order[np.searchsorted(np.cumsum(w[order]),0.5*w.sum())]]
    rows=[]
    for metric in ('mape_pct','mae'):
        for k,(i,j) in enumerate(FOLDS):
            p,y,r=P[i:j],Y[i:j],RET[3][i:j]
            h=R1[i:j]>.09
            s=(~h)&(abs(r)>.05)
            weights=p/y if metric=='mape_pct' else p
            z=Z[i:j]
            g=wmedian(z[h],weights[h])
            b=wmedian(z[s]*np.sign(r[s]),weights[s])
            g0,b0,*_=coefficients(BASE,i)
            def err(a,t):
                ph=p*(1+np.where(h,a,np.where(s,np.sign(r)*t,0.)))
                return score(y,ph)[int(metric=='mape_pct')]
            v=err(g0,b0)
            assert err(g,b)<=v+1e-12
            rows.append(dict(metric=metric,fold=k+1,jump_n=h.sum(),swing_n=s.sum(),oracle_g_pct=100*g if h.any() else '',
                oracle_b_pct=100*b,v5=v,ideal=err(g,b),gain_only_drop=v-err(g,b0),reversal_only_drop=v-err(g0,b)))
        print(metric,'fixed routes, per-fold hindsight lower bound',
              np.mean([[q[c] for c in ('v5','ideal','gain_only_drop','reversal_only_drop')] for q in rows[-9:-1]],axis=0))
    save('fixed_route_bound',rows)

def main():
    curve=read('curves')
    assert len(curve)==sum(len(v) for v in GRIDS.values())
    best=read('best_single')
    winner=float(next(d['best'] for d in best if d['key']=='prior' and d['metric']=='mape_pct'))
    # 仅比较几组可解释的改动，不以它们在末段的分数再做选参。
    cand={'V5':BASE,'prior_peak':BASE._replace(prior=winner),
          'w50':BASE._replace(strength=50),'w100':BASE._replace(strength=100),
          'w1000':BASE._replace(strength=1000),'k75':BASE._replace(shrink=75),
          'w100_k75':BASE._replace(strength=100,shrink=75),
          'w100_k75_t4.75':BASE._replace(strength=100,shrink=75,swing=4.75)}
    stages=[slice(i-400,j-400) for i,j in FOLDS]
    y=Y[400:]
    pr=read('predictions')
    pre={k:np.array([float(s[k]) for s in pr]) for k in list(pr[0])[2:]}
    base=pre['V5_fixed']
    preds={}
    rows=[];byfold=[];intervals=[]
    for key,c in cand.items():
        vals,_,_=evaluate(c)
        preds[key]=np.concatenate(vals)
    np.testing.assert_array_equal(preds['V5'],base)
    preds.update({k:v for k,v in pre.items() if k!='V5_fixed'})
    # 用独立的训练窗口重算，验证联合分解、时序与分数。
    for row in read('selection_by_fold'):
        c=Params(**{k:(int(row[k]) if k=='lag' else float(row[k])) for k in BASE._fields})
        f=int(row['fold'])-1
        i,j=FOLDS[f]
        z=Y[:i]/P[:i]-1
        jm=R1[:i]>c.jump/100
        returns=P/X[:,-1-c.lag]-1
        sm=(~jm)&(abs(returns[:i])>c.swing/100)
        h=z[jm]
        g=(np.clip(h,-c.cap/100,c.cap/100).sum()+c.prior/100*c.strength)/(len(h)+c.strength) if len(h)+c.strength else 0.
        b=np.median(np.sign(returns[:i][sm])*z[sm])*sm.sum()/(sm.sum()+c.shrink) if sm.any() else 0.
        corr=np.where(abs(returns[i:j])>c.swing/100,np.sign(returns[i:j])*b,0.)
        corr[R1[i:j]>c.jump/100]=g
        np.testing.assert_allclose(pre[row['strategy']][stages[f]],P[i:j]*(1+corr),atol=1e-12,rtol=0)
    ref=np.stack([score(y[s],base[s]) for s in stages])
    for key,p in preds.items():
        metrics=np.stack([score(y[s],p[s]) for s in stages])
        diff=ref-metrics
        changed=abs(base-p)>1e-12
        cfg=cand[key]._asdict() if key in cand else {n:'' for n in BASE._fields}
        rows.append(dict(scenario=key,**cfg,**fields(metrics[:N].mean(0),'rolling_'),
            **fields(metrics[N],'replay_'),**fields(score(y,p),'pooled_'),
            **fields(diff[:N].mean(0),'rolling_drop_'),**fields(diff[N],'replay_drop_'),
            **fields(np.delete(diff[:N],2,axis=0).mean(0),'without3_drop_'),
            n_changed=changed.sum(),better_both=sum((diff[:N,:2]>1e-12).all(1)),
            worse_both=sum((diff[:N,:2]<-1e-12).all(1))))
        for k,s in enumerate(stages):
            byfold.append(dict(scenario=key,fold=k+1,changed=changed[s].sum(),
                               **fields(metrics[k],''),**fields(diff[k],'drop_')))
        if key in ('V5','single_retrospective','expanded_retrospective'):continue
        d=abs(y-base)-abs(y-p)
        for phase,t in [('rolling',slice(0,1187)),('replay',slice(1187,None))]:
            for label,v in [('mae',d[t]),('mape_pp',100*d[t]/y[t])]:
                lo,hi=bootstrap(v)
                intervals.append(dict(scenario=key,phase=phase,metric=label,window_drop=v.mean(),low=lo,high=hi))
    save('diagnostics',rows);save('diagnostic_folds',byfold);save('intervals',intervals)
    save('full_parameters',[dict(scenario=key,**c._asdict(),gain_pct=g*100,reversal_pct=b*100,n_jump=n,n_swing=m)
         for key,c in cand.items() for g,b,n,m in [coefficients(c,len(X))]])
    ideal_bound()
    hits=[]
    for k,(i,j) in enumerate(FOLDS):
        for n in np.flatnonzero(R1[i:j]>.09)+i:
            hits.append(dict(fold=k+1,window=n,actual_next_pct=Z[n]*100,
                      **{key:100*(preds[key][n-400]/P[n]-1) for key in ('V5','prior_peak','w100','joint_retrospective')}))
    assert len(hits)==15 and sum(h['fold']==3 for h in hits)==6
    save('jump_events',hits)
    print('Checked all prediction paths, event counts and grids.')
    for row in rows:
        print(row['scenario'],*[round(row[k],7) for k in ('rolling_mape_pct','rolling_mae','replay_mape_pct','replay_mae','without3_drop_mape_pct')],row['n_changed'],row['better_both'],row['worse_both'])

if __name__=='__main__':
    main()
