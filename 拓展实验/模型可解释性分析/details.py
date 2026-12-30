"""对照各折输入、注意力、局部案例和 V16 分支。不会改动原模型。"""
from explain import *
from scipy.stats import spearmanr

def cases(ys):
    selected=pick(ys)
    diff=np.abs(ys['V16']-ys['V5'])
    s=np.flatnonzero(GROUP==1)
    selected['三日波动分支差异最大']=int(s[diff[s].argmax()])
    n=np.flatnonzero(GROUP==2)
    selected['普通窗口修正中位附近']=int(n[np.argmin(abs(ys['V16'][n]-np.median(ys['V16'][n])))])
    return selected

def main():
    d,ys,occ,ig,att=load_data()
    rows=[];head=[];check=[];m=KIND[-1]
    for f,sel in {**MASKS,**{f'第{i}折':FOLD==i for i in range(1,10)}}.items():
        for name in KIND[3:]:
            q=sel if name!=m else (sel&(GROUP==2))
            if not q.any(): continue
            for seed,key in enumerate(SEEDS):
                for h in range(3):
                    mat=d[name+'_att'][q,seed,h].mean(0)
                    head.append(dict(模型=name,范围=f,种子=key,头=h+1,样本数=q.sum(),**feats(mat[-1]*100)))
            ss=[share(a[name][q]) for a in (att,ig,occ)]
            check.append(dict(模型=name,范围=f,样本数=q.sum(),末位注意力=ss[0][-1],末位IG=ss[1][-1],末位遮挡=ss[2][-1],
                注意力与IG秩相关=spearmanr(ss[0],ss[1]).statistic,注意力与遮挡秩相关=spearmanr(ss[0],ss[2]).statistic,
                IG与遮挡秩相关=spearmanr(ss[1],ss[2]).statistic))
        use=sel&(GROUP==2)
        if not use.any(): continue
        for model in KIND[3:]:
            ratio=.9 if model==m else 1.
            base=ratio*d[model+'_base'][use].mean(1)
            delta=ratio*ig[model][use];pred=ratio*d[model+'_y'][use].mean(1)
            np.testing.assert_allclose(base+delta.sum(1),pred,atol=2e-6,rtol=0)
            if model==m:np.testing.assert_allclose(pred,ys['V16'][use])
            rows.append(dict(模型='V16普通分支' if model==m else model,范围=f,窗口数=use.sum(),
                零基准=base.mean(),输入贡献=delta.sum(1).mean(),预测收益率=pred.mean(),
                预测下跌数=sum(pred<0),实际下跌数=sum(Z[WIN][use]<0),输入使预测上移=sum(pred>base),
                预测上移但仍为负=sum((pred>base)&(pred<0)),**feats(delta.mean(0))))
    save('14_末查询三个注意力头',head);save('15_注意力与归因对比',check);save('16_普通窗口逐折方向拆解',rows)
    blocks=[];local=[]
    for key,t in cases(ys).items():
        idx=WIN[t]
        rec=dict(案例=key,window=idx,fold=FOLD[t],行情=LABEL[GROUP[t]],末价=P[idx],实际=Y[idx],实际收益率=100*Z[idx],
            单日收益率=100*R[idx,-1],三日收益率=100*orig.G['momentum'][idx,0],
            SHAP基准=d['phi_base'][t],Transformer基准=d['Transformer_base'][t].mean(),
            **{f'P{h+1}':val for h,val in enumerate(X[idx])})
        for name in NAMES:
            p=P[idx]*(1+ys[name][t]/100)
            rec[name+'_价']=p
            rec[name+'_APE']=100*abs(Y[idx]-p)/Y[idx]
        blocks.append(rec)
        for l,name in enumerate(FEAT):
            local.append(dict(案例=key,window=idx,特征=name,特征值=F[idx,l],
                            XGB贡献=d['phi'][t,l],Ridge贡献=d['linear'][t,l]))
    save('17_六个案例价格与误差',blocks);save('18_案例特征与贡献',local)
    save('19_置换重要性逐折',(
         dict(模型=m,fold=k+1,变量=nm,次序组数=16,平均MAE变化=values[:,0].mean(),平均MAPE变化=values[:,1].mean(),置换MAPE标准差=values[:,1].std())
         for k in range(9) for h,m in enumerate(ML) for j,nm in enumerate(FEAT+FAMILY)
         for values in [d['perm'][k,h,j]]))
    save('20_原生重要性逐折',(dict(特征=l,fold=k+1,Ridge系数=d['imp'][k,0,j],RF不纯度=d['imp'][k,1,j],
        XGB平均增益归一化=d['imp'][k,2,j]) for j,l in enumerate(FEAT) for k in range(9)))
    save('21_Ridge逐窗贡献',(dict(window=WIN[t],fold=FOLD[t],基准=d['linear_base'][t],
         预测=ys['Ridge'][t],**dict(zip(FEAT,d['linear'][t]))) for t in range(N)))
    save('22_输入特征值',(dict(window=idx,fold=FOLD[t],**dict(zip(FEAT,F[idx]))) for t,idx in enumerate(WIN)))
    save('23_逐折时间敏感性',(dict(模型=name,fold=f,**feats(share(occ[name][FOLD==f]))) for name in NAMES for f in range(1,10)))
    for b in blocks:
        print(b['案例'],b['window'],b['三日收益率'],b['V5_APE'],b['Transformer_APE'])
    print('Overall gain ranks',[r for r in check if r['范围']=='合并'])
if __name__=='__main__':main()
