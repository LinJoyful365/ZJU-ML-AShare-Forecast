"""汇总样本外解释。所有加性归因和值变化均以预测收益率的百分点为单位。"""
from common import *

def load_data():
    blocks=[]
    for fold in range(1,10):
        d=load_np(f'neural_{fold}')
        d.update(load_np(f'refined_{fold}'))
        blocks.append(d)
    d={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    d.update(load_np('traditional'))
    ys={};occ={};ig={};att={}
    for m in NAMES[:-1]:
        ys[m]=d[m+'_y'] if m not in KIND else d[m+'_y'].mean(1)
        occ[m]=d[m+'_occ'] if m not in KIND else d[m+'_occ'].mean(1)
    for m in KIND:
        ig[m]=d[m+'_ig'].mean(1)
        if m in KIND[3:]:att[m]=d[m+'_att'].mean((1,2))[:,-1,:]
    # V16 普通分支来自 V14。遮挡输入后重新判断路由，允许改变分支。
    tr=KIND[-1]
    ty=d[tr+'_y'].mean(1)
    occ[tr]=d[tr+'_occ'].mean(1)
    tm=ty[:,None]-d[tr+'_occ'].mean(1)
    ys['V16']=np.where(GROUP==2,.9*ty,d['V11_y'])
    occ['V16']=ys['V16'][:,None]-np.where(d['normal_masked'],.9*tm,d['V11_masked'])
    return d,ys,occ,ig,att

def share(a):
    v=np.mean(abs(a),axis=0)
    return v/v.sum()*100 if v.sum()>1e-12 else np.zeros_like(v)

def feats(a):return {f'r{t+1}':float(z) for t,z in enumerate(a)}
def segments(a):return dict(早期=a[:5].sum(),中期=a[5:10].sum(),近期=a[10:].sum())
def pick(ys):
    err=np.stack([abs(asprice(ys[m])-Y[WIN])/Y[WIN]*100 for m in NAMES[:-1]])
    diff=err[7]-err[0]
    values=np.stack([ys[m] for m in NAMES[:-1]])
    scores={'V5 优势最大':diff,'Transformer 优势最大':-diff,
            '八模型共同失准':np.min(err,axis=0),'模型分歧最大':np.ptp(values,axis=0)}
    ids=[]
    for key,v in scores.items():
        choice=next(int(t) for t in np.argsort(-v,kind='stable') if t not in ids)
        ids.append(choice)
    return dict(zip(scores,ids))

def main():
    d,ys,occ,ig,att=load_data()
    from scipy.stats import spearmanr
    record=[];complete=[];timing=[];status=[];seeds=[];attr=[];explain=[];parts=[]
    for m in NAMES:
        q=asprice(ys[m])
        assert np.isfinite(q).all() and np.isfinite(occ[m]).all()
        for name,mask in {**PHASE,**{f'第{k}折':FOLD==k for k in range(1,10)}}.items():
            a,b,c=metric(Y[WIN][mask],q[mask])
            err=abs(q-OLD[m])[mask]
            record.append(dict(模型=m,阶段=name,n=mask.sum(),最大价格偏差=err.max(),平均价格偏差=err.mean(),
                          偏差超一分钱=(err>.01).sum(),复现MAE=a,复现MAPE百分数=b,复现RMSE=c))
        print(m,'max price difference',abs(q-OLD[m]).max(),'MAPE',metric(Y[WIN],q)[1])
    for name,v in [('Ridge',d['linear'].sum(1)+d['linear_base']-ys['Ridge']),
                    ('XGB TreeSHAP',d['phi'].sum(1)+d['phi_base']-ys['XGB'])]+[
                   (m,d[m+'_ig'].sum(2)+d[m+'_base']-d[m+'_y']) for m in KIND]:
        complete.append(dict(模型=name,归因检查数=v.size,平均残差=abs(v).mean(),最大残差=abs(v).max()))
        assert abs(v).max()<1e-5
    save('01_复现偏差',record);save('02_归因加和核验',complete)
    for label,mask in MASKS.items():
        for method,profiles in [('遮挡',occ),('积分梯度',ig),('末查询注意力',att)]:
            for m,v in profiles.items():
                use=mask&(GROUP==2) if m==KIND[-1] else mask
                if not use.any():continue
                a=share(v[use])
                timing.append(dict(方法=method,模型=m,分组=label,n=use.sum(),**segments(a),**feats(a)))
        for m in NAMES:
            q=asprice(ys[m])
            y=Y[WIN]; p=P[WIN]
            a,b,c=metric(y[mask],q[mask])
            status.append(dict(模型=m,组别=label,n=mask.sum(),平均预测涨跌=ys[m][mask].mean(),
                预测下跌比例=100*np.mean(ys[m][mask]<0),实际下跌比例=100*np.mean(y[mask]<p[mask]),
                平均预测修正绝对值=abs(ys[m][mask]).mean(),MAE=a,MAPE=b,RMSE=c))
    save('03_时间归因占比',timing);save('04_分行情表现',status)
    for m in KIND[3:]:
        for label,mask in {**MASKS,**{f'第{k}折':FOLD==k for k in range(1,10)}}.items():
            if m==KIND[-1]:mask=mask&(GROUP==2)
            if not mask.any():continue
            for s,seed in enumerate(SEEDS):
                a=d[m+'_att'][mask,s,:,-1].mean(1)
                b=d[m+'_occ'][mask,s];c=d[m+'_ig'][mask,s]
                pred=d[m+'_y'][mask,s]
                seeds.append(dict(模型=m,分组=label,种子=seed,n=mask.sum(),平均预测=pred.mean(),下跌比例=100*np.mean(pred<0),
                  注意力近期占比=share(a)[10:].sum(),遮挡近期占比=share(b)[10:].sum(),IG近期占比=share(c)[10:].sum(),
                  注意力与遮挡秩相关=spearmanr(share(a),share(b)).statistic,
                  注意力与IG秩相关=spearmanr(share(a),share(c)).statistic))
    save('05_注意力与种子差异',seeds)
    for a in range(N):
        r=dict(window=WIN[a],fold=FOLD[a],行情=LABEL[GROUP[a]],实际=Y[WIN[a]],末价=P[WIN[a]])
        for m in NAMES:r[m]=P[WIN[a]]*(1+ys[m][a]/100)
        explain.append(r)
        attr.append(dict(window=WIN[a],fold=FOLD[a],基准=d['phi_base'][a],预测=ys['XGB'][a],**dict(zip(FEAT,d['phi'][a]))))
    save('06_逐窗模型预测',explain);save('07_XGB逐窗SHAP',attr)
    for m in KIND:
        save('IG_'+m,(dict(window=WIN[t],fold=FOLD[t],基准=d[m+'_base'][t].mean(),预测=d[m+'_y'][t].mean(),
               **feats(ig[m][t])) for t in range(N) if m!=KIND[-1] or GROUP[t]==2))
    for j,name in enumerate(FEAT+FAMILY):
        unit='单特征' if j<31 else '分组'
        for h,m in enumerate(ML):
            for phase,idx in [('八折等权',slice(0,8)),('末段回放',slice(8,9))]:
                mat=d['perm'][idx,h,j]
                imp=d['imp'][idx,h,j] if j<31 else None
                parts.append(dict(模型=m,阶段=phase,层级=unit,变量=name,
                   原生重要性='' if imp is None else imp.mean(),原生绝对值均值='' if imp is None else abs(imp).mean(),
                   置换MAE增量=mat[:,:,0].mean(),置换MAPE增量=mat[:,:,1].mean(),
                   置换MAPE增量折间标准差=mat[:,:,1].mean(1).std(),误差上升折数=sum(mat[:,:,1].mean(1)>0)))
    save('08_逐特征与分组重要性',parts)
    save('09_SHAP全局与行情',(dict(阶段=l,特征名=feat,平均绝对贡献=abs(d['phi'][mask,j]).mean(),平均有符号贡献=d['phi'][mask,j].mean())
               for l,mask in MASKS.items() for j,feat in enumerate(FEAT)))
    save('10_典型窗口',(dict(入选条件=key,**explain[i]) for key,i in pick(ys).items()))
    # 同一 V5 基准下的分支贡献及普通分支的零输入基准、历史归因拆分。
    branch=[]
    for name,yhat,base in [('V5 对末日价',asprice(ys['V5']),P[WIN]),('V16 对 V5',asprice(ys['V16']),asprice(ys['V5']))]:
        e=abs(Y[WIN]-base)-abs(Y[WIN]-yhat)
        for g,l in enumerate(LABEL):
            sel=GROUP==g
            branch.append(dict(对照=name,分支=l,n=sel.sum(),组内MAE降幅=e[sel].mean(),
                    对整体MAE降幅贡献=e[sel].sum()/N,对整体MAPE降幅贡献=(100*e[sel]/Y[WIN][sel]).sum()/N,
                    更准=sum(e[sel]>1e-9),更差=sum(e[sel]<-1e-9),持平=sum(abs(e[sel])<=1e-9)))
    save('11_分支贡献',branch)
    key=KIND[-1]
    bias=d[key+'_base'].mean(1)*.9
    terms=ig[key]*.9
    base=ys['V16']
    save('12_V16普通分支分解',(dict(window=WIN[t],fold=FOLD[t],预测修正=base[t],零收益基准=bias[t],输入贡献=terms[t].sum(),
         **feats(terms[t])) for t in np.flatnonzero(GROUP==2)))
    save('13_遮挡逐窗变化',(dict(模型=m,window=WIN[t],fold=FOLD[t],**feats(occ[m][t])) for m in NAMES for t in range(N)))
    print('Cases',pick(ys))
    print('V16 baseline, input, output',np.mean(bias[GROUP==2]),np.mean(terms[GROUP==2].sum(1)),np.mean(base[GROUP==2]))

if __name__=='__main__':main()
