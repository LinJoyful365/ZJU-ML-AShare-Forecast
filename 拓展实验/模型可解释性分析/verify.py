"""读回 CSV 与原记录交叉核对，补充逐阶段、阈值附近和逐窗检验。"""
from details import *

def main():
    d,ys,occ,ig,att=load_data()
    price=read(TABLE/'06_逐窗模型预测.csv')
    np.testing.assert_array_equal(arr(price,'window'),WIN)
    y=Y[WIN];last=P[WIN]
    apes={'末日价':100*abs(y-last)/y}
    for m in NAMES:
        q=arr(price,m)
        np.testing.assert_allclose(q,asprice(ys[m]),rtol=0,atol=1e-12)
        apes[m]=100*abs(q-y)/y
        if m!='XGB':np.testing.assert_allclose(q,OLD[m],rtol=0,atol=1e-6)
    for m in KIND:
        rows=read(TABLE/f'IG_{m}.csv')
        total=arr(rows,'基准')+sum(arr(rows,'r'+str(i)) for i in range(1,14))
        np.testing.assert_allclose(total,arr(rows,'预测'),rtol=0,atol=2e-6)
    for model in KIND[3:]:
        np.testing.assert_allclose(d[model+'_att'].sum(-1),1,rtol=0,atol=1e-6)
    for line in read(TABLE/'03_时间归因占比.csv'):
        s=sum(float(line[f'r{i}']) for i in range(1,14))
        assert abs(s-100)<.0001 or (s==0 and line['模型']=='V5')
    z=read(TABLE/'07_XGB逐窗SHAP.csv')
    np.testing.assert_allclose(arr(z,'基准')+sum(arr(z,k) for k in FEAT),arr(z,'预测'),rtol=0,atol=1e-6)
    pred=asprice(ys['XGB']);dev=abs(pred-OLD['XGB'])
    save('24_XGB重建逐窗核对',(dict(window=idx,fold=FOLD[t],旧预测=OLD['XGB'][t],重建=pred[t],绝对偏差=dev[t],
        原记录APE=abs(OLD['XGB'][t]/y[t]-1)*100,重建APE=apes['XGB'][t]) for t,idx in enumerate(WIN)))
    rows=[]
    for phase,ok in PHASE.items():
        for m,b in [('V5','末日价'),('V16','V5')]:
            g=apes[b]-apes[m]
            parts=[]
            for j,tag in enumerate(LABEL):
                sel=ok&(GROUP==j)
                v=g[sel].sum()/ok.sum()
                parts.append(v)
                rows.append(dict(阶段=phase,模型=m,对照=b,分支=tag,窗口数=sel.sum(),分支MAPE降幅=g[sel].mean(),
                    对整体MAPE降幅贡献=v,贡献占比=100*v/g[ok].mean(),更准=(g[sel]>1e-8).sum(),更差=(g[sel]<-1e-8).sum()))
            np.testing.assert_allclose(sum(parts),apes[b][ok].mean()-apes[m][ok].mean(),atol=1e-12)
            print(phase,m,parts,np.array(parts)/sum(parts))
    save('25_按阶段拆分贡献',rows)
    x=F[WIN,13]*100
    rows=[]
    for a,b in [(-7,-5),(-5,-3),(3,5),(5,7)]:
        q=(GROUP!=0)&(x>=a)&(x<b)
        rows.append(dict(下界含=a,上界不含=b,窗口数=q.sum(),三日波动数=(GROUP[q]==1).sum(),
            平均V5修正=ys['V5'][q].mean(),平均XGB预测=ys['XGB'][q].mean(),平均三日动量SHAP=d['phi'][q,13].mean()))
    save('26_三日动量阈值附近',rows)
    test=read(TABLE/'12_V16普通分支分解.csv')
    np.testing.assert_allclose(arr(test,'零收益基准')+arr(test,'输入贡献'),ys['V16'][GROUP==2],rtol=0,atol=2e-6)
    rows=[]
    for j,m in enumerate(NAMES):
        for key,q in MASKS.items():
            v=np.abs(occ[m][q]).mean(0)
            rows.append(dict(模型=m,范围=key,样本数=q.sum(),绝对变化之和=v.sum(),**feats(v)))
    save('27_遮挡绝对变化',rows)
    assert len(set(cases(ys).values()))==6
    for row in read(TABLE/'17_六个案例价格与误差.csv'):
        t=int(row['window'])-400
        for m in NAMES:np.testing.assert_allclose(float(row[m+'_APE']),apes[m][t],rtol=0,atol=1e-10)
    print('核对通过',N,'个窗口',len(list(TABLE.glob('*.csv'))),'张表')
if __name__=='__main__':main()
