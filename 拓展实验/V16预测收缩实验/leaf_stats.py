"""比较 V16 与 V5 的三个叶节点。正降幅表示 V16 更准。"""
import csv
from pathlib import Path
import sys
import numpy as np

HOME = Path(__file__).resolve().parent
OUT = HOME/'results'
sys.path.insert(0,str(HOME.parent/'V11复现与V13实验'))
from models import ORIGINAL, states, fit, branches
from run import FOLDS, metrics, bootstrap


def read(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main():
    rows=read('predictions.csv')
    def col(name,kind=float):
        return np.array([r[name] for r in rows],dtype=kind)
    w,k=col('window',int),col('fold',int)
    np.testing.assert_array_equal(w,np.arange(400,1984))
    raw=np.load(ORIGINAL.parent/'train_data.npy',allow_pickle=False)
    windows=np.lib.stride_tricks.sliding_window_view(raw,15)[:-1]
    x,y=windows[w,:14],windows[w,14]
    np.testing.assert_array_equal(y,col('actual'))
    jump,swing,_,_=states(x)
    group=np.select([jump,swing],['jump','swing'],default='ordinary')
    np.testing.assert_array_equal(group,col('group',str))
    v5,v16=col('V5'),col('V16')
    for i,(l,r) in enumerate(FOLDS,1):
        ix=k==i
        np.testing.assert_array_equal(w[ix],np.arange(l,r))
        model=fit(windows[:l,:14],windows[:l,14])
        a,_,_,b,normal=branches(x[ix],model)
        np.testing.assert_array_equal(v5[ix],a)
        np.testing.assert_array_equal(v16[ix][~normal],b[~normal])
    np.testing.assert_array_equal(v5[jump],v16[jump])
    normal=group=='ordinary'
    np.testing.assert_array_equal(v5[normal],x[normal,-1])
    np.testing.assert_allclose(v16[normal],v5[normal]+.9*(col('V14')[normal]-v5[normal]),atol=1e-12,rtol=0)
    d=abs(y-v5)-abs(y-v16)
    dp=100*d/y
    summary={(r['phase'],r['model']):r for r in read('summary.csv')}
    out=[]
    for phase,mask in [('合并',k>0),('滚动逐窗',k<9),('末段回放',k==9),('滚动折等权',k<9)]:
        wt=mask.astype(float)/mask.sum()
        if phase=='滚动折等权':
            for f in range(1,9):
                wt[k==f]=1/(8*(k==f).sum())
        total=wt@dp
        for leaf,label in [('jump','单日大涨'),('swing','三日波动'),('ordinary','普通窗口'),('all','整体')]:
            sel=mask if leaf=='all' else mask & (group==leaf)
            s=wt[sel]/wt[sel].sum()
            scores=[]
            for pred in [v5,v16]:
                e=abs(y[sel]-pred[sel])
                rmse=np.sqrt(s@(e**2))
                if phase=='滚动折等权' and leaf=='all':
                    rmse=np.mean([metrics(y[k==f],pred[k==f])[2] for f in range(1,9)])
                scores.append([s@e,100*(s@(e/y[sel])),rmse])
            (a,b,c),(u,v,z)=scores
            if leaf=='all' and phase!='滚动逐窗':
                p={'合并':'all','末段回放':'replay','滚动折等权':'rolling'}[phase]
                for m,values in zip(['V5','V16'],scores):
                    np.testing.assert_allclose(values,[float(summary[p,m][t]) for t in ('mae','mape_pct','rmse')],rtol=0,atol=1e-12)
            contribution=wt[sel]@dp[sel]
            lo=hi=''
            if phase=='合并':
                # 保留未命中该叶节点的零差值，按原时间顺序对整体贡献做循环分块重采样。
                lo,hi=bootstrap(np.where(sel,dp,0.))
            out.append(dict(阶段=phase,叶节点=label,窗口数=sel.sum(),窗口占比百分数=100*sel.sum()/mask.sum(),
                            V5_MAPE百分数=b,V16_MAPE百分数=v,MAPE降幅百分点=b-v,V5_MAE=a,V16_MAE=u,
                            V5_RMSE=c,V16_RMSE=z,V16胜=(d[sel]>0).sum(),V16负=(d[sel]<0).sum(),平=(d[sel]==0).sum(),
                            对整体MAPE降幅贡献百分点=contribution,贡献占比百分数=100*contribution/total,
                            对整体MAE降幅贡献=wt[sel]@d[sel],贡献区间下限=lo,贡献区间上限=hi))
            print(phase,label,int(sel.sum()),' '.join(f'{num:.8f}' for num in (b,v,b-v,a,u,c,z)),
                  'W/L/T',int((d[sel]>0).sum()),int((d[sel]<0).sum()),int((d[sel]==0).sum()),
                  'pp',round(contribution,8),'share',round(100*contribution/total,3),lo,hi)
        np.testing.assert_allclose(sum(r['对整体MAPE降幅贡献百分点'] for r in out[-4:-1]),total,atol=1e-12)
    with (OUT/'V16与V5叶节点对比.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)


if __name__=='__main__':
    main()
