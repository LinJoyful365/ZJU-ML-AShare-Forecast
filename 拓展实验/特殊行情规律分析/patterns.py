"""只用已知的 14 个收盘价定义事件。重算描述统计和固定参考价的历史误差。"""
from pathlib import Path
import csv
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
sys.path.insert(0,str(ROOT.parent/'V11复现与V13实验'))
from models import ORIGINAL, states
from run import FOLDS

def save(name, rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def width(a):
    return np.max(a,axis=1)/np.min(a,axis=1)-1

def conditions(x):
    p=x[:,-1]
    r=x[:,1:]/x[:,:-1]-1
    jump,swing,_,_=states(x)
    normal=~(jump|swing)
    last=x[:,-5:]
    prev=x[:,-6:-1]
    narrow=width(last)<=.03+1e-12
    earlier=width(prev)<=.03+1e-12
    floor,ceil=last.min(1),last.max(1)
    above,below=p>prev.max(1),p<prev.min(1)
    early_abs=np.abs(r[:,:9]).mean(1)
    squeeze=np.abs(r[:,9:]).mean(1)<=.6*early_abs
    med=last.mean(1)
    def five(mask):
        return normal&mask, last
    defs={'普通窗口':five(normal),'五日横盘':five(narrow),'其余普通窗口':five(~narrow),
          '横盘收上沿':five(narrow&(p==ceil)),'横盘收下沿':five(narrow&(p==floor)),
          '横盘收内部':five(narrow&(p>floor)&(p<ceil)),
          '横盘后向上突破':(normal&earlier&above,prev),
          '横盘后向下突破':(normal&earlier&below,prev),
          '相对收窄':five(squeeze),'未相对收窄':five(~squeeze),
          '最近两次变动均不超0.5%':five((np.abs(r[:,-2:])<=.005+1e-12).all(1)),
          '末日平盘':five(r[:,-1]==0),
          '末日相差一分':five(np.abs(np.rint((p-x[:,-2])*100))==1),
          '末日非零且变动不超0.25%':five((r[:,-1]!=0)&(np.abs(r[:,-1])<=.0025+1e-12)),
          '连续三涨':five((r[:,-3:]>0).all(1)),
          '连续三跌':five((r[:,-3:]<0).all(1)),
          '末日涨幅至少3%':five(r[:,-1]>=.03-1e-12),
          '末日跌幅至少3%':five(r[:,-1]<=-.03+1e-12),
          '普通窗口收五日最高':five(p==ceil),'普通窗口收五日最低':five(p==floor),
          '横盘高于均价':five(narrow&(p>med+1e-10)),
          '横盘低于均价':five(narrow&(p<med-1e-10))}
    for n,pct in [(3,2),(5,2),(5,4),(7,4),(10,5),(14,5)]:
        w=x[:,-n:]
        defs[f'{n}日价差不超{pct}%']=(normal&(width(w)<=pct/100+1e-12),w)
    return defs

def block_diagnostic(defs,ordinary,quiet,change,k):
    """整列时间上重采样。比较事件与其余普通窗口，保留每个时间段的样本数。"""
    tests=[('五日横盘',quiet,'涨跌不超1%'),('相对收窄',quiet,'涨跌不超1%'),
           ('末日平盘',change<0,'下跌'),('末日相差一分',change<0,'下跌'),
           ('连续三跌',change<0,'下跌'),('10日价差不超5%',change<0,'下跌')]
    rows=[]
    for size in (10,20,40):
        rng=np.random.default_rng(42)
        counts=np.zeros((5000,len(k)),dtype=np.uint8)
        for part in (np.flatnonzero(k<9),np.flatnonzero(k==9)):
            starts=rng.integers(len(part),size=(5000,(len(part)+size-1)//size))
            ids=(starts[:,:,None]+np.arange(size)).reshape(5000,-1)[:,:len(part)]%len(part)
            np.add.at(counts,(np.arange(5000)[:,None],part[ids]),1)
        for label,event,desc in tests:
            m=defs[label][0]
            other=ordinary&~m
            rates=[]
            for hit in (m,other):
                den=counts[:,hit].sum(1)
                num=counts[:,hit&event].sum(1)
                rates.append(100*num/np.where(den>0,den,np.nan))
            diff=rates[0]-rates[1]
            lo,hi=np.nanpercentile(diff,[2.5,97.5])
            onset=m&~np.r_[False,m[:-1]]
            rows.append(dict(形态=label,次日事件=desc,块长=size,触发窗口数=m.sum(),连续段数=onset.sum(),
                             首次触发事件数=(onset&event).sum(),触发比例百分数=event[m].mean()*100,
                             其余普通窗比例百分数=event[other].mean()*100,差值百分点=(event[m].mean()-event[other].mean())*100,
                             区间下限=lo,区间上限=hi))
    save('分块对比',rows)

def main():
    OUT.mkdir(exist_ok=True)
    series=np.load(ORIGINAL.parent/'train_data.npy',allow_pickle=False)
    windows=np.lib.stride_tricks.sliding_window_view(series,15)[:-1]
    x,y=windows[400:,:14],windows[400:,14]
    p=x[:,-1]
    idx=np.arange(400,1984)
    k=np.repeat(np.arange(1,10),[j-i for i,j in FOLDS])
    with (ROOT.parent/'V17分支消融实验'/'results'/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        old=list(csv.DictReader(f))
    for a,key in [(idx,'window'),(y,'actual'),(p,'last'),(k,'fold')]:
        np.testing.assert_array_equal(a,[float(o[key]) for o in old])
    v5=np.array([float(o['V5']) for o in old])
    defs=conditions(x)
    ordinary=defs['普通窗口'][0]
    np.testing.assert_array_equal(ordinary,[o['group']=='ordinary' for o in old])
    np.testing.assert_array_equal(v5[ordinary],p[ordinary])
    # 用整数分计算 1% 的边界，避免临界值误差。
    cents=np.rint(p*100).astype(int)
    change=np.rint((y-p)*100).astype(int)
    quiet=np.abs(change)*100<=cents
    block_diagnostic(defs,ordinary,quiet,change,k)
    ret=100*(y/p-1)
    data,comparison,examples=[],[],[]
    stages={'合并':k>0,'滚动':k<=8,'回放':k==9}
    stages.update({str(f):k==f for f in range(1,9)})
    for label,(mask,w) in defs.items():
        low,high,avg=w.min(1),w.max(1),w.mean(1)
        inside=(y>=low)&(y<=high)
        toward=((y-p)*(avg-p)>0)&(abs(avg-p)>1e-10)
        closer=abs(y-avg)<abs(p-avg)-1e-10
        for stage,s in stages.items():
            m=mask&s
            if not m.any():
                continue
            count=int(m.sum())
            tags=dict(形态=label,阶段=stage,样本数=count)
            data.append(dict(**tags,时段普通窗占比=100*count/(ordinary&s).sum(),
                             次日上涨数=(change[m]>0).sum(),次日下跌数=(change[m]<0).sum(),次日持平数=(change[m]==0).sum(),
                             次日收益中位百分数=np.median(ret[m]),次日绝对涨跌均值百分数=np.mean(abs(ret[m])),
                             次日绝对涨跌中位百分数=np.median(abs(ret[m])),次日涨跌不超1百分比=100*quiet[m].mean(),
                             次日涨跌不超1个数=quiet[m].sum(),次日区间内个数=inside[m].sum(),次日区间内百分比=100*inside[m].mean(),
                             次日高于上沿个数=(y[m]>high[m]).sum(),次日低于下沿个数=(y[m]<low[m]).sum(),
                             次日更靠近均价百分比=100*closer[m].mean(),次日向均价方向移动百分比=100*toward[m].mean(),
                             V5_MAPE百分比=100*np.mean(abs(y[m]-v5[m])/y[m]),V5_MAE=abs(y[m]-v5[m]).mean()))
            for name,q in [('均价',avg),('中位价',np.median(w,axis=1)),('向均价靠拢四分之一',p+(avg-p)*.25)]:
                d=abs(y-v5)-abs(y-q)
                d[np.abs(d)<1e-10]=0.
                delta=100*d/y
                comparison.append(dict(**tags,参考价=name,低于V5误差=(d[m]>0).sum(),高于V5误差=(d[m]<0).sum(),相同=(d[m]==0).sum(),
                                      MAPE百分比=100*np.mean(abs(y[m]-q[m])/y[m]),相对V5组内MAPE降幅百分点=delta[m].mean(),
                                      相对V5整体MAPE降幅百分点=delta[m].sum()/s.sum(),MAE=abs(y[m]-q[m]).mean(),组内MAE降幅=d[m].mean()))
        if label in ['五日横盘','横盘后向上突破','横盘后向下突破','相对收窄','末日平盘','连续三跌','10日价差不超5%']:
            for i in np.flatnonzero(mask):
                examples.append(dict(形态=label,窗口起点=idx[i],折=k[i],区间下沿=low[i],区间上沿=high[i],均价=avg[i],
                                     末价=p[i],次日价=y[i],次日涨跌百分数=ret[i],次日区间内=int(inside[i]),
                                     **{f'第{j+1}天':v for j,v in enumerate(x[i])}))
    save('形态统计',data)
    save('参考价对比',comparison)
    save('逐窗实例',examples)
    print('普通窗口数',ordinary.sum(),'各组口径均为每窗等权')
    print('形态   n | 1%以内 | 留在区间 | 跌-涨 | 次日中位收益 | 参考均价MAPE降幅 | 1/4降幅 | 滚动和回放的1/4降幅')
    db={(r['形态'],r['阶段'],r['参考价']):r['相对V5组内MAPE降幅百分点'] for r in comparison}
    for r in data:
        if r['阶段']!='合并': continue
        l=r['形态']
        print(l,r['样本数'],*[round(float(r[a]),3) for a in ['次日涨跌不超1百分比','次日区间内百分比']],
            str(r['次日下跌数'])+'-'+str(r['次日上涨数']),round(r['次日收益中位百分数'],3),
            *[round(db.get((l,s,z),np.nan),4) for s,z in [('合并','均价'),('合并','向均价靠拢四分之一'),
            ('滚动','向均价靠拢四分之一'),('回放','向均价靠拢四分之一')]])

if __name__=='__main__':
    main()
