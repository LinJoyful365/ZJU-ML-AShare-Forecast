"""只读接入原始价格、特征和时序折。所有解释使用各折外部窗口。"""
import os, sys, csv, json
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SRC=ROOT.parent/'本地实验'
DEPS=ROOT.parent/'.tools'/f'xai{sys.version_info.major}{sys.version_info.minor}'
if DEPS.is_dir(): sys.path.insert(0,str(DEPS))
sys.path.insert(0,str(SRC))
sys.path.insert(0,str(ROOT/'V11复现与V13实验'))
import numpy as np
import compare as orig
import models as rules
RAW=HERE/'计算数据'
TABLE=HERE/'统计表'
FIG=HERE/'图表'
for d in (RAW,TABLE,FIG): d.mkdir(exist_ok=True)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(name,rows):
    rows=list(rows)
    with (TABLE/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def arr(rows,k,dtype=float): return np.array([r[k] for r in rows],dtype=dtype)
KIND=['LSTM','GRU','TCN','Transformer','普通Transformer']
ML=['Ridge','RF','XGB']
NAMES=['V5',*ML,*KIND[:4],'V16']
X,Y,P,Z=orig.X,orig.Y,orig.P,orig.Z
FOLDS=orig.FOLDS
SEEDS=orig.SEEDS
F=orig.FULL
R=orig.G['returns']
WIN=np.arange(400,len(Y))
N=len(WIN)
FOLD=np.repeat(np.arange(1,10),[j-i for i,j in FOLDS])
jump,swing,sign,flags=rules.states(X)
normal=~(jump|swing)
GROUP=np.select([jump,swing],[0,1],default=2)[WIN]
LABEL=['单日大涨','三日波动','普通窗口']
PHASE={'滚动':FOLD<9,'回放':FOLD==9,'合并':FOLD>0}
MASKS={**PHASE,**{k:GROUP==i for i,k in enumerate(LABEL)}}
FEAT=[f'收益 r{i}' for i in range(1,14)]+[f'{n}日动量' for n in (3,5,10,13)]+[f'{n}日均线偏离' for n in (3,5,10,14)]+[f'{n}日波动' for n in (3,5,10,13)]+['RSI 6','RSI 13','布林位置 7','布林宽度 7','布林位置 14','布林宽度 14']
FAMILY=['日收益','动量','均线偏离','波动率','RSI','布林带']
FIDX=np.repeat(np.arange(6),[13,4,4,4,2,4])
t=read(SRC/'predictions.csv')
v=read(ROOT/'V17分支消融实验'/'results'/'predictions.csv')
for rows in [t,v]:
    for key,value in [('window',WIN),('fold',FOLD),('actual',Y[WIN])]:
        np.testing.assert_array_equal(arr(rows,key),value)
OLD={k:arr(t,k) for k in ['V5',*ML,*KIND[:4]]}
OLD['V16']=arr(v,'V16')
OLD['V14']=arr(v,'V14')
assert len(FEAT)==F.shape[1]==31 and N==1584 and np.bincount(GROUP).tolist()==[15,380,1189]
def ablated(x):
    # 对每一天，令该次收益为零。同比例平移前面的价格，保留第14天与其他日收益。
    out=np.repeat(x[:,None,:],13,axis=1)
    for t in range(13):
        out[:,t,:t+1]*=(x[:,t+1]/x[:,t])[:,None]
        out[:,t,t]=x[:,t+1]
    np.testing.assert_array_equal(out[:,:,-1],np.repeat(x[:,-1,None],13,axis=1))
    np.testing.assert_allclose(np.diff(out,axis=2)/out[:,:,:-1],
        (np.diff(x,axis=1)/x[:,:-1])[:,None,:]*(1-np.eye(13)),rtol=0,atol=1e-12)
    return out
def full_features(x): return np.column_stack(list(orig.features(x).values()))
def asprice(ret):return P[WIN]*(1+ret/100.)
def metric(a,p):
    return orig.metrics(a,p)
def load_np(name):
    with np.load(RAW/(name+'.npz'),allow_pickle=False) as data:return {k:data[k] for k in data.files}
