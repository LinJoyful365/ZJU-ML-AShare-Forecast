"""只读汇集历史输出，生成离线的逐窗回放、分支消融、误差诊断和平台对照。无需训练依赖。"""
from pathlib import Path
import csv
import hashlib
import json
import re
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT.parent
REPORT = HERE/'核验结果'
DIRECTORIES={11:'V11复现与V13实验',14:'V14普通窗口实验',15:'V15样本加权实验',16:'V16预测收缩实验',17:'V17分支消融实验',18:'V18六叶决策树实验'}
ORDER=['V5','V11','V12','V13','V14','V15','V16','V17','V18-A','V18-B']
STAGES={'八折滚动':range(1,9),'末段回放':[9],'全部窗口':range(1,10)}
CHECKS=[]
def check(ok,desc):
    if not ok:
        raise ValueError('核对失败 '+desc)
    CHECKS.append(desc)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(filename,rows):
    with (REPORT/filename).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def arr(rows,key,dtype=float):
    return np.asarray([row[key] for row in rows],dtype=dtype)

def records():
    # 旧日志中只保留平台显示分数。新测试记录另有原始 JSON 和两份文件的散列。
    notes=(DATA/'迭代记录.md').read_text(encoding='utf-8-sig')
    older={'V5':r'接口通过，预测成功，MAPE ([0-9.]+)（[^）]+），MAE ([0-9.]+)',
           'V11':r'测试 4（V11）接口通过，MAPE ([0-9.]+)，MAE ([0-9.]+)',
           'V12':r'测试 6 返回 MAPE ([0-9.]+)、MAE ([0-9.]+)'}
    out={}
    for version,pattern in older.items():
        hit=re.search(pattern,notes)
        check(hit is not None,version+' 历史平台日志')
        out[version]=dict(mape=float(hit[1])*100,mae=float(hit[2]),source='小组迭代日志')
    for directory in DIRECTORIES.values():
        for path in (ROOT/directory/'Mo自测').rglob('*系统测试记录.json'):
            rec=json.loads(path.read_text(encoding='utf-8-sig'))
            name=rec['model']
            check(name in ORDER and name not in out and rec['stage']=='temp' and rec['test']['results'][0]['status']=='accepted',
                  name+' 临时测试通过，版本唯一')
            check(set(rec['sha256'])==set(['main.py']+[k for k in rec['sha256'] if k.startswith('results/')]) and len(rec['sha256'])==2,
                  name+' 包含入口与权重')
            for rel,digest in rec['sha256'].items():
                check(hashlib.sha256((path.parent/rel).read_bytes()).hexdigest()==digest.lower(),name+' '+rel+' 与测试记录相符')
            result=rec['test']['results'][0]
            scores=re.search(r'[(]MAPE[)]为\s*([0-9.]+).*[(]MAE[)]为\s*([0-9.]+)',result['result'])
            check(scores is not None and float(scores[1])>0 and float(scores[2])>0,name+' 从平台原文读取两项误差')
            if 'mape' in rec or 'mae' in rec:
                check(float(scores[1])==rec['mape'] and float(scores[2])==rec['mae'],name+' 平台原文与指标相符')
            out[name]=dict(mape=float(scores[1])*100,mae=float(scores[2]),source='系统测试记录',duration=result['duration'])
    check(set(out)==set(ORDER),'十个版本都有平台记录')
    return out

def compare_scores(model,scores):
    version=11 if model in ORDER[:4] else (18 if model.startswith('V18') else int(model[1:]))
    source=read(ROOT/DIRECTORIES[version]/'results'/'summary.csv')
    if version==11:
        row=next(r for r in source if r['model']==model)
        get=lambda stage,k:float(row[stage+'_'+k])
    else:
        label={'V18-A':'末日平盘','V18-B':'末日平盘+连续三跌'}.get(model,model)
        filtered={r['phase']:r for r in source if r['model']==label and r.get('group','all')=='all'
                  and not (version==14 and r['phase']=='rolling' and r['weight']!='fold')}
        get=lambda stage,k:float(filtered[stage][k])
    for phase,tag in [('rolling','八折滚动'),('replay','末段回放')]:
        vals=[get(phase,k) for k in ('mae','mape_pct','rmse')]
        check(np.allclose(vals,scores[tag],rtol=0,atol=1e-12),model+' '+tag+' MAE / MAPE / RMSE 三项与原表相符')

def main():
    REPORT.mkdir(exist_ok=True)
    price=np.load(DATA/'train_data.npy',allow_pickle=False)
    check(price.shape==(1999,) and np.isfinite(price).all() and price.min()>0,'价格长度、正值和有限性')
    windows=np.arange(400,1984)
    ftable=read(DATA/'本地实验'/'folds.csv')
    fold=np.concatenate([np.repeat(int(r['fold']),int(r['stop_exclusive'])-int(r['start'])) for r in ftable])
    check(np.array_equal(np.concatenate([np.arange(int(r['start']),int(r['stop_exclusive'])) for r in ftable]),windows)
          and all(int(r['train_rows'])==int(r['start']) for r in ftable),'折号、训练边界和测试区间连续')
    truth=price[windows+14];last=price[windows+13]
    day=(last-price[windows+12])/price[windows+12]
    move=last/price[windows+10]-1
    group=np.where(day>.09,'jump',np.where(np.abs(move)>.05,'swing','ordinary'))
    files={}
    for n in (11,17,18):
        rows=read(ROOT/DIRECTORIES[n]/'results'/'predictions.csv')
        files[n]=rows
        for key,ref in [('window',windows),('fold',fold),('actual',truth),('last',last)]:
            check(np.array_equal(arr(rows,key),ref),f'V{n} 逐窗记录 {key} 对齐')
        if n!=18:
            check(np.array_equal(arr(rows,'group',str),group),f'V{n} 三叶节点分组')
        if n>11:
            check(np.array_equal(arr(rows,'V5'),arr(files[11],'V5')),f'V{n} 与原始 V5 逐窗基线一致')
    pred={m:arr(files[11],m) for m in ORDER[:4]}
    pred.update({m:arr(files[17],m) for m in ORDER[4:8]})
    pred['V18-A']=arr(files[18],'末日平盘')
    pred['V18-B']=arr(files[18],'末日平盘+连续三跌')
    leaves=arr(files[18],'leaf',str)
    names=['大涨延续','三日波动','末日平盘','连续三跌','单日急跌','沿用末价']
    down=(np.diff(price[windows[:,None]+np.arange(10,14)],axis=1)<0).all(1)
    check(np.array_equal(leaves,np.select([day>.09,abs(move)>.05,day==0,down,day<=-.03+1e-12],names[:5],default=names[5])),
          '额外规则的优先级与原始记录一致')
    check(np.array_equal(pred['V11'][group!='swing'],pred['V5'][group!='swing']),'V11 仅替换三日波动')
    check(np.array_equal(pred['V17'][group!='ordinary'],pred['V5'][group!='ordinary']),'V17 仅替换普通窗口')
    check(np.array_equal(np.where(group=='ordinary',pred['V17'],pred['V11']),pred['V16']),'四组消融来自同一组可分离的分支')
    check(np.array_equal(pred['V18-A'][leaves!='末日平盘'],pred['V5'][leaves!='末日平盘']),'V18-A 只改平盘')
    check(np.array_equal(pred['V18-B'][leaves!='连续三跌'],pred['V18-A'][leaves!='连续三跌']),'V18-B 相对 A 只改连续三跌')
    mo=records()
    scores=[]; details=[]; risks=[]; instances=[]
    baseerr=np.abs(truth-pred['V5'])
    for name,q in pred.items():
        check(np.isfinite(q).all() and q.min()>0,name+' 预测值有限且为正')
        e=abs(q-truth); ap=e/truth*100; diff=baseerr-e
        def metric(mask):
            return np.array([e[mask].mean(),ap[mask].mean(),np.sqrt((e[mask]**2).mean())])
        bystage={}
        for label,folds in STAGES.items():
            mask=np.isin(fold,list(folds))
            mae,mape,rmse=bystage[label]=np.mean([metric(fold==k) for k in folds],axis=0) if label=='八折滚动' else metric(mask)
            scores.append(dict(版本=name,时段=label,样本数=mask.sum(),本地MAE=mae,本地MAPE百分数=mape,本地RMSE=rmse,
                      Mo_MAE=mo[name]['mae'],Mo_MAPE百分数=round(mo[name]['mape'],5),平台记录=mo[name]['source']))
        compare_scores(name,bystage)
        for label,mask in [('全部',fold>0),('大涨',group=='jump'),('波动',group=='swing'),('普通',group=='ordinary')]:
            gain=100*diff/truth
            details.append(dict(版本=name,分组=label,窗口数=mask.sum(),平均绝对百分比误差=ap[mask].mean(),
                较V5更准=(diff[mask]>0).sum(),较V5更差=(diff[mask]<0).sum(),持平=(diff[mask]==0).sum(),
                组内MAPE降幅百分点=gain[mask].mean(),对全部MAPE贡献百分点=gain[mask].sum()/len(fold)))
        for label,mask in [('全部',fold>0),('滚动逐窗',fold<=8),('回放',fold==9)]:
            part=ap[mask]
            n=int(np.ceil(len(part)*.05))
            risks.append(dict(版本=name,阶段=label,样本数=len(part),中位绝对百分比误差=np.median(part),
                P95绝对百分比误差=np.percentile(part,95),最大百分比误差=part.max(),最差组窗口数=n,
                最差组占全部百分比误差的比例百分数=np.sort(part)[-n:].sum()/part.sum()*100))
        for i in np.argsort(-ap,kind='stable')[:10]:
            instances.append(dict(版本=name,窗口=windows[i],折=fold[i],分支=leaves[i],末价=last[i],实际值=truth[i],预测值=q[i],绝对百分比误差=ap[i]))
    check(np.array_equal(price,np.rint(price*100)/100),'收盘价按分存储无精度损失')
    pack=dict(versions=ORDER,prices=np.rint(price*100).astype(int).tolist(),fold=fold.tolist(),
              state=[names.index(v) for v in leaves],pred={m:q.tolist() for m,q in pred.items()},mo=mo,checks=len(CHECKS))
    template=(HERE/'界面模板.html').read_text(encoding='utf-8')
    out=template.replace('/*DATA*/null',json.dumps(pack,ensure_ascii=False,separators=(',',':')))
    if out==template: raise ValueError('找不到页面数据插入点')
    (HERE/'A股预测评估与回放.html').write_text(out, encoding='utf-8')
    write('版本比较.csv',scores)
    write('分支贡献.csv',details)
    write('大误差统计.csv',risks)
    write('各版本误差最大的10个窗口.csv',instances)
    (REPORT/'一致性检查.txt').write_text(f'共通过 {len(CHECKS)} 项数据核对。以下只核验已保存的记录与文件。\n'+'\n'.join(f'{i:02d}  {s}' for i,s in enumerate(CHECKS,1)),encoding='utf-8-sig')
    print('核对通过',len(CHECKS),'项。输出',len(pred),'个版本，每版',len(windows),'个窗口。')
    for r in risks:
        if r['阶段']=='全部' and r['版本'] in ['V5','V16']: print(r)

if __name__=='__main__':
    main()
