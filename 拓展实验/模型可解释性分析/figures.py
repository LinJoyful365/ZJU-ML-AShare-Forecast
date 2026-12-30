"""按已有的逐折结果重画全部分析图，Windows 微软雅黑。"""
from details import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as CM
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import rankdata
ink='#142E48';muted='#496076';teal='#007B76';blue='#2867A3';red='#C45033';line='#D8E3EA'
seq=CM.from_list('seq',['#F2F7FA','#ACDEDC','#258E94','#123B59'])
div=CM.from_list('div',[blue,'#F6F9FA',red])
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.edgecolor':line,'xtick.color':muted,'ytick.color':ink,'axes.labelcolor':muted,'text.color':ink,
    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'grid.color':line,'grid.linewidth':.65})
d,ys,occ,ig,att=load_data()
T='Transformer';K=KIND[-1];rr=[f'r{i}' for i in range(1,14)]
features=np.array(FEAT)
def title(n,topic,name,sub):
    f=plt.figure(figsize=(14,8.5),dpi=150)
    f.text(.05,.939,'A 股预测     /     '+topic,fontsize=12,color=teal,weight='bold')
    f.text(.95,.939,f'图   {n:02d}',ha='right',color=muted,fontsize=12)
    f.text(.05,.856,name,fontsize=23,weight='bold')
    f.text(.05,.799,sub,fontsize=12,color=muted)
    f.num=n
    return f
def finish(f,name,note):
    f.add_artist(Line2D([.05,.95],[.094]*2,color=line,lw=1))
    f.text(.05,.043,note,color=muted,fontsize=10.6)
    f.savefig(FIG/f'{f.num:02d}_{name}.png',facecolor='white')
    plt.close(f)
    print(f.num,name,flush=True)
def pane(f,box,head='',grid=''):
    a=f.add_axes(box)
    if head:a.set_title(head,loc='left',fontsize=13,pad=12,weight='bold')
    if grid:a.grid(axis=grid)
    return a
def heat(a,z,xs,labels,fmt='.1f',limit=None,dual=False,sz=11):
    z=np.array(z);cap=limit or abs(z).max()
    a.imshow(z,aspect='auto',cmap=div if dual else seq,vmin=-cap if dual else 0,vmax=cap)
    a.set_xticks(range(len(xs)),xs);a.set_yticks(range(len(labels)),labels)
    a.tick_params(length=0,pad=8)
    for (r,c),v in np.ndenumerate(z):
        a.text(c,r,format(v,fmt),color='white' if abs(v)>.57*cap else ink,fontsize=sz,ha='center',va='center')
    for i in np.arange(.5,len(labels)-1):a.axhline(i,color='white',lw=1)
    for i in np.arange(.5,len(xs)-1):a.axvline(i,color='white',lw=1)
def ranking(a,v,n,color,fmt='.2f'):
    j=np.argsort(-v)[:n]
    a.barh(range(n),v[j],height=.6,color=color)
    a.set_yticks(range(n),features[j]);a.invert_yaxis()
    a.set_xlim(0,v.max()*1.24)
    for r,t in enumerate(v[j]):a.text(t+v.max()*.02,r,format(t,fmt),va='center',fontsize=10)
def paths():
    f=title(1,'分支规则','V5 在四分之三的窗口中沿用末日价','按顺序判断。单日大涨优先，剩余样本才检查三日累计涨跌幅。修正幅度随各折训练数据变化。')
    for j,(test,action,rate,score) in enumerate(zip(['末日涨幅 > 9%','三日涨跌幅绝对值 > 5%','其余窗口'],
        ['沿涨势上调','逆三日方向修正','沿用末日价'],['+2.94% 至 +4.06%','幅度 0.12% 至 0.20%','修正 0.00%'],[3.39881,2.54745,1.81332])):
        x=.052+j*.31; col=[red,blue,teal][j];num=(GROUP==j).sum()
        f.add_artist(Rectangle((x,.72),.271,.007,fc=col))
        for y,txt,sz,b,c in [(.66,f'0{j+1}   {LABEL[j]}',16,1,col),(.582,test,13,0,ink),(.48,f'{num:,}  /  {num/N:.2%}',23,1,ink),
            (.378,action,15,1,col),(.319,rate,12,0,muted),(.192,f'组内 MAPE    {score:.3f}%',14,1,ink)]:
            f.text(x,y,txt,fontsize=sz,weight='bold' if b else 'normal',color=c)
    finish(f,'V5决策路径','共 1,584 个窗口。末日涨幅用第 13 至 14 天计算，三日累计涨跌幅用第 11 至 14 天计算。阈值均为严格大于。')
    f=title(2,'分支贡献','15 个大涨窗口贡献了 V5 总降幅的 86.65%','按全部 1,584 个窗口分摊 MAPE 降幅，单位为百分点。各分支贡献相加即为两种模型的整体差值。')
    rows=read(TABLE/'11_分支贡献.csv')
    for h in range(2):
        a=pane(f,[.138+h*.464,.28,.33,.378],['V5 相对末日价','V16 相对 V5'][h],'x')
        sub=rows[3*h:3*h+3];val=arr(sub,'对整体MAPE降幅贡献')
        a.barh(range(3),val,color=[red,blue,teal],height=.47)
        a.set_yticks(range(3),LABEL);a.invert_yaxis();a.set_xlim(0,.024);a.set_xticks(np.arange(0,.021,.005))
        for j,v in enumerate(val):a.text(v+.00045,j,f'{v:.5f}',va='center',fontsize=11)
        f.text(.138+h*.464,.166,f'合计下降  {sum(val):.5f}  个百分点',color=teal,fontsize=14,weight='bold')
    finish(f,'分支贡献','V5 在大涨组 12 次更准、3 次更差。V16 在普通组 585 次更准、604 次更差，单次误差的变化幅度也会影响平均值。')
    f=title(3,'误差对照','大涨组中 V5 与 Transformer 的差距最大','绝对百分比误差均值 MAPE（%），越低越好。前八折为滚动评估，末折为已查看过的回放。')
    g=['合并','滚动','回放',*LABEL]
    data=[[metric(Y[WIN][MASKS[l]],p[MASKS[l]])[1] for l in g] for p in [P[WIN],*[asprice(ys[m]) for m in NAMES]]]
    heat(pane(f,[.185,.185,.75,.55]),data,[f'{l}  {MASKS[l].sum()}' for l in g],['末日价',*NAMES],'.4f')
    finish(f,'各组误差','每列按该列窗口等权汇总。单日大涨只有 15 个窗口。图册中 XGB 一律指同配置重建的 XGBoost。')
def trad():
    imp=d['imp'][:8]
    f=title(4,'线性模型','岭回归对 r3、r13 和三日均线偏离的系数较大','八个滚动折，按系数绝对值均值取前 12 项。柱为带符号的系数均值，圆点为各折结果。')
    a=pane(f,[.185,.18,.745,.56],grid='x')
    j=np.argsort(-abs(imp[:,0]).mean(0))[:12];v=imp[:,0,j].mean(0)
    a.barh(range(12),v,height=.56,color=np.where(v>0,teal,red),alpha=.8)
    a.scatter(imp[:,0,j],np.tile(np.arange(12),(8,1)),s=19,facecolors=ink,edgecolors='white',lw=.38,zorder=5)
    a.set_yticks(range(12),features[j]);a.invert_yaxis();a.axvline(0,color=ink,lw=.9)
    finish(f,'岭回归系数','系数表示该特征增加一个训练集标准差、其他列保持固定时预测收益变化的百分点。均线偏离按均价除以末价再减 1 计算。')
    f=title(5,'树模型','两种树模型都把 13 日动量排在首位','八个滚动折等权平均，列出前 10 项。数值是各模型内部归一化后的占比（%）。')
    for h,name in enumerate(['随机森林  /  不纯度降幅','XGBoost 重建  /  平均增益']):
        ranking(pane(f,[.16+h*.47,.172,.307,.52],name,'x'),imp[:,h+1].mean(0)*100,10,[teal,blue][h])
    finish(f,'树模型原生重要性','这两种指标描述训练时的分裂选择。变量高度相关时，同一段历史信息可以通过不同变量进入决策树。')
    p=d['perm'][:8,:,:,:,1].mean((0,3)).T
    f=title(6,'分块置换','单列置换后，误差变化的方向因模型而异','八折平均 MAPE 增量（百分点）。橙色表示置换后误差上升，蓝色表示下降，两幅图共用色标。')
    for h,s in enumerate([slice(0,16),slice(16,31)]):
        a=pane(f,[.163+.469*h,.178,.307,.573]);heat(a,p[s],ML,features[s],'+.4f',abs(p[:31]).max(),True,10)
        a.tick_params(labelsize=10)
    finish(f,'单列置换','每折将连续 20 个窗口组成块，尾块保留，折内随机重排 16 次。负值仅表示本次扰动降低了评估误差。')
    f=title(7,'分块置换','打乱动量组后，XGB 的误差变化在两段中反向','组内特征使用相同的块排列。表中为 MAPE 增量（百分点），橙色为上升，蓝色为下降。')
    for h,z in enumerate([p[31:],d['perm'][8,:,31:,:,1].mean(2).T]):
        heat(pane(f,[.136+.467*h,.215,.34,.467],['滚动  /  八折等权','回放  /  第九折'][h]),z,ML,FAMILY,'+.5f',.016,True)
    finish(f,'分组置换','单列置换与整组置换都可能破坏原有变量之间的关系。阶段差异提示，训练时常用的变量未必带来稳定的样本外收益。')

def shap():
    phi=d['phi'];rank=abs(phi).mean(0);j=np.argsort(-rank)[:10]
    f=title(8,'XGBoost 重建    /    TreeSHAP','r1、r6 和五日均线偏离的平均绝对贡献最大','按 1,584 个窗口的平均绝对 SHAP 值排序。贡献单位为预测收益率的百分点，正值上调预测，负值下调。')
    ranking(pane(f,[.162,.18,.264,.514],'平均绝对贡献','x'),rank,10,teal,'.4f')
    a=pane(f,[.508,.18,.442,.514],'单个窗口中的贡献分布','y')
    a.axvline(0,c=ink,lw=.75);a.set_yticks(range(10),['']*10)
    rng=np.random.default_rng(27)
    for k,c in enumerate(j):
        v=phi[:,c];b=np.round(v/.009)
        offsets=np.zeros(N)
        for num in np.unique(b):
            ids=rng.permutation(np.flatnonzero(b==num));offsets[ids]=np.arange(len(ids))-(len(ids)-1)/2
        a.scatter(v,k+.40*offsets/max(abs(offsets)),c=rankdata(F[WIN,c])/N,s=5,cmap=div,lw=0,alpha=.74)
    a.set_ylim(9.6,-.6)
    finish(f,'SHAP排序与蜂群','右图与左图同行对应。蓝色表示该特征在样本中的取值较低，橙色表示较高。每点对应一个窗口，纵向堆叠显示密度。')
    f=title(9,'XGBoost 重建    /    行情差异','大涨组中，末次收益 r13 的平均绝对贡献升至首位','各组平均绝对 SHAP 值（百分点）。选取全体前九项和三个分组各自的第一名，按全体排序。')
    idx=sorted(set(j[:9])|{abs(phi[GROUP==h]).mean(0).argmax() for h in range(3)},key=lambda i:-rank[i])
    heat(pane(f,[.183,.18,.748,.553]),[ [abs(phi[MASKS[l],c]).mean() for l in MASKS] for c in idx],list(MASKS),features[idx],'.4f')
    finish(f,'SHAP分组','滚动和回放按时间划分，右侧三列按 V5 路径划分。大涨组的均值只来自 15 个样本。')
    f=title(10,'XGBoost 重建    /    依赖图','特征值相近时，单项贡献仍有差别','横轴为特征值（%），纵轴为 SHAP 值（百分点）。青色点为窗口，深色线连接 15 个等频组的中位数。')
    for pos,c in enumerate([0,5,18,30]):
        a=pane(f,[.105+.467*(pos%2),.505-.337*(pos//2),.372,.194],FEAT[c],'y')
        x=100*F[WIN,c];v=phi[:,c]
        a.axhline(0,c=muted,lw=.6);a.scatter(x,v,c=teal,alpha=.24,lw=0,s=9)
        bins=np.array_split(x.argsort(),15)
        a.plot([np.median(x[b]) for b in bins],[np.median(v[b]) for b in bins],'-o',ms=3,c=ink)
    finish(f,'SHAP依赖图','各折树结构与其余特征都会影响同一列的贡献。保留全部极端值，各面板坐标范围不同。')
    f=title(11,'规则与特征    /    三日动量','三日涨幅超过 5% 时，V5 下调预测，XGB 的动量贡献仍可为正','排除优先触发的大涨窗口。横轴为三日累计涨跌（%），虚线标示 ±5%。展示 ±12% 内的样本。')
    x=F[WIN,13]*100;ok=(GROUP!=0)&(abs(x)<=12)
    for h,v in enumerate([ys['V5'],phi[:,13]]):
        a=pane(f,[.102+h*.468,.238,.377,.443],['V5 预测修正（%）','XGB 三日动量的 SHAP 值（百分点）'][h],'y')
        for p in [-5,5]:a.axvline(p,c=red,ls='--')
        a.axhline(0,c=ink,lw=.7)
        a.scatter(x[ok],v[ok],c=np.where(GROUP[ok]==2,teal,blue),s=12,alpha=.45,lw=0)
        a.set_xlim(-12,12);a.set_xticks([-10,-5,0,5,10]);a.set_xlabel('三日累计涨跌（%）',labelpad=8)
    finish(f,'三日动量阈值',f'图中共 {ok.sum():,} 个窗口。两图分别展示完整规则输出和单项贡献，均值差异不能识别因果效应。')
def timeplots():
    f=title(12,'单日遮挡','Transformer 对末次变化最敏感，TCN 的峰值在 r7','固定第 14 天价格，每次只将一项收益置零，重新计算预测。行内按平均绝对变化归一化为百分数。')
    zz=np.stack([share(occ[m]) for m in NAMES])
    heat(pane(f,[.166,.19,.776,.53]),zz,rr,NAMES,limit=55)
    finish(f,'逐日遮挡','r1 是最早一天，r13 是最近一天。色深在 55% 饱和，数值显示实际占比。V5 和 V16 遮挡后会重新选择分支。')
    f=title(13,'时间区间','GRU 的近期占比为 80.5%，TCN 只有 20.8%','按每个时间段汇总单日遮挡占比。前两个区间各含 5 次变化，最后一个区间含 3 次。')
    a=pane(f,[.166,.185,.768,.495]);base=np.zeros(len(NAMES))
    for h,(s,l,c) in enumerate(zip([slice(0,5),slice(5,10),slice(10,None)],['早期   r1 至 r5','中期   r6 至 r10','近期   r11 至 r13'],['#B7D6E7',blue,teal])):
        v=zz[:,s].sum(1);a.barh(range(len(NAMES)),v,left=base,color=c,height=.71,label=l)
        for idx,w in enumerate(v):
            if w>3:a.text(base[idx]+w/2,idx,f'{w:.1f}',ha='center',va='center',color='white' if h else ink,fontsize=10)
        base+=v
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.03),ncol=3,frameon=False)
    a.set_xlim(0,100);a.set_yticks(range(len(NAMES)),NAMES);a.invert_yaxis()
    finish(f,'早中近期','各段占比之和为 100%，数字经过四舍五入。占比只描述模型内部的相对分布，无法据此判断哪个模型误差更小。')
    f=title(14,'积分梯度    /    IG','沿零收益到实际输入的路径，四类网络呈现不同的时间分布','预测收益与零输入输出之差，按沿途梯度分摊至 13 天。先平均三种子的带符号贡献，再汇总绝对值占比（%）。')
    profiles=[share(ig[m][GROUP==2 if m==K else FOLD>0]) for m in KIND]
    heat(pane(f,[.183,.25,.76,.411]),profiles,rr,[*KIND[:4],'V16 普通分支'])
    finish(f,'积分梯度','前四行使用全部 1,584 个窗口。末行只用 1,189 个普通窗口，固定分支后计算，乘以 0.9 不改变相对占比。')
    f=title(15,'Transformer    /    自注意力','同一模型的三个注意力头，对末位的分配差别很大','固定第九折、种子 42，平均 397 个窗口。横轴为被关注的位置，纵轴为查询位置，方框标出输出读取的最后一行。')
    mats=d[T+'_att'][FOLD==9,1].mean(0)*100
    for h,A in enumerate(mats):
        a=pane(f,[.069+h*.305,.26,.258,.425],f'头 {h+1}     末格 {A[-1,-1]:.2f}%')
        im=a.imshow(A,cmap=seq,vmin=0,vmax=20)
        a.set_xticks(np.arange(0,13,2),rr[::2]);a.set_yticks(np.arange(0,13,2),rr[::2]);a.tick_params(labelsize=9)
        a.add_patch(Rectangle((-.47,11.53),12.94,.94,ec=red,fc='none',lw=1.7))
    cb=f.colorbar(im,cax=f.add_axes([.324,.174,.352,.018]),orientation='horizontal');cb.set_ticks([0,5,10,15,20],labels=['0%','5%','10%','15%','20%'])
    finish(f,'三头注意力矩阵','每行权重和为 100%。注意力头的编号只在同一组权重内部有意义，跨折或跨种子比较采用头均值。')
    f=title(16,'Transformer    /    分组与种子','大涨窗口中，末位注意力均值由普通组的 9.3% 升至 43.5%','上图按行情分组，下图按随机种子分组。每行是末查询对 13 个位置的平均注意力（%），各图独立着色。')
    heat(pane(f,[.155,.528,.789,.177]),[share(att[T][GROUP==j]) for j in range(3)],rr,LABEL)
    heat(pane(f,[.155,.19,.789,.177]),[share(d[T+'_att'][:,j,:,-1].mean(1)) for j in range(3)],rr,[f'种子 {s}' for s in SEEDS])
    finish(f,'注意力分组与种子','上图对三个头和三个种子取均值。下图对每个种子的三个头和所有窗口取均值，种子间差异不能视为独立样本误差。')
    f=title(17,'Transformer    /    交叉核验','末位注意力为 10.86%，遮挡影响却占 72.40%','注意力记录信息混合的权重。积分梯度分解相对基准的变化。遮挡衡量将一天的收益归零后输出改变多少。')
    for i,(obj,l,c) in enumerate([(att,'注意力',blue),(ig,'积分梯度',teal),(occ,'遮挡',red)]):
        a=pane(f,[.096+i*.299,.246,.25,.427],l,'y')
        v=share(obj[T]);a.bar(range(1,14),v,color=c,width=.75)
        a.set_ylim(0,84);a.set_xticks(range(1,14,2),rr[::2]);a.tick_params(labelsize=9)
        a.text(13,v[-1]+3,f'{v[-1]:.2f}%',ha='center',weight='bold',color=c)
    f.text(.5,.143,'13 个位置的秩相关       注意力与遮挡   0.401                 积分梯度与遮挡   0.725',ha='center',fontsize=12)
    finish(f,'注意力与实际影响','三幅图都按各自方法归一化为 100%。模型还存在残差连接、值向量和非线性变换，注意力大小无法直接替代输出贡献。')

def bias():
    f=title(18,'V16    /    普通窗口','9 折的零输入预测均为负，历史信息平均向上修正','仅分析普通分支，所有结果已乘 0.9。每行从零输入输出出发，加入历史输入的积分梯度总和，到达该折平均预测。')
    rows=[r for r in read(TABLE/'16_普通窗口逐折方向拆解.csv') if r['模型'].startswith('V16') and r['范围'].startswith('第')]
    a=pane(f,[.115,.186,.466,.513],grid='x')
    x=arr(rows,'零基准');y=arr(rows,'预测收益率')
    a.hlines(range(9),x,y,color='#AACACB',lw=4,zorder=0)
    a.scatter(x,range(9),s=67,c=red,label='零输入');a.scatter(y,range(9),s=67,c=teal,label='实际输入')
    a.set_yticks(range(9),[r['范围'] for r in rows]);a.set_xlim(-.31,.01);a.invert_yaxis()
    a.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1),ncol=2)
    a.set_xlabel('预测收益（%）')
    for i,(u,v,c) in enumerate([('零输入平均预测','-0.2322%',red),('输入贡献均值','+0.0956 个百分点',teal),('普通窗口平均预测','-0.1366%',ink)]):
        f.text(.665,.674-.18*i,u,fontsize=13,color=muted)
        f.text(.665,.598-.18*i,v,fontsize=20,weight='bold',color=c)
    finish(f,'V16负修正','1,189 个普通窗口中有 871 个被历史输入向上修正，其中 646 个修正后仍为负。零输入输出包含网络参数和位置编码的作用。')
    f=title(19,'V16    /    方向与幅度','普通窗口中，预测下跌的频率比实际高 29.02 个百分点','逐折统计预测收益小于零的比例与真实下跌比例。两种指标需要区分，预测为负并不等于低估了次日价格。')
    a=pane(f,[.093,.224,.832,.455],grid='y')
    for i,(k,c) in enumerate([('预测下跌数',blue),('实际下跌数',teal)]):
        v=100*arr(rows,k)/arr(rows,'窗口数')
        a.bar(np.arange(9)+.19*(2*i-1),v,color=c,width=.35,label=k[:4])
    a.set_ylim(0,100);a.set_ylabel('占普通窗口的比例（%）');a.set_xticks(range(9),[r['范围'] for r in rows])
    a.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=2)
    f.text(.5,.144,'合计      预测下跌  964 / 1,189  (81.08%)                 实际下跌  619 / 1,189  (52.06%)',ha='center',fontsize=12)
    finish(f,'V16方向频率','普通组平均实际收益为 -0.1480%，平均预测为 -0.1366%。预测下跌频繁与平均收益接近可以同时出现。')
def example():
    notes=['次日延续涨势，V5 上调约 4.04%，Transformer 只上调约 0.04%。',
        '同一大涨规则遇到次日反转。Transformer 的涨跌方向也错了，但调整幅度小，价格误差更低。',
        '次日价格从 21.57 降至 14.17。仅凭这段价格序列无法确定突变原因，训练标签截断也限制了极端样本的信息。',
        'V5 给出明显正修正，GRU 给出负修正。分歧按前八个模型的预测收益极差筛选，V16 仅列作对照。',
        '三日涨跌幅为 -5.00417%，刚好越过阈值。V5 上调，V16 的两个条件估计合并后给出下调。',
        'V5 沿用末日价，V16 小幅下调，实际价格上涨。此例按 V16 普通组修正的中位数选择。']
    for h,(l,t) in enumerate(cases(ys).items()):
        idx=WIN[t];g=GROUP[t];z=ys['V5'][t]
        f=title(20+h,'窗口复盘    /    '+LABEL[g],f'窗口 {idx}     {l}',
            f'第 {FOLD[t]} 折      末日涨跌 {R[idx,-1]*100:+.2f}%      三日累计 {F[idx,13]*100:+.5f}%      V5 修正 {z:+.3f}%      次日实际涨跌 {Z[idx]*100:+.2f}%')
        a=pane(f,[.09,.446,.328,.242],'14 天历史及次日实价（元）','y')
        a.plot(range(1,15),X[idx],'-o',c=blue,ms=4)
        a.plot([14,15],[P[idx],Y[idx]],'--o',c=red,ms=5)
        a.set_xticks([1,4,7,10,13,15]);a.tick_params(labelsize=9)
        a=pane(f,[.471,.417,.19,.28],'价格与绝对百分比误差')
        a.axis('off')
        for r,m in enumerate([*NAMES,'实际']):
            price=P[idx]*(1+ys[m][t]/100) if r<9 else Y[idx]
            c=teal if m in ['V5',T,'V16'] else (red if r==9 else ink)
            y=.945-.101*r
            a.text(0,y,m,color=c,fontsize=9.7);a.text(.664,y,f'{price:.3f}',ha='right',color=c,fontsize=9.7)
            if r<9:a.text(1.024,y,f'{abs(price/Y[idx]-1)*100:.2f}%',ha='right',fontsize=9.7,color=c)
        a=pane(f,[.772,.444,.171,.243],'XGB 重建 · SHAP','x')
        phi=d['phi'][t];s=np.argsort(-abs(phi));v=np.r_[phi[s[:5]],sum(phi[s[5:]])]
        start=d['phi_base'][t];pts=np.r_[start,start+np.cumsum(v)]
        span=np.ptp(pts)
        a.axvline(0,c=muted,lw=.6,ls='--')
        for i,w in enumerate(v):
            a.barh(i,w,left=pts[i],color=teal if w>=0 else red,height=.6)
            if i<5:a.plot([pts[i+1]]*2,[i+.3,i+.7],c=muted,lw=.8)
            a.text(pts[i+1]+np.sign(w)*.035*span,i,f'{w:+.3f}',ha='left' if w>=0 else 'right',va='center',fontsize=8.2)
        a.set_xlim(pts.min()-span*.51,pts.max()+span*.51)
        a.set_yticks(range(6),[*features[s[:5]],'其余 26 项']);a.invert_yaxis();a.tick_params(labelsize=8.4)
        f.text(.713,.379,f'基准 {start:+.3f}%    至    预测 {ys["XGB"][t]:+.3f}%',fontsize=10,color=muted)
        f.text(.052,.319,f'Transformer     零输入 {d[T+"_base"][t].mean():+.3f}%      加入历史后 {ys[T][t]:+.3f}%      下表按行独立着色',fontsize=11.2,weight='bold')
        for i,(v,l) in enumerate([(ig[T][t],'IG（百分点）'),(att[T][t]*100,'注意力（%）')]):
            a=pane(f,[.165,.237-i*.065,.775,.061])
            heat(a,[v],rr,[l],'+.3f' if i==0 else '.1f',dual=i==0,sz=9.5)
            a.tick_params(labelsize=9,pad=4)
            if not i:a.set_xticks([])
        finish(f,f'窗口{idx}',notes[h])
if __name__=='__main__':
    paths();trad();shap();timeplots();bias();example()
