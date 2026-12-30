"""生成两张汇总图与逐参数双指标曲线册。"""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.mplcache'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sensitivity import ROOT, OUT, BASE, LABELS, GRIDS, np
from diagnose import read

def setup():
    for fname in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/msyhbd.ttc']:
        if Path(fname).exists():font_manager.fontManager.addfont(fname)
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
        'pdf.fonttype':42,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelsize':11,'font.size':11,
        'axes.grid':False,'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':7,'ytick.major.pad':5})
setup()

ink='#132F46';muted='#476077';grid='#DFE7ED';blue='#006C88';red='#C05522';gray='#788998';paper='#FFFFFF'
D=read('curves')
S=read('best_single')
B=read('strategies')[0]
keys=list(GRIDS)
metric_name={'mape_pct':'MAPE','mae':'MAE'}
periods={'rolling':'八折滚动','replay':'末段回放'}
ticks={'jump':[5,6,7,8,9,10,11],'cap':[1,3,6,9,12],'prior':[0,2,4,6,8,10,12],
       'strength':[0,2,10,30,100,300,1000],'lag':[1,3,5,7,9,11,13],
       'swing':[1,3,5,7,9,12],'shrink':[0,150,400,600,800,1000],
       'gain':[-1,0,2,4,6,8,10],'reversal':[-1,-.5,0,.5,1]}
notes={
'jump':'把门槛从 9% 调至 9.1% 不改变这批样本的预测。回放低点由很少的事件决定。',
'cap':'只截断大涨样本的次日收益。八折低点在 8%，换到末段会增加两项误差。',
'prior':'先验是参与加权的假设收益率。八折与末段的 MAPE 最低点相隔 5.75 个百分点。',
'strength':'权重越大，预测越靠近 3.5% 先验。全量拟合时从 10 增至 100，大涨系数只改变约 0.0019 个百分点。',
'lag':'最大周期为 13 个交易日，对应 14 个收盘价。改变周期时仍保持累计波动阈值 5%。',
'swing':'八折的 MAPE 和 MAE 偏好的阈值不同。4.75% 附近的 MAPE 略低于原值，优势很小。',
'shrink':'数值越大，反转修正越接近零。75 附近的八折 MAPE 稍低于原值，末段偏好更弱的收缩。',
'gain':'只替换大涨分支输出，以同一固定系数预测各折。八折仅有 9 次触发，回放仅有 6 次。',
'reversal':'只替换波动分支输出。负值表示反转，正值表示延续。原 V5 的系数随训练前缀改变。'}
def unit(k):
    if k in ('strength','shrink'):return '个'
    if k=='lag':return '天'
    return '%'
def fmt(k,v):
    return f'{float(v):g}'+unit(k)
def title(k):
    return LABELS[k]+('（对数刻度）' if k=='strength' else '')
def baseval(k):
    return fmt(k,getattr(BASE,k)) if k in BASE._fields else '每折拟合'
def curve(k,metric,stage):
    rows=[r for r in D if r['key']==k]
    col=stage+'_'+metric
    return np.array([float(r['value']) for r in rows]),np.array([float(r[col]) for r in rows]),float(B[col])
def best(k,metric):
    return float(next(r['best'] for r in S if r['key']==k and r['metric']==metric))
def tx(k,x):
    return np.log1p(x) if k=='strength' else x
def xticks(ax,k):
    xx=ticks[k]
    ax.set_xticks(tx(k,np.array(xx)),[f'{i:g}' for i in xx])
    a,b=tx(k,np.asarray(GRIDS[k])[[0,-1]])
    ax.set_xlim(a-.025*(b-a),b+.025*(b-a))
    ax.tick_params(colors=muted,labelsize=9.3)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4,min_n_ticks=3))
    ax.grid(axis='y',color=grid,lw=.68)
    ax.set_axisbelow(True)
def item(ax,k,metric,stage,relative,mark=True):
    x,y,base=curve(k,metric,stage)
    color=blue if stage=='rolling' else red
    if relative:y=y-base
    x0=best(k,metric) if stage=='rolling' else x[y.argmin()]
    u=np.flatnonzero(x==x0)[0]
    ax.plot(tx(k,x),y,color=color,lw=1.85,marker='o',ms=2.6,markeredgewidth=0,
            solid_capstyle='round',zorder=4 if stage=='rolling' else 3)
    if mark:ax.scatter(tx(k,x[u]),y[u],color=color,edgecolor=paper,linewidth=1.05,s=65,zorder=6)
    return x0,y[u],base
def header(fig,number,title_text,desc):
    fig.text(.044,.968,'A 股预测     /     V5 参数敏感性分析',color=blue,weight='bold',fontsize=12,va='top')
    fig.text(.956,.968,number,ha='right',va='top',fontsize=11,color=muted)
    fig.text(.044,.927,title_text,weight='bold',color=ink,fontsize=22,va='top')
    fig.text(.044,.876,desc,color=muted,fontsize=11.5,va='top')
def footer(fig,left,right):
    fig.add_artist(Line2D([.044,.956],[.057,.057],transform=fig.transFigure,color=grid,lw=1))
    fig.text(.044,.031,left,fontsize=10.3,color=muted,va='center')
    fig.text(.956,.031,right,fontsize=10.3,color=muted,ha='right',va='center')
def overview(metric,page):
    fig=plt.figure(figsize=(16,12.7),facecolor=paper)
    label=metric_name[metric]
    units='百分点' if metric=='mape_pct' else '元'
    header(fig,f'{page:02d}   /   11',f'改变一个参数，{label} 会怎样变化？',
           f'纵轴为参数调整后的 {label} 减去同期 V5，单位为{units}。低于零表示改善。各图纵轴刻度不同，折线连接实际扫描点。')
    handles=[Line2D([],[],lw=2.5,c=blue,label='八折滚动  ·  1,187 窗'),Line2D([],[],lw=2.5,c=red,label='末段回放  ·  397 窗'),
             Line2D([],[],ls='--',c=gray,lw=1.5,label='V5 原参数'),Line2D([],[],ls='',marker='o',color=blue,ms=7,label='八折最低点')]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.037,.831),frameon=False,ncol=4,
               columnspacing=2.6,fontsize=11,labelcolor=ink)
    for i,k in enumerate(keys):
        r,c=divmod(i,3)
        x=.077+c*.3135
        y=.612-r*.252
        ax=fig.add_axes([x,y,.247,.147])
        fig.text(x-.022,y+.183,f'{i+1:02d}',fontsize=11.5,color=blue,weight='bold')
        fig.text(x+.003,y+.183,title(k),fontsize=13.4,weight='bold',color=ink)
        fig.text(x-.022,y+.159,f'原值  {baseval(k)}     八折最低点  {fmt(k,best(k,metric))}',color=muted,fontsize=10.4)
        xticks(ax,k)
        ax.axhline(0,c=gray,lw=1.15)
        if k in BASE._fields:ax.axvline(tx(k,getattr(BASE,k)),c=gray,ls='--',lw=1.15)
        item(ax,k,metric,'replay',True,False)
        item(ax,k,metric,'rolling',True)
        ax.margins(y=.13)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,_: '0' if abs(v)<1e-10 else f'{v:+.5f}'.rstrip('0').rstrip('.')))
    footer(fig,'01–07  每次调整一项超参数并重新拟合。08–09  用固定数值替换动态系数，单独诊断。','大涨伪样本数的横轴按 log(1 + n) 排布')
    return fig

def detail(i,k):
    fig=plt.figure(figsize=(14,10.7),facecolor=paper)
    desc='原值  '+baseval(k)+'      /      扫描  '+str(len(GRIDS[k]))+' 个点      /      横轴单位  '+unit(k)
    header(fig,f'{i+3:02d}   /   11',f'{i+1:02d}   {title(k)}',desc)
    for row,metric in enumerate(('mape_pct','mae')):
        for col,stage in enumerate(('rolling','replay')):
            x=.105+.466*col;y=.525-.342*row
            ax=fig.add_axes([x,y,.37,.22])
            xticks(ax,k)
            color=blue if col==0 else red
            x0,opt,base=item(ax,k,metric,stage,False)
            ax.axhline(base,c=gray,ls='--',lw=1.2)
            if k in BASE._fields:ax.axvline(tx(k,getattr(BASE,k)),ls=':',color=gray,lw=1.4)
            ax.margins(y=.13)
            suf='%' if not row else ''
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,_,sf=suf:f'{v:.6f}'.rstrip('0').rstrip('.')+sf))
            fig.text(x-.045,y+.278,periods[stage]+'    '+metric_name[metric],fontsize=14,color=ink,weight='bold')
            fig.text(x-.045,y+.247,
                f'V5  {base:.6f}{suf}      最低  {opt:.6f}{suf}     取值  {fmt(k,x0)}',fontsize=11.2,color=color)
    fig.text(.044,.103,notes[k],color=ink,fontsize=12.2,weight='bold')
    footer(fig,'虚横线为同期 V5 的实际误差，竖点线为原参数。两列分别标注本段最低点。','回放仅作对照，不用于选择参数')
    return fig

if __name__=='__main__':
    with PdfPages(ROOT/'V5参数敏感性曲线.pdf',metadata={'Title':'V5 参数敏感性曲线','Author':'本地回测'}) as pdf:
        for i,metric in enumerate(('mape_pct','mae'),1):
            fig=overview(metric,i)
            fig.savefig(ROOT/(metric_name[metric]+'敏感性.png'),dpi=175)
            pdf.savefig(fig);plt.close(fig)
        for i,k in enumerate(keys):
            fig=detail(i,k);pdf.savefig(fig);plt.close(fig)
    print('Saved 11 pages and two overview figures.')
