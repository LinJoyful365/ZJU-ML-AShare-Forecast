"""将图表按编号收录成带书签与可点击目录的离线图册。"""
from common import *
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
for k,file in [('ms','msyh'),('bd','msyhbd')]:
    fm.registerFont(TTFont(k,f'C:/Windows/Fonts/{file}.ttc',subfontIndex=0))
out=HERE/'output'/'pdf'
out.mkdir(parents=True,exist_ok=True)
pages=sorted(FIG.glob('[0-9][0-9]_*.png'))
assert [int(p.name[:2]) for p in pages]==list(range(1,26))
W,H=1008,612
c=Canvas(str(out/'模型可解释性分析.pdf'),pagesize=(W,H),pageCompression=1)
c.setTitle('A 股预测 | 模型可解释性分析');c.setAuthor('A 股预测课程项目')
ink='#142E48';muted='#496076';teal='#007B76';red='#BD4627'
def tx(x,y,txt,sz=13,col=ink,bd=False):
    font='bd' if bd else 'ms'
    assert x+fm.stringWidth(txt,font,sz)<W-32,txt
    c.setFillColor(HexColor(col));c.setFont(font,sz);c.drawString(x,H-y,txt)
def rule(y):
    c.setLineWidth(.75);c.setStrokeColor(HexColor('#D0DEE9'));c.line(51,H-y,955,H-y)
def mark(key,name):
    c.bookmarkPage(key);c.addOutlineEntry(name,key,0)
mark('index','分析摘要与目录')
tx(51,48,'A 股预测      /      本地时序评估                                    1,584 个窗口      ·      9 种模型      ·      6 个案例',14,teal,True)
tx(49,112,'模型可解释性分析',37,ink,True)
tx(51,153,'用过去 14 天收盘价预测次日价格。哪些输入改变了结果，哪些改变真正减少了误差？',16,muted)
rule(182)
for h,(k,t,u) in enumerate([
    ('86.65%','V5 降幅集中在大涨窗口','15 个窗口贡献了相对末日价的大部分 MAPE 降幅，另有 1,189 个窗口直接沿用末日价。'),
    ('72.40%','Transformer 的遮挡影响集中在末次收益','末位平均注意力只有 10.86%。把末次收益置零后，输出变化远大于遮挡其余任意一天的平均影响。'),
    ('81.08%','V16 在普通窗口频繁预测下跌','实际下跌比例为 52.06%。零输入预测均值偏负，历史输入平均向上修正，但多数预测仍低于末价。')]):
    y=232+h*88
    tx(51,y+14,k,25,teal if h!=2 else red,True);tx(222,y,t,16,ink,True);tx(222,y+27,u,12.5,muted)
rule(456)
for h,(n,name) in enumerate([(1,'01—03   规则与误差'),(4,'04—07   传统模型'),(8,'08—11   TreeSHAP'),(12,'12—17   时间与注意力'),(18,'18—19   V16 分解'),(20,'20—25   窗口复盘')]):
    x=51+308*(h%3);y=495+34*(h//3)
    tx(x,y,name,13,teal,True);c.linkAbsolute('',f'p{n}',(x,H-y-6,x+226,H-y+20),thickness=0)
tx(51,580,'点击上方目录可跳转。XGBoost 采用同配置重建，末段回放已被查看过。所有数字仅描述这批本地窗口。',11,muted)
c.showPage()
mark('guide','数据、方法与复现范围')
tx(51,43,'A 股预测     /     阅读说明',13,teal,True)
tx(51,96,'如何核对图中的数字',27,ink,True)
for h,(tag,s1,s2) in enumerate([
    ('时间顺序','前 400 个窗口用于初始训练，之后每折只用更早的窗口拟合。前八折共 1,187 个，第九折回放 397 个。','r1 对应第 1 至 2 天，r13 对应第 13 至 14 天。相邻窗口重叠，合并结果按窗口等权统计。'),
    ('误差与贡献','单窗 APE 为预测价格与实际价格之差的绝对值除以实际价格，再乘 100%。MAPE 为各窗口 APE 均值。','分支对总降幅的贡献等于组内 APE 降幅之和除以全部窗口数。0.01 个百分点相当于从 2.01% 降到 2.00%。'),
    ('模型归因','岭回归用标准化输入乘系数。TreeSHAP 将树输出拆成基准和各特征贡献。积分梯度沿零收益到实际输入的路径积分。','这三项的加和误差均小于 0.000002 个百分点。遮挡会重算相关特征和分支，因此遮挡量之间不具有可加性。'),
    ('复现范围','其余八个模型与原价格记录的最大偏差小于 0.000001 元。XGB 重建平均绝对偏差为 0.00953 元，最大为 0.13204 元。','原记录 XGB 的 MAPE 为 2.04158%，重建为 2.04300%。图中所有 XGB 结果与 SHAP 均对应重建模型。'),
    ('案例读法','前四例从 V5 和七个学习模型中依次选取，遇到重复取下一名。另选波动分支差异最大与普通分支修正接近中位数的窗口。','瀑布图从基准出发，逐项加上前五个贡献和其余贡献之和。下方表格展示通用 Transformer 的积分梯度和注意力。')]):
    y=157+89*h;rule(y-30);tx(51,y+11,tag,14,teal,True);tx(170,y,s1,12.3);tx(170,y+25,s2,12.3,muted)
tx(51,580,'图中模型依据既有配置重建。结果用于解释模型行为，不能据此判断未来表现或推断价格变化原因。',11,muted)
c.showPage()
for j,page in enumerate(pages,1):
    mark(f'p{j}',page.stem.replace('_','  '))
    c.drawImage(str(page),0,0,W,H)
    c.linkAbsolute('','index',(0,H-55,320,H),thickness=0)
    c.showPage()
c.save()
