"""Build an executed research notebook and an offline HTML report in the Anaconda quant kernel."""
from pathlib import Path
import asyncio
import re
import sys

import nbformat as nb
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT=Path(__file__).resolve().parent
cells=[]


def md(s):
    cells.append(nb.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nb.v4.new_code_cell(s.strip()))




md("""
# 上涨衰竭后做空，值得为资金费改变进出时机吗？

**V7　·　币安 USDT 线性永续　·　五分钟决策　·　历史至 2026-12-13 UTC**

**18 个模拟账户，0 个通过开发验证，0 个通过全部历史验收。距离两项有效策略还差两项。** 2026 年八个账户净盈利，五个在联合压力下仍盈利。此前已经使用过两段历史，不能将它们称作新的独立盲测。所有账户均未接入交易系统。

|最关键的比较|发现|
|---|---|
|先预测费用|在 2026 年正确预测结算时点的异动候选中，使用历史溢价后，平均绝对误差从 6.31 降到 1.56 个基点。|
|再决定开仓|在同一批负费率预报上，等结算后做空，早期比提前进场多赚 2.241 个百分点，2026 年却少赚 1.626 个百分点。|
|单看平仓|2026 年衰竭做空提前退出，资金费改善 3.762 个百分点，价格损益减少 5.179 个百分点，最终少赚 1.379 个百分点。|
|核查方向与收益|冲高回落做空在早期盈利 3.356%，校正后 p 为 0.05076。2026 年只盈利 0.119%，联合压力下亏损 0.331%。|

[冻结研究协议](protocol.md)　·　[所有失败原因](output/final.csv)　·　[研究复核说明](README.md)　·　[已执行 Notebook](Review_v7.ipynb)

## 01　什么信息在决策时可见

沿用 V5 对指定微软 Qlib 数据集的[快照核验](../v5/snapshot_check.csv)和 V4 的[历史五分钟行情](../v4/prices/README.md)。新采集 [Binance 五分钟合约溢价指数档案](premium/README.md)并核对结算时刻。五分钟棒 t 收盘后决策，行情可用至 t 收盘，结算数据和溢价均最多使用 t−1 棒。三次已见结算形成两个相等的间隔，且为 1、2、4 或 8 小时才推算下次时点 E，过期即失效。

[交易所说明](https://www.binance.com/en/support/faq/detail/360033525031)列有费率计算、动态结算间隔和时间偏差。资金费为正时多方付给空方，负时相反。公共历史的[最终结算](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History)不提供每个历史决策瞬间看到的完整预估过程。使用[五分钟溢价指数](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Premium-Index-Kline-Data)构造代理，当前结算期间至少有三根完整溢价棒时，用最近三根均值外推余下部分。1 小时等权，其余按时间递增加权。合成均值加上限幅后的利率差，再按周期换算。[公式与假设](proxy7.py)未重建逐五秒样本、逐日个币上下限、历史公告或客户端延迟。

月档缺口通过官方日档新增 394,638 个观测。最终 174,374,362 个有量五分钟窗口中匹配 173,853,510 个，覆盖率 99.7013%，余下 520,852 个保留缺失。2026-06-29 仍有 864 个有量窗口无对应溢价。时钟稳定但溢价缺失或不足三根时使用上次费率。时钟未知时不主动规避结算。**统计前从未提前读取下一次费率作为输入。**

首次历史拟合的两个辅助分类标签误含有利资金费，已在首次账户回放前修正。第二版拟合后发现可补充的日档，保留所有先前版本，用补档后的统一面板从头训练。详见[修订记录](amendments.md)与[独立检查](audit/README.md)。
""")
code("""
from rules7 import *
from IPython.display import display,HTML
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
for f in [FROZEN,SETUP,VALID,TESTED,ROOT/"history_predictions.sha256",ROOT/"recent_predictions.sha256"]:
    verify(f)
def read(name,folder=OUT):
    return pd.read_csv(folder/(name+".csv"))
def table(headers,rows):
    display(HTML(pd.DataFrame(rows,columns=headers.split()).to_html(index=False,border=0,classes="audit")))
def fmt(x,n=3):
    return "—" if pd.isna(x) else f"{x:.{n}f}"
def pct(x):
    return "—" if pd.isna(x) else f"{x:+.3%}"
def rate(x):
    return "—" if pd.isna(x) else f"{x:.2%}"
def pt(x):
    return "—" if pd.isna(x) else f"{100*x:+.3f}" if abs(x)>=.000005 else "0.000"
def ci(l,h):
    return f"[{100*l:.3f}, {100*h:.3f}]"
def tag(x):
    return dict(test="2026",valid="验证",external="早期",case="案例")[x]
navy,red,teal,blue,grey="#173550","#b54739","#007d74","#517faa","#bccfdb"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
       "font.size":10,"figure.dpi":120,"axes.unicode_minus":False,"axes.titlecolor":navy,
       "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#c1cfd7","xtick.color":navy,"ytick.color":navy})
def grid(ax,d="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=d,color="#dee7eb",lw=.78)
v,e,t=[read(q).set_index("key",drop=False) for q in TAGS]
final=read("final")
assert not v.pass_valid.any() and not final.historical_pass.any()
assert list(t.index)==list(e.index)==list(v.index)==list(LABELS) and len(read("qlib",DIAG))==54
assert json.loads((OUT/"accepted.json").read_text())==[]
def diag(s):
    return read(s,DIAG)
proxy=diag("proxy")
f=proxy[proxy.pool.eq("event") & proxy.tag.ne("case")]
sub={"issued":"命中时点","large":"实际绝对值≥10","negative":"预报≤−5","forecast5":"预报绝对值≥5"}
table("时段 异动候选 已发预报 命中时点 组内样本 回退上期 沿用误差 新误差 方向一致",
 [[tag(z.tag),sub[z.subset],z.issued,z.exact,z.n,z.fallback,fmt(z.mae_last,2),fmt(z.mae_pred,2),rate(z.sign_match)]
  for z in f.itertuples()])
""")
md("""
表中误差为费率平均绝对误差，费率阈值和误差单位都是基点，1 基点为 0.01%。按预计结算前 25 分钟发出一次预报，只计入预报和预计时点都在窗口内的事件。组内统计限时刻精确命中。组间存在交叉。2026 年 52,300 条异动预报中 52,226 条时点吻合。15,498 条预报不高于 −5 基点的命中样本中，约 96.37% 的实际费率也不高于 −5 基点。**方向一致只描述资金费符号。** 费用误差较小不能推导价格一定下跌。[全市场时钟](clock/README.md) · [预报诊断表](diagnostics/proxy.csv)

## 02　检验开仓时机

在预报低于或等于 −5 基点的异动中，保留原订单，不改变标的、预约时点、币数量和原定最长退出时刻。以 E 为预计结算时点，先在 E−25 分钟做决策。Cross 使用 E−20 分钟开始的五分钟 VWAP，Wait 使用 E+5 分钟开始的五分钟 VWAP。最长退出时点为原计划入场后 6 小时。等待会缩短持有期。多空都有自己的止损，正常与压力分别结算。

下图左侧仅用两边都成功入场的共同订单。横轴为成交棒开始相对 E 的分钟数，纵轴为相对 E−20 分钟棒 VWAP 的平均价格变化。每个时点只使用存在该价格的行。右图将两种入场方式的账户差额分解，正数表示等待改善空头收益。
""")
code("""
flow=diag("funding")
chg=diag("changes")
track=diag("clock_path")
cycles=diag("cycle")
pair=pd.concat([read(q+"_pairs") for q in ("external","test")])
series=["external","valid","test"]
table("时段 账户 成交 配对 缺结算 预估费率 实际费率 等待期价格变动 提前净收益 等待净收益",
 [[tag(z.tag),z.key,z.n,z.matched,z.miss_rate,fmt(z.pred,2),fmt(z.actual,2),fmt(z.mean_price,2),pct(z.early),pct(z.deferred)]
  for n in series for z in flow[(flow.tag==n)&flow.bucket.eq("all")].itertuples()])
fig,axs=plt.subplots(1,2,figsize=(10.45,3.85),layout="constrained")
a=axs[0]
for n,c in zip(series,(blue,teal,red)):
    p=track[track.tag==n]
    a.plot(p.minutes,p["mean"]*1e4,lw=2,color=c,label=tag(n))
a.axvspan(-20,5,color=grey,alpha=.22)
a.axvline(0,color=navy,lw=.85,ls="--")
a.axhline(0,color=navy,lw=.7)
a.set_title("同批合约相对价格　基点",loc="left")
a.set_xlabel("相对预计结算时点的分钟数")
a.set_xticks([-60,-40,-20,0,20,40,60])
a.legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,-.353),fontsize=9)
grid(a)
a=axs[1]
show=chg[chg.model.eq("WaitS")].set_index("tag").loc[series]
yy=np.arange(3)
for j,(col,desc,color) in enumerate([("price","价差",red),("funding","资金费",blue),("net","净增量",teal)]):
    a.barh(yy+(j-1)*.235,show[col]*100,height=.205,label=desc,color=color)
a.set_title("等结算后再做空的影响　百分点",loc="left")
a.axvline(0,color=navy,lw=.8)
a.set_yticks(yy,[tag(k) for k in series])
a.set_ylim(2.67,-.47)
a.legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,-.353),fontsize=9)
grid(a,"x")
plt.show()
table("时段 周期小时 成交 配对 等待期价格变动 平均费率 延后做空贡献 跨期做多贡献",
 [[tag(n),int(z.hours),z.n,z.common,fmt(z.price,2),fmt(z.actual,2),pt(z.wait_s),pt(z.cross_l)] for n in series for z in cycles[cycles.tag.eq(n)].itertuples()])
""")
md("""
两张表的价格变化和费率均为基点，价格按笔等权且不含费用。账户与周期贡献采用固定十万 USDT 本金，周期贡献单位为百分点，包含止损、资金费、交易费、冲击和异常处罚。周期来自信号时的历史推算。早期双方计划相同，等待组有一笔入场未成交，检验保留完整账户。2026 年提前和等待各 6,137 笔均配对，四个预计结算点对应的空单没有当时的结算记录，不从队列删除。

**为什么等结算的效果反转？** 早期提前和等待入场价之间平均跌 19.72 基点，平均费率为 −35.22 基点。到 2026 年，平均跌幅扩大到 50.97 基点，平均费率 −36.95 基点。2026 年晚开空单改善资金费约 5,606 USDT，同时损失约 7,246 USDT 价差，计其他项目后净少约 1,626 USDT。即使只看八小时周期，等待做空对账户的净贡献也从早期 +1.797 个百分点变为近期 −0.507 个百分点，周期构成无法完全解释变化。

这些是已选高波动合约上的关联。资金费率、价格跳跃和市场拥挤可能同时变化。另一边，2026 年提前做多获取负费率，比等待做多少赚 1.782 个百分点。两者都亏损。**一组订单的多空差异不能计作两个独立发现。** [逐次预报与盈亏](diagnostics/test_CrossS_settlement.parquet) · [持有至结算的笔数](diagnostics/anchor_positions.csv) · [费率分桶](diagnostics/funding.csv) · [分周期](diagnostics/cycle.csv)
""")


md("""
## 03　开仓与平仓分开归因

衰竭空单有两次避费机会。下单时如果预计三至六根棒后要支付至少五个基点，延后至 E+1 棒入场。持有期间在 E−6 棒收盘再次判断，如果预计付费达到阈值，则在 E−2 棒平仓，价格止损仍可提前触发。不自动买回或重开，不把省出的名额分配给新币。

下表用同一批计划重走四条路径。以不避费为基线，分别只允许延后开仓、只允许提前平仓、两项同时允许。联动项等于同时调整减去两项单独调整，计入持有路径相互影响。次数来自各自单独回放。收益均为账户百分点，正数表示改善，区间为日差额的 95% 七日循环区块重抽结果。此项拆分仅作事后归因。
""")
code("""
tm=diag("timing")
tm=tm[(~tm.shock)&tm.key.eq("FadeClock")].set_index(["tag","variant"])
variants={"defer":"延后开仓","exit":"提前平仓","interaction":"联动","joint":"同时调整"}
def rows_timing():
    for n in series:
        for k,label in variants.items():
            z=tm.loc[(n,k)]
            count=int(z.deferred) if k=="defer" else int(z.exited) if k=="exit" else "—"
            yield [tag(n),label,count,pt(z.price),pt(z.funding),pt(z.fees),pt(z.penalty),pt(z.delta),ci(z.lo,z.hi)]
table("时段 调整 次数 价差 资金费 成本 处罚 净变化 95%区间",list(rows_timing()))
fig,axs=plt.subplots(1,2,figsize=(10.5,3.6),layout="constrained")
for a,k,title in zip(axs,("WaitS","FadeClock"),("等待做空　相对跨结算做空","衰竭做空　同时调整进出")):
    row=chg[(chg.tag=="test")&(chg.model==k)].iloc[0]
    vals=1e5*np.array([row.price,row.funding,row.cost,row.penalty,row.net])
    start=np.r_[0,vals[:3].cumsum(),0]
    for i,(val,base) in enumerate(zip(vals,start)):
        color=navy if i==4 else teal if val>=0 else red
        a.bar(i,val,bottom=base,width=.65,color=color)
        if i!=4:
            a.plot([i+.33,i+.67],[base+val]*2,ls=":",color=navy,lw=.9)
        y=base+val
        label=f"{val:+,.1f}" if abs(val)>.05 else "0.0"
        a.annotate(label,(i,y),xytext=(0,5 if val>=0 else -6),textcoords="offset points",ha="center",
                   va="top" if val<0 else "baseline",color=color,fontsize=9)
    a.set_ylim(-8450,900)
    a.set_yticks([-8000,-6000,-4000,-2000,0])
    a.set_xticks(range(5),["价格","资金费","交易成本","异常处罚","净变化"])
    a.set_title(title,loc="left",fontsize=12)
    a.axhline(0,color=navy,lw=.7)
    grid(a)
axs[0].set_ylabel("2026 年账户损益变化　USDT")
plt.show()
""")
md("""
**主要差额来自提前平仓。** 2026 年单独等待开仓 96 次，净影响 −0.048 个百分点。单独提前平仓 722 次，净影响 −1.379 个百分点，区间 [−2.979, +0.264] 包含零。两项同时执行时，1,510 笔共同成交中有 730 笔改变，290 笔改善。资金费节省约 3,869 USDT，错过约 5,269 USDT 价格收益，成本减少约 38 USDT，最终账户从 +1.004% 降到 −0.359%。不能据此断言提前退出必然有害。

### 预先登记的七项比较

差值为左边账户减右边账户。表中贡献、净增、压力增量和区间均为百分点。每段分别对七个改善假说做单侧周翻号和 Holm 校正。这里直接用两条真实账户日曲线相减，区间与上表使用不同重抽种子。最后两项改变了选币或名额分配。
""")
code("""
paired=pair.merge(chg,on=["tag","model","baseline"],validate="one_to_one")
np.testing.assert_allclose(paired.delta,paired.net,atol=1e-12)
table("时段 比较 价格 资金费 其他 净增 95%区间 压力增量 p Holm",
 [[tag(z.tag),z.model+" − "+z.baseline,pt(z.price),pt(z.funding),pt(z.cost+z.penalty),pt(z.delta),
   ci(z.lo,z.hi),pt(z.stress),fmt(z.p,5),fmt(z.holm,5)] for z in paired.itertuples()])
""")
md("""
早期等待做空的增量显著，但账户仍亏损 5.179%，提前开空亏损 7.420%。2026 年同一改动反向，区间也落在零以下。预先检验的是等待是否改善，单侧 p 为 0.98954，不事后改成检验反向。把溢价相关字段加入衰竭回归，早期增益 2.364 个百分点、近期 1.661 个百分点，校正后均未通过。下一轮应区分**利用溢价挑选标的**与**遇到负费率就避开结算**。

[开平仓单独归因及压力](diagnostics/timing.csv) · [各组账本差额](diagnostics/changes.csv) · [早期配对检验](output/external_pairs.csv) · [近期配对检验](output/test_pairs.csv)

## 04　先找异动，再给多空分别估值

全市场扫描，剔除基准及排除名单，过去一天价格完整、高低比至少 1.08。过去一小时每棒有成交、第三小成交额至少一万、总成交额至少一百万，当前至少五万 USDT，上次已见结算距今不超过九小时。R 为过去一天每根最高价相对该根前一天低价的最大涨幅。除启动外要求 R 至少 18%。同一币同根去重，保留多阶段标志。752,009 行事件中 10,510 行有多个标志。

- **启动**要求突破此前三小时高点，15 分钟涨至少 1.5% 且跑赢 BTC 至少 1.2 个百分点，放量且半小时涨幅小于 8.5%。
- **冲高回落**要求创新高后 0 至 5 根、回撤 1.8% 至 12%，有成交额峰值，且收盘同时低于开盘及前收盘。
- **破位**要求创新高后 6 至 72 根、回撤 3.5% 至 27%，跌破半小时低点，近 15 分钟跑输 BTC 至少一个百分点。
- **降温**要求创新高后 73 至 287 根、回撤 6% 至 40%，半小时动量为负，收盘跌破一小时低点。
- **结算窗口**另取预计结算前 25 分钟和已见结算约 10 分钟后。前四类有各自四小时冷却。[完整筛选与账户定义](protocol.md)

训练从 2021 年和 2024 年 7 月分别起算。早期每半年扩窗，验证期分两个季度，2026 年整段用同一版参数。每折留最后 60 天校准阈值，训练标签必须在校准开始前至少 24 小时到期。缺失用本折训练中位数，整列缺失填零。表中结束日不含当日。FIGHT 独立留出，预测数剔除案例，删失为无法构成完整训练目标的数量。
""")
code("""
folds=[]
for k,(src,start,end,subset) in sorted(FOLDS.items(),key=lambda x:x[1][1]):
    d=json.loads((FIT/k/"design.json").read_text())
    u=d["training"]["24"]
    assert u["expiry"]<=d["split"]-DAY
    folds.append([k,tag(subset),start,end,u["rows"],u["censored"],d["cal"],d["events"]-d["case"],len(d["features"])])
table("折 时段 起日 结束日 24h训练 删失 校准 预测 输入",folds)
""")
md("""
同一事件建两条方向独立的损益路径。收盘逆向达到 15% 就预定退出，等一完整根成交，跳空可使损失更大。标签每侧扣十个基点，只扣不利资金费。正回报训练时截到 100%，实测不截。模型含滚动趋势残差、去趋势一小时回报、BTC 敞口与超额变化、成交及费率信息，不含币名、绝对价格和日期。全量 128 项，去掉溢价组后 114 项。

每折每侧独立训练 LightGBM 的 6、24、48 小时回归，以及 24 小时无溢价回归、净盈利分类、净收益至少 15% 分类。每个模型 72 轮、10 叶、学习率 0.055、最少 150 行、L2 为 12。24 小时综合分为回归值加 0.04 倍盈利概率偏离 0.5 的部分和 0.10 倍尾部概率偏离训练发生率的部分。模型账户在本阶段池内取正分且严格高于校准期第 90 百分位。

下表在所有有完整 24 小时标签的事件上衡量方向与极端收益，未经过仓位竞争。IC 为横跨币与时间的 Spearman 秩相关，AP 为平均精确率。误差与零预测对照都对正端作同样截断。标签相互重叠，不能用行数作为独立样本量。
""")
code("""
quality=diag("prediction_quality")
qa=quality[quality.group.eq("all")&quality.h.eq(24)]
table("时段 方向 有效/候选 IC 无溢价IC 绝对误差 零预测误差 盈利AUC 尾部率 尾部AP 尾部AUC",
 [[tag(n),"多" if z.side=="L" else "空",f"{z.complete}/{z.n}",fmt(z.rank_ic,4),fmt(z.base_ic,4),
   rate(z.mae),rate(z.null_mae),fmt(z.hit_auc,4),rate(z.tail),fmt(z.tail_ap,4),fmt(z.tail_auc,4)]
   for n in series for z in qa[qa.tag==n].itertuples()])
""")
md("""
2026 年空头尾部分类 AUC 为 0.726，高于多头 0.630。空头整体收益排序 IC 只有 0.032，盈利分类 AUC 约 0.547。能找到可能出现大跌的环境，仍可能在更常见的小涨、收取或支付资金费以及成交摩擦上亏钱。分类标签衡量的是**退出后的净回报**，没有用持有时见过的最优价格替代成交。

[训练期探索](diagnostics/discovery.csv) · [各阶段及三个期限的指标](diagnostics/prediction_quality.csv) · [最终模型输入与门槛](fit/frozen/design.json) · [筛选程序](scan7.py) · [方向目标](labels7.py) · [拟合程序](train7.py) · [账户选择器](rules7.py)
""")


md("""
## 05　账户收益与执行风险

账户均用十万 USDT 固定本金，最多十个名额，单笔目标不超过五百。仓位根据决策时波动与成交约束缩小，同币互斥，按最长持有时间预约。正常在 t+2 棒 VWAP 入场，净额扣每侧 10 基点、成交占比冲击及资金费，入场棒开始的结算不计，离场棒计入。异常单损失至少等于名义额。压力让进出均再晚五分钟，每侧 20 基点，重走止损和避费退出。盯市含空仓期，净额按初始本金相加，未年化。

11 个纯空、6 个纯多、1 个共享名额的双向账户。Stall 用冲高回落池，Roll 用破位池，Fade 合并回落、破位、降温及 R≥50% 的再启动。Fade 只看 24 小时空头净额回归，Roll 和 Start 用各自方向综合分。Hot 要求再突破，Drift 在结算前看过热，两者均要求 R≥50% 且上次费率不低于 −5 基点。Drift 的 48 小时持仓按 R 排序，48 小时预测仅做诊断。Recover 在降温且 R≥35%、上次费率不低于 −5 基点时按 R 排序。Both 共享 FadeClock 和 StartClock 的仓位，有冲突选分数较高者，同分放弃。

验证为 2025 年第三和第四季度，早期为 2022 年至 2024 年 6 月，近期为 2026 年至 12 月 13 日。各期长度不同，表中均为该期模拟账户累计收益。
""")
code("""
table("账户 含义 上限 验证Q3 验证Q4 验证 验证压力 早期 早期压力 2026 近期压力",
 [[k,LABELS[k],str(horizon(k)//12)+"h",pct(v.at[k,"q3"]),pct(v.at[k,"q4"]),pct(v.at[k,"ret"]),
   pct(v.at[k,"stress"]),pct(e.at[k,"ret"]),pct(e.at[k,"stress"]),pct(t.at[k,"ret"]),pct(t.at[k,"stress"])] for k in LABELS])
fig,axs=plt.subplots(1,2,figsize=(10.5,6.6),layout="constrained")
for a,df,title in zip(axs,[e,t],["早期　2022 至 2024 年上半年","近期　2026 年至 12 月 13 日"]):
    y=np.arange(len(df))
    a.axvline(0,color=navy,lw=1)
    a.hlines(y,df.lo,df.hi,color=grey,lw=3,label="95% 区间")
    a.scatter(df.ret,y,s=25,c=teal,label="常规",zorder=4)
    a.scatter(df.stress,y,marker="x",s=32,c=red,label="压力",zorder=5)
    a.set_yticks(y,df.key)
    a.invert_yaxis()
    a.set_title(title,loc="left",fontsize=12)
    a.xaxis.set_major_formatter(PercentFormatter(1,1))
    a.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.044),ncol=3,fontsize=9)
    grid(a,"x")
plt.show()
fig,axs=plt.subplots(1,2,figsize=(10.55,3.75),layout="constrained")
for a,n in zip(axs,["external","test"]):
    a.axhline(0,color=navy,lw=.8)
    for k,c in zip(["Stall","Fade","FadeClock","Recover"],[blue,teal,red,"#9068a8"]):
        x=read(k+"_daily",OUT/n)
        dt=pd.to_datetime(x.date)
        np.testing.assert_allclose(x.net.sum(),(e if n=="external" else t).at[k,"ret"],atol=1e-9)
        a.plot(dt,x.net.cumsum(),lw=1.35,color=c,label=k)
    a.set_title(tag(n)+"　累计净收益",loc="left",fontsize=12)
    a.yaxis.set_major_formatter(PercentFormatter(1,1))
    a.xaxis.set_major_locator(mdates.MonthLocator(interval=6 if n=="external" else 2))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    a.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.11),fontsize=9)
    a.margins(x=.02)
    grid(a)
plt.show()
""")
md("""
### 下行与集中度

两表依次为早期与 2026 年。回撤基于五分钟盯市。去收款只保留需支付的资金费。去币、去周与去五笔各自独立删除最好的对应项，剩余不复投。超量为常规或压力中较多的一组成交超出整根棒成交量的笔数。去五笔仅为诊断。
""")
code("""
for df,period in [(e,"早期"),(t,"2026")]:
    table(period+" 成交 币数 入场日 胜率 最大回撤 年化夏普 去收款 去币 去周 去五笔 异常 超量",
    [[z.key,z.n,z.coins,z.days,rate(z.win),pct(z.dd),fmt(z.sharpe_daily,2),pct(z.no_credit),pct(z.drop_coin),
      pct(z.drop_week),pct(z.drop5),z.anomaly,max(z.over_volume,z.stress_over)] for z in df.itertuples()])
legs=diag("legs")
table("时段 账户 方向 成交 胜率 价差 资金费 成本 处罚 净贡献",
 [[tag(n),z.key,"多" if z.side==1 else "空",z.trades,rate(z.wins),pt(z.price),pt(z.funding),pt(-z.fees),pt(-z.penalty),pt(z.pnl)]
 for n in ["external","test"] for z in legs[(legs.tag==n)&legs.key.isin(["Stall","FadeBase","Fade","FadeClock","Start","Recover","Both"])].itertuples()])
""")
md("""
贡献按各自整个账户本金计，单位为百分点。2026 年衰竭做空赚取 5.606 个百分点价差，支付净资金费 3.842、执行成本 0.760，剩 1.004。双向账户 879 笔多单贡献 1.693 个百分点，1,365 笔空单仅贡献 0.038 个百分点。启动多单独运行近期赚 2.416%，去掉最佳五笔后转负，有一笔超量。早期启动多有 17 笔异常，保留全损处理。

### 最近 90 天的成交价敏感性

独立重放 1 至 8 月与 9 月 15 日至 12 月 13 日两段。两者有间隔，且预约从各段重新开始，不应加总。后段对应 Qlib 一分钟数据。分别比较进出五分钟 VWAP 与各自向后偏移一分钟的五分钟 VWAP，只取不利差额。表中“已知偏移”暂保留缺失订单原净额，下一列表示按至少整笔全损额外减去的百分点。正式判定沿用这项全损约定。

另取 [Binance 一分钟日档的本地清单](diagnostics/minutes/manifest.csv)复核缺口。固定订单，原始 VWAP 的相对误差不超过 0.000002，且两端均核对成功才接受偏移成交价。补查为单独诊断，没有覆盖验收表。
""")
code("""
minute=diag("minute").merge(diag("minute_supplement"),on="key",validate="one_to_one")
table("账户 前八月 90天笔数 正常90天 缺失笔数 已知偏移 额外扣减 正式不利 补查剩余 补查不利",
 [[z.key,pct(t.at[z.key,"early_return"]),z.n,pct(z.normal),z.missing,pct(z.shifted_with_missing_unchanged),
   pt(-z.missing_cost),pct(z.full),z.remaining,pct(z.updated)] for z in minute.itertuples()])
history=diag("complete_history").query('tag=="test"')
bound=diag("boundary").query('tag=="test"')
table("账户 严格48h撤单 补单 原收益 严格48h 边界次数 不利边界 疑似缺口下界",
 [[z.key,z.removed,z.added,pct(z.ret),pct(z.strict),z.enter_or_exit,pct(z.worse),pct(t.at[z.key,"gap_floor"])]
 for z in history.merge(bound[["key","enter_or_exit","worse"]],on="key",validate="one_to_one").itertuples()])
""")
md("""
9,890 笔订单中 110 笔缺偏移值，按账户计数，有重合。补查 39 份日档，126 个不同窗口有 124 个通过。两个 1000000BOBUSDT 窗口没有可核实的成交均价，保留全损。Recover 的 12 笔全部补齐，90 天正常 +1.346%，全损压力 −1.004%，补查不利 +1.120%。Fade 的五笔全部补齐，对应 +0.286%、−0.576%、+0.087%。**两者在原始压力下转负都主要受缺失处理影响。补查缓解了这项疑点，独立的开发验证和显著性问题仍在。**

最后一表三项独立诊断分别处理历史低价、同棒结算与疑似缺失结算。R 最长回看 576 根，扫描只硬性要求最近 289 根价格完整，较早的低价忽略缺项。6,105 个事件不足完整 48 小时。只允许每个高点之前 288 根完整时，3,775 个 R 值变化，1,115 个掉到 18% 以下。账户检测更严格，拒绝整个 48 小时低价不全的信号，固定模型、冷却和门槛，再分配名额。Fade 从 +1.004% 变为 +1.089%，Drift 从 −0.375% 变为 +0.057%。边界不利在开仓同棒只容许付费、平仓同棒只容许失去收款。

[方向归因](diagnostics/legs.csv) · [分钟缺失拆分](diagnostics/minute.csv) · [日档重算](diagnostics/minute_supplement.csv) · [逐时点一致性](diagnostics/minutes/checks.csv) · [完整历史](diagnostics/complete_history.csv) · [边界](diagnostics/boundary.csv) · [历史资金费疑点](../v4/qa/funding_review.md)
""")


md("""
## 06　统计验收

**开发验证**要求至少 40 笔、15 币，两个季度、合计和联合压力全部盈利。没有账户通过。为了公开失败，继续对全部 18 个账户作同口径历史复核，不给失败者补发资格。

**两段复核**各要求至少 100 笔、30 币、60 个入场日。正常、联合压力、去正资金费、去最佳周、去最佳币及异常全损后均须盈利。常规和压力成交都不能超过整棒成交量。BTC、ETH 相对 BTC、其他币相对 BTC 和动量共同解释日收益，日截距使用七日 Bartlett HAC 协方差，双侧 95% 下界须大于零。近期另要求年初八个月、Qlib 窗口和正式分钟不利情景都盈利。缺市场因子的日期不参与拟合，保留日历滞后间距。

**方向与净额假说分开检验。** 方向用实际与同一入场、数量下反向重走退出路径的净额差的一半，分别逐单和按入场七日组翻号。再对账户七日盯市净额、同期扣除 BTC 后的净额、按币种汇总的净额分别翻号。每种 99,999 次，单侧 p 为至少达到观测统计量的模拟次数加一，再除以 100,000。每账户取最大的 p，在各段全部 18 个账户上做 [Holm 多重比较校正](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)，两段都须不超过 0.05。

两表依次列早期和近期。最后三列为与 V5、V6 合计 40 项的校正敏感性、日截距和下界，截距单位是基点每天。图中收益区间另用七天循环区块重抽两万次，不用于替代翻号检验。七日分组无法消除长期市场状态和相关币种共同暴露。翻号要求相应层次的符号在零假设下可交换，给出的概率以这一假设为条件。
""")
code("""
for df,period in [(e,"早期"),(t,"2026")]:
    table(period+" 单笔方向 同周方向 七日净额 扣BTC 按币 最大p Holm 合并40项 截距 下界",
    [[z.key]+[fmt(getattr(z,k),5) for k in [*b.inference.PRIMARY,"raw","holm","pool40"]]+[fmt(z.alpha_bp),fmt(z.lo_bp)]
     for z in df.itertuples()])
mc=diag("monte_carlo")
table("时段 账户 限制项 模拟p 模拟下限 模拟上限 校正后",
 [[tag(z.tag),z.key,z.metric,fmt(z.p,5),fmt(z.lo,6),fmt(z.hi,6),fmt(z.holm,5)] for z in mc[mc.key.isin(["Stall","Fade","Recover"])].itertuples()])
""")
md("""
**接近阈值的情形。** 早期 Stall 有 1,358 笔，扣 BTC 的周检验有 281 次模拟达到或超过观测值，得到 0.00282，校正后 0.05076。其余早期硬门槛均过。表中模拟区间仅衡量限制项固定后蒙特卡洛抽样误差。该项区间跨越 0.05 除以 18，不能把末位小数当成稳定差异。仍按预设的抽样与判定执行，不追加随机种子择优。该账户开发验证亏损 1.359%，2026 年周净额 p 为 0.42970，跨期证据不足。

Recover 近期收益最高，限制项 p 为 0.05333，校正后 0.95994，验证亏损 1.048%。未拒绝零假设不能证明它和硬币完全相同。现有证据不足以承担有效策略的结论。即使以后有多个账户达标，共用入场改时点、明显重叠及共用组成部分的组合也要去重。

[逐项失败原因](output/final.csv) · [正式接受名单](output/accepted.json) · [验证](output/valid.csv) · [早期全指标](output/external.csv) · [近期全指标](output/test.csv) · [蒙特卡洛误差](diagnostics/monte_carlo.csv) · [近期信号重合](output/test_overlap.csv)

## 07　FIGHT/USDT 留出回放

11 月 28 日起共 237 个候选时点。先排除 FIGHT 完成训练、校准、账户验收、因子构建和检验，再单独加入历史队列与其他币竞争。表中单币列是独自运行时的成交数，竞争后只计取得名额的 FIGHT，首信号对应首笔成交的决策时间，净额单位 USDT。各行账户互相独立。
""")
code("""
case=diag("fight")
table("账户 原信号 单币 竞争后 多 空 净额 首信号UTC",
 [[z.key,z.signals,z.isolated,z.filled,z.longs,z.shorts,fmt(z.net,2),z.first if pd.notna(z.first) else "—"]
  for z in case.itertuples()])
""")
md("""
该币在预设负费率窗口没有一次合格信号，无法用它验证跨结算优势。衰竭空有三笔合计 +23.02 USDT，破位空三笔合计 −34.77。启动多三笔合计 +65.91，竞争后首笔信号到 12 月 5 日才出现，不能声称捕获了 11 月 28 日的最初启动。共享名额的双向账户五笔合计 +25.17。案例不进入有效性判断。

[案例全表](diagnostics/fight.csv) · [衰竭空逐笔](diagnostics/fight_Fade.parquet) · [双向逐笔](diagnostics/fight_Both.parquet)

## 08　复核范围与下一轮可检验的问题
""")
code("""
rep=[]
for k,title in [("history","早期拟合与评分"),("recent","近期拟合与评分"),("account","账户与统计")]:
    r=json.loads((ROOT/f"replica_{k}.json").read_text())
    assert r["same"]==r["count"] and not r["different"]
    rep.append([title,r["count"],r["same"]])
table("独立进程重算 文件 完全一致",rep)
reload_check=json.loads((DIAG/"reload.json").read_text())
assert reload_check["signals"]==reload_check["events"]*len(t)
assert sum(x[1] for x in rep)==589
""")
md("""
- 公开五分钟格点适合检验分钟级决策，无法确定盘口队列、逐笔冲击、强平或成交的精确时间。使用自建永续账本，Qlib 的 risk_analysis 对三个时期共 54 条日净额曲线另算风险。五分钟盯市回撤与日度加法回撤口径不同。
- [独立时间及现金流审计](audit/README.md)覆盖 960 笔合成交易、480 笔反向检查、逐行可见时钟及溢价计算。原模型重载后对 347 天、584 币、171,274 个非案例事件的 3,082,932 个账户分数逐项比对。重放确认了实现一致性，无法证明历史数据在实时时钟上必然可取。
- 本轮使用过的历史与旧版重合。两段规则固定的历史复核仍受此前观察与选择的影响。合并 40 项也没有覆盖全部历次想法。后续应在新增未查看的数据上，先固定筛选、费用、经济与检验门槛，再一次性复核，不能靠不断加试恢复独立性。
- 优先采集每个时点实际可见的下一次结算预报及变化、盘口深度、主动成交和持仓变化。对同一信号分别预测等候期间的价格损失和可避免的净资金费，再用冻结队列检验是否值得等候。检验衰竭空时应预先分开主动卖出、上冲缺乏跟进与空头回补，不用事后价格来定义当时状态。

**本轮没有可验收策略。** 未改动实时交易端。没有启动自动采集或交易任务。[重现说明](README.md) · [Qlib 风险复算](diagnostics/qlib.csv) · [评分重载检查](diagnostics/reload.json) · [离线打分入口](observe7.py)
""")
def build():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec":{"display_name":"Python (quant)", "language":"python", "name":"quant"},
        "language_info":{"name":"python"}})
    NotebookClient(book, timeout=240, kernel_name="quant",
                   resources={"metadata":{"path":str(ROOT)}}).execute()
    nb.validate(book)
    outputs = [x for cell in book.cells if cell.cell_type=="code" for x in cell.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
    for o in outputs:
        if o.output_type == "stream":
            raise RuntimeError(o.text[:500])
    nb.write(book, ROOT/"Review_v7.ipynb")
    exporter = HTMLExporter(template_name="lab",exclude_input=True,exclude_input_prompt=True,exclude_output_prompt=True)
    page, _ = exporter.from_notebook_node(book)
    page = re.sub(r"<script\b.*?</script\s*>", "", page, flags=re.S|re.I)
    page = re.sub(r'<link\b[^>]+(?:https?:)?//[^>]*>', "", page, flags=re.I)
    page = re.sub(r'<title>.*?</title>', '<title>V7 上涨衰竭与资金费时机</title>', page)
    page = page.replace('lang="en"', 'lang="zh-CN"')
    css = """
<style>
body {margin:0 auto;background:#f2f4f6;color:#192f42;font-family:"Microsoft YaHei",sans-serif}
main {max-width:1080px;margin:22px auto;background:#fff;border-top:6px solid #127271;padding:25px 40px 54px}
.jp-RenderedHTMLCommon h1,.jp-RenderedHTMLCommon h2 {font-weight:700;color:#173856;line-height:1.42}
.jp-RenderedHTMLCommon h2 {margin-top:24px;padding-top:20px;border-top:1px solid #cad9df}
.jp-RenderedHTMLCommon p {font-size:15px;line-height:1.85}
.jp-RenderedHTMLCommon a {color:#0b706d}
.jp-RenderedHTMLCommon strong {color:#143c58}
.jp-RenderedHTMLCommon table.audit {width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
.jp-RenderedHTMLCommon table.audit td,.jp-RenderedHTMLCommon table.audit th {text-align:right;padding:7px;white-space:nowrap}
.jp-RenderedHTMLCommon table.audit th {color:white;background:#193b5a}
.jp-RenderedHTMLCommon table.audit td:first-child,.jp-RenderedHTMLCommon table.audit th:first-child {text-align:left}
.jp-OutputArea-output {overflow-x:auto}
.jp-OutputArea-output img {max-width:100%}
@media(max-width:760px){main{margin:0;padding:10px}body{padding:0}}
@media print{main{margin:0;padding:0}.jp-OutputArea{break-inside:avoid}}
</style>
"""
    page = page.replace("</head>",css+"</head>")
    assert page.count('src="data:image/png;base64,') == 4 and page.count('<table') >= 15
    for desc in ["预计结算前后价格与等候做空贡献","等待做空与衰竭空头避费的净额变动分解","两段历史的净收益、压力情景与区间","四个账户的日累计净收益"]:
        page = page.replace("No description has been provided for this image",desc,1)
    (ROOT/"Research_v7.html").write_text(page,encoding="utf-8")
    print(f"Executed {len(book.cells)} cells in quant, embedded  {page.count('<table')} tables and four figures.")


if __name__ == "__main__":
    build()
