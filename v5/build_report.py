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
# 能提前识别大涨，能否因此赚钱？

**V5　·　五分钟 USDT 永续合约　·　研究数据截至 2026-12-13 UTC**

**12 项正式候选中，开发验证通过 1 项，两段历史同时通过 0 项。** 每个历史时期内，12 项联合检验的 Holm 校正 p 均为 1。现有证据未能确认任何策略有效，距离两个的目标仍差两个。所有盈亏来自模拟，每个账户本金 100,000 USDT。历史窗口已在前期研究中查看过，没有新的时间盲测。FIGHT/USDT 全程不进训练、校准、市场对照或正式盈亏。

**主要发现**

1. 把市场波动与方向分开学习后，已知极端行情里的方向 AUC 为 0.637。按预测波动从低到高排序就能达到 0.657。限制到同阶段、相近预测波动时，分步方向 AUC 降到 0.528。
2. 预警新增覆盖有限。对齐同样的三个原有做多阶段后，新条件在 983 个单日大涨窗口中补回 23 个，另有 62 个既有窗口提前发出预警。只交易提前信号的账户在两段历史均亏损。
3. 2026 年，剔除有利资金费后，12 个账户全部亏损。逐账户分别剔除最赚钱的五笔，12 个账户也都亏损。单币案例中抓到大涨无法解决这个问题。
4. 同一批 2026 年事件上，新增盘口后少亏 0.312 个百分点，差异区间跨过零。分钟成交、持仓量、盘口的八项增量检验均未达标。

[验收结果](output/final.csv)　·　[冻结协议](protocol.md)　·　[可执行 Notebook](Review_v5.ipynb)　·　[复算指南](README.md)

## 01　数据、训练与可见时间

早期面板 302 个合约，近期 667 个。重读指定微软 Qlib 一分钟数据集的 529 个合约，重新聚合后 13,603,818 根有效五分钟记录与实际回放数组一致。使用 Qlib 风险分析独立核对 36 组日净额和年化信息比率。较早时段使用 [Binance 公共档案](https://github.com/binance/binance-public-data) 及 V4 核验后的历史。回放器为 Python 事件账本，保留资金费、异常处罚、独立反向退出、交易容量和逐棒盯市。[快照校验](snapshot_check.csv) · [来源与排除](../v4/README.md)

决策只使用信号棒收盘时可见的数据。每条候选包含 92 个输入特征和此前两小时 24 根、每根 11 个通道的序列。去趋势只用过去一天的 24 个小时观察点拟合对数趋势，另取一小时去趋势回报、线性预测残差和收缩 BTC 贝塔的多尺度相对回报。模型仍可能有市场暴露，检验时另扣市场走势。特征不含绝对价格、代码或日历日期，包含日内相位、波动、量价形态、成交和结算信息。
""")
code("""
from context import *
from fit_tree import LABELS,FOLDS
from IPython.display import HTML,display
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MultipleLocator
import matplotlib.dates as mdates
assert Path(sys.prefix).name.lower()=="quant"
for name in ("method","predictions","validation","evaluation"):
    check(HOME/(name+".sha256"))
D=OUT/"diagnostics"
M=OUT/"micro"
def read(name,where=OUT):
    return pd.read_csv(where/(name+".csv"))
def table(label,rows):
    a=pd.DataFrame(rows,columns=label.split())
    display(HTML(a.to_html(index=False,classes="audit",border=0)))
def rate(x):
    return "—" if pd.isna(x) else f"{x:.2%}"
def gain(x):
    return "—" if pd.isna(x) else f"{x:+.2%}"
def val(x,n=3):
    return "—" if pd.isna(x) else f"{x:.{n}f}"
def rng(a,c,k=1):
    return f"[{a*k:.2f}, {c*k:.2f}]" if k!=1 else f"[{a:.3f}, {c:.3f}]"
def period(tag):
    return {"test":"2026","valid":"验证期","external":"早期挑战","qlib":"最近90日","case":"案例"}[tag]
navy,teal,red,gold,blue="#203c59","#008673","#c45135","#b57c18","#6a92b6"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
       "axes.unicode_minus":False,"figure.dpi":120,"font.size":10,"text.color":navy,
       "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bacdda",
       "axes.titlecolor":navy,"axes.labelcolor":navy,"xtick.color":navy,"ytick.color":navy})
def grid(a,axis="y"):
    a.set_axisbelow(True)
    a.grid(axis=axis,color="#e3ebef",lw=.8)
v,h,t,dec=[read(name).set_index("key",drop=False) for name in ("valid","external","test","final")]
assert list(dec.key)==list(h.key)==list(t.key)==list(v.key)==list(LABELS)
assert dec.loc[dec.valid,"key"].tolist()==["Direct"]
assert not dec.historical_pass.any() and json.loads((OUT/"accepted.json").read_text())==[]
assert len(read("qlib_risk",HOME))==36 and read("snapshot_check",HOME).bars.sum()==13603818
for f in (t,h):
    np.testing.assert_allclose(f.raw,f[list(b.inference.PRIMARY)].max(axis=1))
    np.testing.assert_allclose(f.holm,b.inference.holm(f.raw))
    np.testing.assert_allclose(f.ret,f.price+f.funding-f.fees-f.penalty,atol=1.e-10)
    assert (f.holm==1).all() and (f.lo_bp<=0).all()
assert (t.no_credit<0).all() and (t.drop5<0).all()
design=[json.loads((FIT/k/"design.json").read_text()) for k in FOLDS]
assert all(z["last_label"]+DAY<=z["split"] and z["split"]+60*DAY==z["first"] for z in design)
table("预测起日 末日含 训练行 标签缺失 其中极端 其中上尾 校准行 预测行",
 [[FOLDS[z["fold"]][1],str(date(z["last"]-1).date()),z["training"],z["incomplete"],z["models"]["v"]["positive"],
   z["models"]["d"]["positive"],z["n_cal"],z["n_predict"]] for z in sorted(design,key=lambda item:item["first"])])
""")
md("""
早期模型仅在 2021 年起的历史上训练，按半年扩窗，近期模型从 2024 年 7 月重新开始，2025 年第三、第四季度分别向前验证。2026 年冻结参数，最后一折预测行内含 80 个单列案例事件。每折仅由训练样本确定填充值和标准化系数。标签到期后再隔离至少一天，随后 60 天只用来估计分数门槛。这里的校准不会把模型输出变为准确胜率。

**完整标签和实际入场有不同的分母。** 预测标签要求入场到退出的 289 根均有正 VWAP、正成交额和正收盘价，结算计价及时间也须合格。事后缺失的样本不参与分类指标，却仍留在预测和订单集合。回放不按未来路径删单。2026 年 58,902 个窗口允许到期，58,815 个有完整标签。各账户合计有 48 笔成交缺少完整标签，可能重复。训练集的删失偏差仍在。

独立边界检查发现，若两次结算恰隔 109 根，标签与账本可能不同。全量事件没有命中这个边界。早期挑战有 12 个窗口只因中途 VWAP 缺失失去标签，未落入正式成交。[边界报告](output/diagnostics/edge_windows.csv) · [逐账户检查](output/diagnostics/edge_accounts.csv) · [程序修订与补档](amendments.md)

## 02　先判断幅度，再判断方向

设 R 为等一整根入场后至 24 小时末的两端 VWAP 涨跌幅。第一阶段用所有训练事件估计 v，即 |R| ≥ 20% 的概率。第二阶段用已到期的大幅涨跌训练样本估计 d，即在发生极端行情的条件下向上的概率。预测时在全部候选上计算这两个分数。**开仓时无法知道是否将出现大幅波动。**

表中 Direct 把一次预测的上涨概率用于三个排序对照。Split 采用独立 LightGBM，Temporal 将 24 根序列送入四层因果卷积网络并连接静态特征，两个输出共享编码，方向损失只在训练尾部非零。Mix 平均两者的 v 和 d。波动列看 v，方向列看 d，实际上涨列看乘积 v×d 或 Direct 原分数。AUC 衡量排序，AP 为平均精确率，Brier 为概率均方误差。方向区间按完整 7 日组重抽 20,000 次，跨币同组保留在一起。
""")
code("""
perf=read("performance",D)
sel=perf[perf.tag.isin(["external","test"])]
table("时段 模型 事件 极端数 波动AUC 条件方向AUC 方向95%区间 上涨AUC 上涨AP 上涨Brier",
 [[period(r.tag),r.model,r.events,r.extreme,val(r.vol_auc),val(r.direction_auc),rng(r.direction_lo,r.direction_hi),
   val(r.up20_auc),val(r.up20_ap,4),val(r.up20_brier,5)] for r in sel.itertuples()])
controls=read("score_controls",D)
titles={"Direct":"直接上涨分数","Split":"分步方向","Mix":"平均方向","Temporal":"时序方向",
        "neg_direct":"直接分数反排","neg_vol":"预测波动从低到高","neg_realized":"历史波动从低到高"}
co=controls[(controls.pool=="all")&(controls.tag=="test")]
table("2026条件排序 AUC 与分步之差 差异区间 同阶段同风险档AUC",
 [[titles[r.method],val(r.auc),val(r.difference_vs_split),rng(r.lo,r.hi),val(r.within)] for r in co.itertuples()])
bands=read("direction_bands",D).query("tag=='test'")
fig,ax=plt.subplots(1,2,figsize=(10.4,3.8),layout="constrained")
for a in ax:
    grid(a)
    a.set_xticks(range(1,11))
    a.set_xlabel("方向分数十分组　从低到高")
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
for col,lab,c in [("rate","发生大幅涨跌",blue),("up","涨 ≥20%",teal),("down","跌 ≥20%",red)]:
    ax[0].plot(bands.band,bands[col]*100,lw=2,marker="o",markersize=4,color=c,label=lab)
ax[0].set_title("2026　全部候选中的实际发生率",loc="left")
ax[0].legend(loc="upper right",frameon=False,fontsize=9)
ax[1].plot(bands.band,100*bands.predicted_positive,"--",color=blue,lw=2,label="预测均值")
ax[1].plot(bands.band,100*bands.actual_positive,"o-",color=teal,lw=2,label="实际上涨比例")
ax[1].set_ylim(25,100)
ax[1].set_title("仅在已发生 ±20% 行情中",loc="left")
ax[1].legend(frameon=False,loc="upper left",fontsize=9)
plt.show()
table("方向分组 组内事件 极端件数 发生率 条件上涨率 实际涨20% 实际跌20% 实际涨50% 收益中位",
 [[int(r.band),int(r.n),int(r.tails),*[rate(q) for q in [r.rate,r.actual_positive,r.up,r.down,r.extreme]],gain(r.median)]
  for r in bands[bands.band.isin([1,3,5,7,10])].itertuples()])
""")
md("""
**诊断结论。** 最高方向组 5,882 件中只有 207 件走出大行情。条件上涨率 83.09%，但全部事件次日涨至少 20% 的比例只有 2.92%。最低方向组发生大行情的比例反而有 31.26%。这解释了为什么方向 AUC 提高，实际可交易的上行机会却没有随之增加。

低波动对照是在看到主结果后新增的解释性诊断。先按同一折、同一阶段和 v 的十分组，再只在组内配对一涨一跌，按可比对数加权。分步模型的 0.528 与低预测波动排序的 0.526 接近。区间是按周成对重抽的单项描述，未用其做准入或新交易。极端样本受事后条件选择影响，无法据此倒转方向实盘交易。[分数对照](output/diagnostics/score_controls.csv) · [十分组](output/diagnostics/direction_bands.csv)
""")


md("""
## 03　在涨幅扩大前能否发现它

在 V4 三个向上阶段之外，加两类提前预警。每次决策均要求过去一天价格完整、振幅至少 6%、当前五分钟成交额至少 5 万 USDT，一小时至少 100 万，过去 12 根全部有成交且第三小值至少 1 万。收盘价距此前 3 小时高点 −4% 到 +1.5%，半小时涨幅低于 3.5%，一小时低于 7.5%。费率和主动成交必须在当时可见。新预警合用四小时冷却，旧阶段同根触发时优先保留。

- **放量起步** 要求 15 分钟涨至少 1.2% 且领先 BTC 至少 1.2 个百分点，成交额至少为此前六小时 15 分钟均值的 2.5 倍，主动买卖失衡大于 6%。
- **买盘受阻** 要求 15 分钟收益在 −0.4% 到 +1.2% 之间（不含上界），成交额放大至少 3.5 倍，主动失衡至少 18%，价格仍在日高的九成以上。这里只描述交易现象，无法仅凭价格认定卖方身份。

下表按阶段列出可到期的候选及有完整路径的样本。盘中触及取入场棒之后至退出棒之前的最高价。收盘保护看入场起 288 个五分钟收盘，阈值为相对入场价跌 15%。终值上涨均按 24 小时后 VWAP 算。每条事件可以出现在重叠的持有区间。
""")
code("""
st=read("stages",D)
cn={"first":"首次突破","repeat":"再加速","reclaim":"回踩收复","probe":"放量起步","press":"买盘受阻","all":"合计"}
table("2026阶段 登记 有路径 盘中涨20% 终值涨20% 终值涨50% 收盘触保护 终值中位 波动AUC 方向AUC",
 [[cn[z.stage],z.registered,z.known,rate(z.touch),rate(z.up_rate),rate(z.up50),rate(z.stopped),gain(z.signed),
   val(z.vol_auc),val(z.direction_auc)] for z in st[(st.tag=="test")&st.stage.isin(cn.keys())].itertuples()])
table("终值涨50% 有路径 发生次数 实际率 上行AUC 平均精确率",
 [[period(z.tag),z.known,z.big,rate(z.up50),val(z.big_auc),val(z.big_ap,4)]
   for z in st[st.stage.eq("all")&st.tag.ne("case")].itertuples()])
cov=read("coverage",D)
table("事后窗口 窗口数 V4全阶段 V4多头阶段 V5多头阶段 新增于旧多头 共同窗口提前 提前者中位分钟",
 [[title,r.n,r.v4,r.v4_long,r.v5,r.v5-r.v4_long,r.earlier_long,r.median_earlier_long] for title,r in zip(["全部","锚点已有流动性"],cov.itertuples())])
entry=read("entry_coverage",D).query("pool=='all'").set_index("key")
pick=read("selection",D).query("tag=='test'").set_index("key")
table("策略 已标记信号 单信号涨20% 单信号跌20% 单信号涨50% 选中窗口 开仓 及时 提前30分 及时覆盖率",
 [[k,pick.loc[k,"known"],*[rate(pick.loc[k,m]) for m in ("up","down","huge")],r.signals,r.filled,r.timely,r.early30,
   rate(r.timely/r.n)] for k,r in entry.iterrows()])
""")
md("""
**两个不同的分母。** 单信号发生率按全部有完整标签的入选信号计算。后五列只看事后涨幅至少 50% 的 983 个窗口。每小时设锚点，延迟入场后至次日同刻上涨至少 50%，同币至少间隔一天。观察截止为首次收盘涨到 20% 的那根，最长 12 小时。开仓只统计锚点之后产生的新订单，及时要求入场 VWAP 整根完成且严格早于截止收盘。窗口重用 [V4 定义](../v4/diagnostic_plan.md)，不以提前预警的结果倒推起点。

V4 全阶段还包含冲高破位。相对 V4 全阶段，V5 多覆盖 19 个、漏掉 17 个，净增 2 个。在两版都发现的 523 个窗口里，60 个更早，94 个更晚，369 个同时。若固定同一做多阶段作对照，预警从 519 到 542 个，有 62 个原有窗口提前，提前者中位数 52.5 分钟。锚点已有流动性的 420 个窗口只新增了 6 个。提前信号单独交易的 Early 在 983 个窗口中及时成交 18 个。

**极端尾部。** Large 的打分在 2026 年识别终值上涨 50% 的 AUC 为 0.761，AP 为 0.0487。其 3,503 条已标记入选信号中 6.59% 真正达到这一涨幅，同时 23.61% 跌至少 20%。在同七日组、阶段与历史波动档控制后，涨 50% 发生率比含入选自身的组内参照高约 2.05 个百分点，但涨 20% 与跌 20% 的频率差更差约 3.86 个百分点。[分组诊断](output/diagnostics/matched.csv) · [逐窗信号](output/diagnostics/episodes.csv) · [成交时差](output/diagnostics/entry_times.csv)
""")

md("""
## 04　FIGHT/USDT 的独立案例

只在全市场完成验收后分析这枚已知结果的币。案例从 2026-11-28 开始，时间均为 UTC。图左展示 11 月 29 日早段，右图使用对数纵轴展示完整轨迹。实心标记放在模拟入场 VWAP 棒结束时。表中的入场时间为该成交棒开始。

将冻结的案例分数与同一模型的其他币种重新放入同一预约队列，检查最高十仓约束。下表的盈亏只计算重新排队后 FIGHT 订单，没有加回主实验，没有计入被挤出交易的机会成本。未对 FIGHT 上市前或更早的持仓做假设。
""")
code("""
cp=read("case_competition",D).set_index("key",drop=False)
case=pd.read_parquet(OUT/"case_scores.parquet")
logs=pd.read_parquet(D/"case_accepted_orders.parquet")
def stamp(x):
    return pd.to_datetime(x).strftime("%m-%d %H:%M") if pd.notna(x) else "—"
table("方案 单币成交 队列成交 首次信号 入场棒开始 首次均价 首笔名义 首笔净额 案例净额",
 [[r.key,r.alone_n,r.in_book,stamp(r.first_signal),stamp(r.first_entry),val(r.first_px,6),val(r.nominal,1),
   val(r.first_pnl,1),val(r.case_only_net,1)] for r in cp.itertuples()])
idx=np.arange(*WINS["case"])
time=date(idx+1)
price=bars("recent",CASE)[idx,C]
fig,axs=plt.subplots(1,2,figsize=(10.4,3.9),layout="constrained",gridspec_kw={"width_ratios":[1.05,1.25]})
left=(time>="2026-11-29 11:00")&(time<="2026-11-29 16:00")
for a in axs:
    grid(a)
    a.set_ylabel("USDT")
a=axs[0]
a.plot(time[left],price[left],color=navy,lw=1.45)
a.set_title("11 月 29 日　竞争仓位后的首次入场",loc="left")
for k,col,m in [("Relative",red,"o"),("Temporal",teal,"^"),("Direct",gold,"s")]:
    q=logs[logs.key==k].iloc[0]
    a.scatter(date(q.enter+1),q.p0,color=col,s=44,marker=m,label=k,zorder=5)
a.set_ylim(np.min(price[left])*.95,np.max(price[left])*1.12)
a.legend(frameon=False,loc="upper left",fontsize=8.5)
a.xaxis.set_major_locator(mdates.HourLocator(interval=1))
a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
a=axs[1]
a.plot(time,price,lw=1,color=navy)
a.set_yscale("log")
a.set_yticks([.003,.005,.01,.02,.04],["0.003","0.005","0.010","0.020","0.040"])
a.minorticks_off()
a.set_title("时序网络　全期路径与实际模拟进出",loc="left")
trade=logs[logs.key=="Temporal"]
for k,px,col,marker,name in [("enter","p0",teal,"^","入场"),("leave","p1",red,"v","退出")]:
    a.scatter(date(trade[k].values+1),trade[px],c=col,s=42,marker=marker,label=name,edgecolor="white",lw=.5,zorder=5)
a.xaxis.set_major_locator(mdates.DayLocator(interval=3))
a.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
a.legend(frameon=False,ncol=2,loc="lower right",fontsize=9)
plt.show()
""")
md("""
11 月 29 日 12:10，首个触发仍来自原有首次突破。Relative 和 Upside 都能在 12:15 开始的棒模拟入场。Temporal 在 13:00 的回踩收复给出信号，首笔成交名义约 347 USDT，模拟净额约 1,502 USDT。Direct 在 15:15 的放量起步触发，比 V4 持续上涨模型首次信号早 4 小时 5 分钟。各方案的模型和门槛均有变化，不能将提前全部归因于扫描器。Temporal 单币回放 10 笔，放入全市场后 8 笔，首笔仍保留。这个案例解释了为何必须同时检查时间、容量和盈利集中度。[案例评分](output/case_scores.parquet) · [排队核对](output/diagnostics/case_competition.csv)
""")


md("""
## 05　从打分到下单的规则

**主组。** Direct 用一步上行概率。Split 用 v×(2d−1)。Early 和 Confirm 只改变可选阶段，Probe 和 Press 再分别限定提前预警中的放量起步和买盘受阻。Large 把 v、d 和已涨 20% 时进一步达到 50% 的条件概率相乘。Upside 同时给上下两个尾部的超额幅度加权。Survive 另估计收盘跌 15% 的风险。Relative 对扣去当时收缩贝塔乘 BTC 同时段回报的标签做两阶段拟合，账本仍结算原币种损益。Temporal 和 Mix 与 Split 同公式。[12 项系数与约定](protocol.md) · [拟合代码](fit_tree.py) · [时序模型](temporal.py)

每折 Direct 按校准段分数第 90 百分位筛选。其余先保留波动预测达到该账户校准池中位数的事件，再取校准期保留池的第 90 百分位。均要求分数为正且严格越过门槛。每个账户最多十仓，单笔目标上限 500 USDT，同时受波动预算和成交额约束。仓位按信号强度分配，同币不重叠，按最长时窗预留名额。单笔目标不到 25 USDT 放弃。未使用凯利放大。

收盘后等一整根，于 t+2 棒 VWAP 模拟成交。持有最多 24 小时，无固定止盈，收盘跌 15% 则等完整一根再退出。止损不保证成交价。基准每侧 10 基点，另计冲击、资金费及异常全损处罚。压力场景每侧 20 基点，进出再各延迟五分钟，重走退出路径。入场根结算不计，退出根结算计入。金额与回报按初始本金归一化，未年化。图中区间以七日循环区块重抽 20,000 次，反映单账户的不确定性。
""")
code("""
table("方案 验证Q3 验证Q4 验证合计 验证压力 开发验证 早期挑战 早期压力 2026 2026压力",
 [[r.key+" "+LABELS[r.key],*[gain(i) for i in (r.q3,r.q4,r.ret,r.stress)],"通过" if r.pass_valid else "未过",
   *[gain(i) for i in (h.loc[r.key,"ret"],h.loc[r.key,"stress"],t.loc[r.key,"ret"],t.loc[r.key,"stress"])]] for r in v.itertuples()])
fig,axes=plt.subplots(1,2,figsize=(10.4,4.9),layout="constrained",sharey=True)
for a,z,title in zip(axes,[h,t],["早期挑战　912 天","2026 复核　347 天"]):
    u=np.arange(len(z))
    a.hlines(u,100*z.lo,100*z.hi,lw=2,color="#8facc6",label="95% 区间")
    a.scatter(z.ret*100,u,s=29,color=teal,zorder=5,label="常规")
    a.scatter(z.stress*100,u,s=30,color=red,marker="x",zorder=6,label="压力")
    a.set_yticks(u,z.key)
    a.set_ylim(len(z)-.4,-.6)
    a.axvline(0,color=navy,lw=.9)
    a.xaxis.set_major_locator(MultipleLocator(4))
    a.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    grid(a,"x")
    a.set_title(title,loc="left")
    a.legend(ncol=3,frameon=False,fontsize=9,bbox_to_anchor=(.5,-.06),loc="upper center")
plt.show()
for name,f in [("2026",t),("早期挑战",h)]:
    table(name+" 笔数 币种 入场日 胜率 平均敞口 最大回撤 年化夏普 账户回报 区间(%)",
      [[r.key,r.n,r.coins,r.days,rate(r.win),rate(r.avg_exposure),gain(r.dd),val(r.sharpe_daily,2),gain(r.ret),rng(r.lo,r.hi,100)] for r in f.itertuples()])
""")
md("""
**开发验证** 要求两个季度、合计和联合压力都盈利，至少 40 笔、15 币。两段复核各要求 100 笔、30 币、60 个入场日，常规、压力、去正资金费、去最佳币、去最佳周、异常单全损均为正，并检查进出容量。2026 年还要求前八月、最近 90 天和一分钟不利偏移均为正。五分钟盯市包含空仓，平均名义敞口低使账户回撤显得小，不能据此推断单笔损失小。

## 06　统计验收与经济解释

每个候选做五次不同口径的单侧随机化检验，每次 99,999 轮。逐笔和周方向检验用原入场计划及数量，对反方向重放自身的止损和退出，统计正反净额差的一半。其余对七日净额、按等名义扣 BTC 的七日净额、同币净额做分组翻号。七日按对应窗口首日分组。各取较大的 p，在每个历史期内对全体 12 项单独做 [Holm 校正](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)。要求两段同时 ≤ 0.05。方向检验没有检验随机选币能力，翻号还依赖组间可交换性与零假设下符号对称性。

日因子包括 BTC、ETH 相对 BTC、山寨币相对 BTC 与动量，HAC 滞后 7 日，要求日截距 95% 区间下界为正。表中截距和下界单位为基点 / 日。缺失的因子日不进回归，但保留其余账户计算。2026 年回归有效 346 天。周扣 BTC 与标签训练使用的收缩贝塔是两种不同的风险对照。
""")
code("""
for name,f in [("2026",t),("早期挑战",h)]:
    table(name+" 逐笔方向 同周方向 周净额 周扣BTC 按币 最大p Holm 截距 下界",
       [[r.key,*[val(q,5) for q in (r.p_coin,r.p_week_side,r.p_week_net,r.p_week_btc,r.p_symbol,r.raw,r.holm)],
          val(r.alpha_bp,2),val(r.lo_bp,2)] for r in f.itertuples()])
pairs=pd.concat([read(a+"_pairs") for a in ("external","test")])
table("时段 方法 对照 差额百分点 差额95%区间 周p 三项Holm",
    [[period(z.tag),z.model,z.baseline,val(100*z.delta,2),rng(z.lo,z.hi,100),val(z.p,5),val(z.holm,5)] for z in pairs.itertuples()])
table("2026 价格 资金费 成本 处罚 净额 去正资金费 去最佳币 去最佳周 去前5笔",
   [[r.key,*[gain(q) for q in (r.price,r.funding,-r.fees,-r.penalty,r.ret,r.no_credit,r.drop_coin,r.drop_week,r.drop5)]] for r in t.itertuples()])
table("2026 前八月 最近90日 分钟不利 分钟缺笔 异常全损 结算疑点笔数 疑点全损 最大成交占比",
   [[r.key,*[gain(q) for q in (r.early_return,r.qlib_return,r.minute)],int(r.missing_minutes),gain(r.worst_bad),r.suspected,
        gain(r.gap_floor),rate(r.cap_max)] for r in t.itertuples()])
fig,axes=plt.subplots(2,1,figsize=(10.4,5.6),layout="constrained")
for a,tag in zip(axes,["external","test"]):
    for k,col in zip(["Direct","Split","Early","Temporal"],[navy,teal,red,gold]):
        z=read(tag+"/"+k+"_daily")
        a.plot(pd.to_datetime(z.date),z.net.cumsum()*100,label=k,lw=1.35,color=col)
    a.axhline(0,color="#566777",lw=.7)
    a.set_title(period(tag)+"　累计净收益",loc="left")
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    a.xaxis.set_major_locator(mdates.MonthLocator(interval=4 if tag=="external" else 2))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    grid(a)
axes[0].legend(ncol=4,loc="lower left",fontsize=8.5,frameon=True,framealpha=.94)
plt.show()
""")
md("""
Direct 是唯一通过验证的方案。其 2026 年回报 +2.145%，逐笔方向 p = 0.05345，周净额 p = 0.26532，剔除正资金费后约 −1.00%，早期挑战约 −4.73%。Split 在早期少亏 3.84 个百分点，三项校正 p = 0.07581。到 2026 年相对 Direct 少赚 1.17 个百分点。Early 与 Confirm 的信号池、冷却和阈值不同，差额只比较两套完整账户，不能证明提前本身的因果作用。

分钟不利检查只按成交窗口晚一分钟的进出 VWAP 取不利差额，保留原时点的持有路径，缺值按至少全损。另将 [V4 发现的 404 个可疑结算时点](../v4/qa/funding_review.md) 与新订单重叠的情形按至少全损再算。早期资金费按同根合约开盘价近似计价。可疑时点无法由公开档案推断真实入账。最大成交占比为进出相对整根的较大值，退出价缺失时设为 100% 并计异常。真实滑点、队列、跳空、强平与资金费到达时间均可能改变结果。[逐月](output/diagnostics/months.csv) · [逐币](output/diagnostics/assets.csv) · [早期完整门槛](output/external.csv) · [近期完整门槛](output/test.csv)
""")

md("""
### 右尾能否真正转化成账户盈利

以下是对固定成交的事后归因。每一行从有完整标签且越过门槛的信号开始。按假设持满 24 小时的 VWAP 涨幅找出至少 50% 的事件，再核对其中实际进入模拟账户的笔数、提前退出和实现收益。单笔实现收益用净盈亏除以这笔的入场名义额，账户贡献用净盈亏除以 100,000 USDT。未能取到完整终值的交易全部留在其余项中。信号间可以重叠。事后知道涨幅的分组不能用来下单。
""")
code("""
a=read("realization",D)
a=a[a.tag.eq("test")&a.threshold.eq(.5)].set_index("key",drop=False)
np.testing.assert_allclose(a.loc[t.index,"account"],t.ret,atol=1.e-11)
np.testing.assert_allclose(a.net_given_terminal+a.rest,a.account,atol=1.e-11)
table("2026 有标签信号 终值涨50% 其中成交 提前退出 实现50% 这组成交贡献 其余贡献 净收益 全部成交 缺标签",
 [[r.key,r.signals,r.terminal,r.filled,r.protected,r.realized_given_terminal,
 gain(r.net_given_terminal),gain(r.rest),gain(r.account),r.orders,r.unknown] for r in a.itertuples()])
""")
md("""
Direct 覆盖的 380 个大涨信号里只有 118 个最终成交，107 笔扣费后实现至少 50% 的名义回报。这 118 笔合计贡献本金的 18.68%，其余交易合计损失 16.54%。Large 预测的 231 个大涨信号里成交 89 笔，实现至少 50% 的有 81 笔。识别、仓位竞争、退出和资金费共同影响结果。要检验容量分配的改进，必须按当时可见的分数重新排队并计算放弃其他交易的代价。[完整收益分解](output/diagnostics/realization.csv) · [计算口径](capture.py)
""")


md("""
## 07　同一批事件加入一分钟成交、持仓量和盘口

把合约代码与 UTC 信号棒开盘日拼接，按 SHA-256 对十取余为零抽取，另保留 FIGHT 全部案例日。最终从 150,328 个合约日中抽取 15,146 个，共 30,321 条候选，含 80 个案例事件。只使用预定的信息时钟。

- [一分钟主动成交](minute/README.md) 取截至信号收盘的 15 根一分钟棒。18 个特征包括主动买入连续性、成交集中度、均单与单位流量价格反应。30,313 条事件有完整窗口，8 条因零成交分钟留空。90,955 个可比五分钟窗口的八个字段通过独立核对。
- [持仓量与多空分歧](position/README.md) 取信号收盘前 10 分钟的精确观测时刻。持仓量本身和名义额原值不进模型。保留 5、15、60 分钟变化、头部与全体多空比及分歧。要求当前和 15 分钟前的合约持仓量都有效。上行减仓可能来自空头回补，也可能叠加其他交易，不能识别具体账户或强平。
- [盘口深度](depth/README.md) 仅取收盘前 60 到 120 秒的快照，比较近端深度、失衡和变化。2021、2022 的抽样事件无可用档。针对[公共仓库报告的部分卖侧不更新](https://github.com/binance/binance-public-data/issues/496)，另用每个候选快照此前 120 秒核验四个档位的数量或名义额是否有更新，任一档不满足就拒收。5 与 15 分钟前的基准分别检查。该规则可能排除真实的静止盘口。档案时间也不能证明当时真实的接收延迟。

[盘口独立核验](depth/summary.md)显示，21,898 个原本可用的主快照中，834 个未能确认更新，40 个历史不足，保留 21,024 个。与旧版 V3 重叠的 2,421 行中，原来可取快照的 2,285 行只有 2,182 行能通过新检查。V3 的盘口结果有静止报价风险。这次没有重写旧结果。

共同样本要求分钟窗口、持仓量和盘口主快照都通过最低要求。头部多空比和滞后盘口仍可能缺失，仅以当折训练中位数填充。样本存在可用性选择。五个版本的训练、校准、预测键逐行一致，全部使用同一套分步树模型。它们用于衡量各数据源增量，不计入正式 12 项。这里独立训练的五分钟基准与全量 Split 的样本、参数和门槛存在差异。[子样本方案](micro_plan.md) · [字段覆盖](output/micro/availability.csv)
""")
code("""
check(HOME/"micro.sha256")
coverage=read("coverage",M)
table("年份 事件 分钟完整 持仓可用 头部仓位比 盘口可用 共同样本 比例",
 [[str(z.year) if not z.case else "案例",z.events,z.minute,z.oi,z.top_pos,z.book,z.common,rate(z.common/z.events)] for z in coverage.itertuples()])
sched=read("folds",M)
table("折 训练数 双侧尾部 校准数 期内非案例 执行",
 [[r.fold,r.training,r.tail,r.calibration,r.prediction,"包含" if r.usable else "不满足门槛"] for r in sched.itertuples()])
acc=read("accounts",M)
score=read("metrics",M)
inc=read("increment",M)
mech=read("mechanisms",M)
nm={"Five":"五分钟基准","Minute":"加分钟","Interest":"加持仓","Depth":"加盘口","Together":"三者全加"}
assert (score.groupby("tag").events.nunique()==1).all()
assert not acc.eligible.any() and len(inc)==8
table("时段 模型 事件 波动AUC 方向AUC 上涨AP Brier 成交 净收益 压力 回撤",

 [[period(y.tag),nm[y.key],y.events,val(y.vol_auc),val(y.direction_auc),val(y.up20_ap,4),val(y.up20_brier,5),
    y.n,gain(y.ret),gain(y.stress),gain(y.dd)] for y in score.rename(columns={"model":"key"}).merge(acc,on=["tag","key"],validate="one_to_one").itertuples()])
net=inc[inc.metric.eq("net")].set_index("key")
err=inc[inc.metric.eq("brier")].set_index("key")
table("2026相对五分钟 收益差百分点 区间 周p Holm Brier改善 周p值 币种p值 改善Holm",
 [[nm[k],val(r.improvement*100),rng(r.lo,r.hi,100),val(r.p_week,5),val(r.holm,5),val(err.loc[k,"improvement"],6),
   val(err.loc[k,"p_week"],5),val(err.loc[k,"p_asset"],5),val(err.loc[k,"holm"],5)] for k,r in net.iterrows()])
fig,axes=plt.subplots(1,2,figsize=(10.4,3.3),layout="constrained")
yy=np.arange(len(net))
axes[0].hlines(yy,net.lo*100,net.hi*100,color=blue,lw=2)
axes[0].scatter(net.improvement*100,yy,color=teal,s=43,zorder=3)
axes[0].set_title("净收益差及区块区间　百分点",loc="left")
axes[1].barh(yy,err.improvement*10000,color=[teal if x>=0 else red for x in err.improvement],height=.48)
axes[1].set_title("上行概率误差改善　Brier × 10,000",loc="left")
for a in axes:
    grid(a,"x")
    a.set_yticks(yy,[nm[k] for k in net.index])
    a.set_ylim(len(net)-.35,-.65)
    a.axvline(0,color=navy,lw=.9)
plt.show()
""")
md("""
首个满足训练至少 800 行、双侧尾部至少 40 行、校准至少 100 行的折才开始回放。早期挑战只有 2024 年上半年符合要求。2026 年每个扩展相对于同样本基准报告净额增量和上涨概率 Brier 误差改善，正数均为改善。净额按周翻号，误差按周和按币翻号取较大的 p，八项共同作 Holm。子样本并不覆盖所有成交机会，不能按抽样比例放大收益。

### 买入持续、增减仓与盘口变化

2026 年在同一七日、阶段与历史波动档比较，要求组内有满足和不满足条件的事件。参照是含入选自身的组内均值。下表依次给出可比较事件数、次日上涨至少 50% 发生率的增量、涨至少 20% 与跌至少 20% 的频率差增量，以及有保护的近似单笔净回报增量。表中所有增量以百分点计。保护标签不含实际仓位和订单冲击。以周和币种两种聚类翻号取较大 p，再跨五组、三项结果作 Holm。少于 20 个有对照的事件按 p=1。
""")
code("""
labels={"sustained":"持续主动买入","build":"抬价增仓","cover":"抬价减仓","absorb":"买盘受阻","thin":"卖侧变薄"}
s=mech[mech.tag.eq("test")]
assert len(s)==15
lines=[]
for k,name in labels.items():
    f=s[s.group.eq(k)].set_index("target")
    lines.append([name,int(f.potential.iloc[0]),int(f.chosen.iloc[0])]+[x for u in ["huge","tilt","netlong"] for x in [val(100*f.loc[u,"delta"],3),val(f.loc[u,"holm"],5)]])
table("代理 触发 可比 涨50%增量 Holm 涨跌差增量 方向Holm 回报增量 收益Holm",lines)
""")

md("""
在 30,321 条抽样事件中，20,984 条进入共同样本，含 80 条只做案例的 FIGHT。2026 年 5,405 条非案例事件中，5,390 条有完整标签，其中 695 条发生绝对涨跌至少 20%，102 条达到上涨 50%。可见样本量和独立尾部信息量差距很大。

- 增加盘口后，2026 年收益从 −0.594% 到 −0.281%，差额约 +0.312 个百分点，95% 区间 [−0.264, +0.863]。常规与压力仍亏损。三者全加的上涨概率误差改善 0.000232，方向 AUC 从 0.612 降至 0.600。八项增量的最小校正 p 为 0.75168。
- 在 842 个有组内对照的卖侧变薄事件中，保护后近似单笔回报比组内参照高 1.006 个百分点。未校正 p 为 0.03850，十五项校正后为 0.57750。抬价减仓的可比事件只有 92 个，买盘受阻只有 23 个。没有一组达到预定标准。这里不能认定主动买入、回补或挂单耗尽可以获利。

[对照账户](output/micro/accounts.csv) · [增量原表](output/micro/increment.csv) · [机制原表](output/micro/mechanisms.csv) · [逐特征缺失](output/micro/availability.csv)

## 08　可复核性与研究结论

下表分别在独立临时目录重训、回放和重建微观结构对照，逐文件对照保存结果。相同输入和环境下复算成功，只说明数字可以重现。首次树模型训练中止及只读掩码修订在[修订记录](amendments.md)保留。批次摘要属于本机记录，未由外部机构见证。
""")
code("""
rep=[]
for key,name in [("train","主模型重训"),("account","冻结分数回放"),("micro","微观结构重算")]:
    z=json.loads((HOME/("replication_"+key+".json")).read_text())
    assert z["total"]==z["byte_identical"] and not z["exact_numeric_only"]
    rep.append([name,z["total"],z["byte_identical"]])
table("隔离复算 对比文件 逐字节相同",rep)
pre=read("prefix_check",HOME)
assert pre.decisions.sum()==2272260 and pre.different.sum()==0
table("逐日分批 日期数 事件数 判断数 入选次数 树最大概率差 卷积最大概率差 入选差异",
 [[r.fold,r.active_days,r.events,r.decisions,r.selected,r.tree_max,f"{r.cnn_max:.3g}",r.different] for r in pre.itertuples()])
assert coverage.common.sum()==20984 and coverage.book.sum()==21024
assert np.isclose(inc.holm.min(),.75168) and np.isclose(s.holm.min(),.5775)
assert (t.no_credit<0).all() and (t.drop5<0).all()
assert (t.holm==1).all() and (h.holm==1).all()
""")
md("""
另做了一次[分批重载检查](blind_check.py)，不读取收益标签，不重新拟合门槛。将 8 折的预测按 1,443 个 UTC 日分开打分，包含当折案例行。树模型输出未变，神经网络因分批计算最大绝对概率差约 4.77 × 10⁻⁷。189,355 个事件 × 12 个候选的 2,272,260 次入选判断全部一致。检查限于已构造的特征和是否入选，不验证实时数据延时、排序并列与实际成交。[逐折明细](prefix_check.csv)

**结论为 0 项通过。** 方向模型在已知发生大涨跌的条件下有排序能力，控制预测波动和阶段后，这个优势很小。识别到的剧烈行情也伴随显著的下跌风险。提前预警增加观察范围，未改善到足以稳定获利。盘口变化有值得查证的线索，现有证据不足以启用策略。

本次 5% 显著性水平指在规定检验假设和多重比较范围内控制误报。p 值不能解释成策略为真的概率。反复使用过去版本看过的历史，单轮校正不能覆盖跨版本的全部选择。未拒绝零假设同样不能证明所有信号严格等同于随机。不会为凑够两项而重调已经评估的门槛。

**下一步研究条件。** 若要复核卖方流动性变化，需要在未参与设计的时段对齐逐笔主动成交和深度变化，区分成交消耗与报价撤回，并记录缺档和实际接收时刻。单独保留没有触发异动的同时间、相近流动性对照。对于抢先入场，应同时记录每次被占用的名额与错失的备选，预先确定成本和两类独立假设，再封存预测、等待结果。现有 2026 年回放不能充当这些假设的独立验证。

[完整验收与失败原因](output/final.csv) · [历史可计数项](output/historical.json) · [正式准入](output/accepted.json) · [复算顺序与数据索引](README.md)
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
    nb.write(book, ROOT/"Review_v5.ipynb")
    exporter = HTMLExporter(template_name="lab",exclude_input=True,exclude_input_prompt=True,exclude_output_prompt=True)
    page, _ = exporter.from_notebook_node(book)
    page = re.sub(r"<script\b.*?</script\s*>", "", page, flags=re.S|re.I)
    page = re.sub(r'<link\b[^>]+(?:https?:)?//[^>]*>', "", page, flags=re.I)
    page = re.sub(r'<title>.*?</title>', '<title>V5 提前识别与极端行情的方向</title>', page)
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
    assert page.count('src="data:image/png;base64,') == 5 and page.count('<table') >= 14
    for desc in ["方向分组的极端行情发生率和条件上涨率","FIGHT 的首次成交与时序模型模拟进出","两个复核期十二账户收益、压力和区间","四个代表账户的累计净收益","微观结构的同样本增量对照"]:
        page = page.replace("No description has been provided for this image",desc,1)
    (ROOT/"Research_v5.html").write_text(page,encoding="utf-8")
    print(f"Executed {len(book.cells)} cells in quant, embedded {page.count('<table')} tables and 5 figures.")


if __name__ == "__main__":
    build()
