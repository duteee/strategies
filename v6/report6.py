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
# 做空能否改善异动策略？

**V6　·　USDT 线性永续合约　·　五分钟决策　·　截至 2026-12-13 UTC**

**十个账户中，零个通过开发验证，零个同时通过两段历史验收。** 本轮包括六个纯空账户（含一个原样反向对照）、三个双向账户和一个同信号纯多对照。按同一套路径打分和仓位限制，2026 年开放空单后收益从 +0.076% 变为 −0.127%，差额 −0.203 个百分点，区间跨零。下面的收益均为模拟，没有实盘或新的盲测。

2026 年九个账户的空头部分中，八个有正的价格损益，九个净损益都为负。再加速或回踩收复后做空是一个有代表性的例子。1,335 笔合计价格收益 2,224.71 USDT，扣资金费 1,320.28、成交成本 653.78 和异常处罚 265.77，合计净亏 15.12 USDT。下文使用未舍入值计算。

[研究协议](protocol.md)　·　[已执行 Notebook](Review_v6.ipynb)　·　[逐项失败原因](output/final.csv)　·　[复核说明](README.md)

## 01　先确认原策略的方向

[V5](../v5/Research_v5.html) 十二个账户都只做多。它们保存的反向交易用于检验随机选择多空方向的原假设。[V4](../v4/output/final.csv) 曾单独测试冲高破位空和负期望空，两个方案的开发验证、早期及近期复核都未通过。这里把原方向反手、独立下跌打分和共享容量的双向组合分开。

以 V5 入选的 Direct 原始订单做对照。保持每笔的标的、入场时间、数量与优先级，空头遇到上涨会触发独立的保护退出。逐笔核对反向交易的退出时刻及净额。持仓变化还会改变资金费、换手与冲击成本。单纯把历史多单利润取负会得到错误的数字。
""")
code("""
from shared6 import *
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import matplotlib.dates as mdates
from IPython.display import display,HTML
D=HERE/"diagnostics"
for f in (METHOD,PREDICT,VALID,AUDIT):
    verify(f)
def read(name,where=STORE):
    return pd.read_csv(where/(name+".csv"))
def table(headers,rows):
    display(HTML(pd.DataFrame(rows,columns=headers.split()).to_html(index=False,classes="audit",border=0)))
def pct(v):
    return "—" if pd.isna(v) else f"{v:+.3%}"
def fmt(v,n=3):
    return "—" if pd.isna(v) else f"{v:.{n}f}"
def ci(l,h):
    return f"[{100*l:.3f}, {100*h:.3f}]"
def name(tag):
    return {"external":"早期复核","test":"2026","valid":"开发验证"}[tag]
v,e,t=[read(s).set_index("key",drop=False) for s in TAGS]
dec=read("final")
assert not v.pass_valid.any() and not dec.historical_pass.any()
assert json.loads((STORE/"accepted.json").read_text())==[]
old=[]
for tag,new in zip(TAGS,[v,e,t]):
    base=read(tag,PRIOR/"output")
    assert len(base)==12 and (base.n==base.longs).all()
    a=base[base.key.eq("Direct")].iloc[0]
    m=new.loc["Mirror"]
    assert m.n==a.n and m.shorts==a.n
    old.append([name(tag),a.n,pct(a.ret),pct(-a.ret),pct(m.ret),pct(m.funding),pct(m.stress)])
table("窗口 笔数 原纯多 简单取负（错误） 反向重放 空头资金费 反向压力",old)
navy,teal,red,blue,gold="#193650","#007d75","#bb4937","#537fa0","#ae7a21"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
        "font.size":10,"figure.dpi":120,"axes.unicode_minus":False,"axes.titlecolor":navy,
        "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bdceda","xtick.color":navy,"ytick.color":navy})
def grid(ax,which):
    ax.set_axisbelow(True)
    ax.grid(axis=which,color="#e2e9ec",linewidth=.8)
""")
md("""
## 02　选股与模型

保留 V5 五种向上异动及提前预警，在同一市场增加 100,075 个冲高破位事件，共 403,040 条事件。破位要有放量市场、24 小时振幅至少 10%，此前曾相对滚动日低上涨至少 18%，现从日高回落 4.5% 到 35%，半小时跌至少 2.5% 并收盘跌穿此前六根低点。这仍限定在异动币，结论不覆盖一般横盘和所有熊市做空方式。[V5 起步条件](../v5/protocol.md) · [破位条件](../v4/stages.py)

- **Mirror、Down、Switch、Neural** 只看原 V5 五类事件。Mirror 原样反手，Down 估计 24 小时下跌至少 20% 的概率。Switch 看上涨与下跌概率的差，绝对值过门槛后正多负空，Neural 使用同一公式和原双输出时序卷积。后面三项都过滤掉预测波动低于校准中位数的事件。
- **Fade、Break、Guard** 分别在再加速或回踩收复、冲高破位、预计挤空风险不超过校准中位数的事件中预测做空净回报。风险由单独训练的分类器估计，目标是持有期任一收盘涨幅达到 15%。
- **PathLong、PathShort、PathBoth** 的原始信号完全相同。两套 LightGBM 回归分别预测多空净收益。破位只考虑空，其他阶段取预测较高者，分数相等放弃。仅在优胜方向预期为正且越过统一门槛时入选。三个账户分别保留多、空或两者，独立进行仓位分配。

各折使用训练期最近可用的过往样本，预测前隔离至少一个完整持有期，另留 60 天估计门槛。训练特征包括历史对数价格趋势残差、去趋势小时收益、收缩 BTC 贝塔相对表现、量价、主动成交与资金费。模型不接收绝对价格、日期或币名。仅完整历史标签进训练，保留未来标签缺失的预测行。新回归目标计每侧 10 基点、不同方向各自的保护退出和所有不利资金费。有利资金费不计，单笔盈利目标上限 100%，不截断亏损。该上限只影响训练。模拟账户按实际路径计价。各方案的第 90 百分位门槛取自各自校准池。[训练程序](train6.py) · [最后一折参数](models/frozen/design.json)

Qlib 数据源与上一轮保持一致，[529 个合约的快照记录](../v5/snapshot_check.csv)及历史资料通过原清单验证。账本使用定制 Python 回放器，另用 Qlib 检查这轮 30 个账户时段的累计净收益和年化信息比率。早期从 2021 年开始扩窗训练，近期自 2024 年 7 月重新训练，2026 年不滚动更新。FIGHT 仅作已知案例，不进训练、校准与任何正式收益。
""")
code("""
folds=read("folds",MODEL)
assert (folds.latest+DAY<=folds.split).all()
table("预测起日 截止含 训练行 删失行 校准行 预测行 破位行 案例行",
 [[str(date(r.first).date()),str(date(r.right-1).date()),r.training,r.censored,r.cal,r.events,r.breaks,r.case] for r in folds.itertuples()])
table("账户 策略 验证Q3 验证Q4 验证合计 早期复核 早期压力 2026 近期压力",
 [[k,LABELS[k],pct(v.loc[k,"q3"]),pct(v.loc[k,"q4"]),pct(v.loc[k,"ret"]),pct(e.loc[k,"ret"]),pct(e.loc[k,"stress"]),pct(t.loc[k,"ret"]),pct(t.loc[k,"stress"])] for k in LABELS])
fig,axes=plt.subplots(1,2,figsize=(10.4,4.1),layout="constrained",sharey=True)
for ax,tab,title in zip(axes,(e,t),("2022 年至 2024 年上半年","2026 年至 12 月 13 日")):
    y=np.arange(len(tab))
    ax.axvline(0,c=navy,lw=1)
    ax.hlines(y,100*tab.lo,100*tab.hi,color="#90adc4",lw=2)
    ax.scatter(100*tab.ret,y,s=26,color=teal,label="净收益",zorder=4)
    ax.scatter(100*tab.stress,y,marker="x",color=red,label="压力",zorder=4)
    ax.set_yticks(y,list(LABELS))
    ax.set_ylim(len(tab)-.45,-.65)
    ax.set_title(title+"　95% 区块区间",loc="left")
    grid(ax,"x")
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.055))
plt.show()
""")


md("""
## 03　空头的价格收入去了哪里

下表只统计每个账户实际成交的空单。多头对照没有空单，因此只有九行。每笔按方向计算价格损益和结算，从中扣掉双边交易费用、冲击及异常处罚。金额除以固定初始本金 100,000 USDT。资金费参考[币安合约结算说明](https://www.binance.com/en/support/faq/detail/360033525031)，正费率时空方收取，负费率时空方支付。入场棒开盘结算不计，平仓棒开盘结算计入。早期以合约开盘价近似结算标记价格。[逐侧账本](diagnostics/legs.csv) · [分阶段](diagnostics/stages.csv)

正常情形在信号棒收盘后等待完整五分钟，以后一根的 VWAP 模拟入场。每侧 10 基点另加冲击，最迟持满 24 小时。多单收盘跌 15% 或空单收盘涨 15% 后再等完整一棒退出。联合压力每侧 20 基点，进出各再延迟五分钟，按新路径重做保护。没有挂单队列、逐笔成交或强平价格模拟。
""")
code("""
legs=read("legs",D)
s=legs[legs.tag.eq("test")&legs.side.eq(-1)].set_index("key")
assert len(s)==9 and s.net.lt(0).all() and s.price.gt(0).sum()==8
np.testing.assert_allclose(s.price+s["carry"]-s.cost-s.penalty,s.net,atol=1e-11)
table("2026空头 笔数 胜率 价差 资金费 费用与冲击 异常处罚 净贡献 每笔平均分钟",
 [[k,int(r.n),f"{r.win:.2%}",pct(r.price),pct(r["carry"]),pct(-r.cost),pct(-r.penalty) if r.penalty else '0.000%',pct(r.net),fmt(r.held,1)] for k,r in s.iterrows()])
fig,axes=plt.subplots(1,2,figsize=(10.4,3.7),layout="constrained")
for a,k in zip(axes,("Fade","PathBoth")):
    r=s.loc[k]
    ch=np.array([r.price,r["carry"],-r.cost,-r.penalty])*CASH
    yy=np.r_[0.,np.cumsum(ch)]
    a.bar(np.arange(4),ch,bottom=yy[:-1],width=.67,color=[teal,red,red,red])
    a.bar(4,yy[-1],color=navy,width=.67)
    for j,level in enumerate(yy[1:]):
        a.plot([j+.335,j+.665],[level,level],color="#879ca8",lw=.8)
    top=max(yy)-min(yy)
    for j,h in enumerate([*ch,yy[-1]]):
        pos=max(yy[j],yy[j+1]) if j<4 else max(0,h)
        a.text(j,pos+.028*top,("0" if h==0 else f"{h:+,.0f}"),color=navy,ha="center",va="bottom",fontsize=9)
    a.set_ylim(min(yy)-.11*top,max(yy)+.21*top)
    a.axhline(0,color=navy,lw=.8)
    grid(a,"y")
    a.set_title(k+"　空头损益分解　USDT",loc="left")
    a.set_xticks(range(5),["价差","资金费","交易成本","异常处罚","净额"])
plt.show()
table("2026空头 触保护 退出涨超15% 退出涨至少20% 盘中涨至少20% 最大退出涨幅 最差单币种 最差单净回报",
 [[k,int(r.triggered),int(r.past_guard),int(r.gap20),int(r.peak20),pct(r.worst_exit),r.worst_sym,pct(r.worst)] for k,r in s.iterrows()])
""")
md("""
盘中涨幅只看进出之间的完整棒。保护触发按收盘，退出涨超 15% 的计数限于触发保护者。退出价、最差单净回报与盘中最高价可能落在不同订单。最差单净回报分母为该单入场名义额。退出缺失时账本使用入场价占位并处罚，价格列不能视作观察到的真实成交。异常单按至少损失整笔名义额处理，空头真实亏损可能更大。历史回放无法确定交易所真实可成交价格。

- Fade 中有一笔 PUMPBTCUSDT 退出数据缺失，按约定保留处罚。略微亏损的结果对这类记录敏感。Break 有一笔 TAKEUSDT 的模拟成交额超过该棒总成交额，已处罚且未通过容量限制。
- Guard 的空单胜率为 56.14%，2,175 笔中仍有 15 笔退出价较入场上涨至少 20%。它的常规净回报是 −0.840%，压力为 −2.451%。
- PathBoth 的 329 笔空单贡献价格收益约 334 USDT，净付资金费约 476 USDT，交易成本约 127 USDT。即使没有空头异常处罚，该部分仍亏约 269 USDT。

[Fade 空头逐笔](diagnostics/test_Fade_shorts.parquet)　·　[双向账户空头逐笔](diagnostics/test_PathBoth_shorts.parquet)　·　[资金费档案限制](../v4/qa/funding_review.md)

## 04　加上空单后，组合发生了什么变化

各账户最多十个预留名额，单笔不超过 500 USDT 的目标名义上限，还受波动和近期成交额的约束。预留至最长持有期，同币多空互斥。按同一时点绝对分数从高到低排序，允许空仓，方向可以不均衡。组合没有强制市场中性。以下把纯多账户 PathLong 和双向账户 PathBoth 的每一笔多单按合约与信号时点配对。共有多单的数量和退出收益逐笔一致。空单占用名额也可能使以后出现新的可成交多单。
""")
code("""
cap=read("capacity",D)
np.testing.assert_allclose(cap.change_long+cap.short_net,cap.delta,atol=1e-11)
table("窗口 原多头收益 多单相同 多单失去 多单新增 多单净变化 新增空单 空头贡献 双向合计 两者之差",
 [[name(r.tag),pct(r.standalone),r.common,r.lost,r.new,pct(r.change_long),r.shorts,pct(r.short_net),pct(r.both),pct(r.delta)] for r in cap.itertuples()])
fig,axes=plt.subplots(1,2,figsize=(10.4,3.7),layout="constrained")
for a,tag in zip(axes,("external","test")):
    for k,color in zip(["PathLong","PathShort","PathBoth"],[teal,red,navy]):
        z=read(k+"_daily",STORE/tag)
        a.plot(pd.to_datetime(z.date),100*z.net.cumsum(),color=color,label=k,lw=1.4)
    a.set_title(name(tag)+"　各账户累计净回报",loc="left")
    a.axhline(0,color="#92a6b1",lw=.7)
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    a.xaxis.set_major_locator(mdates.MonthLocator(interval=5 if tag=="external" else 2))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    grid(a,"y")
    a.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.09),ncol=3,fontsize=8.5)
plt.show()
pairs=pd.concat([read(tag+"_pairs") for tag in ("external","test")])
table("窗口 账户 参照 增量百分点 95%区间 单侧周p 三项Holm",
 [[name(z.tag),z.model,z.baseline,fmt(100*z.delta),ci(z.lo,z.hi),fmt(z.p,5),fmt(z.holm,5)] for z in pairs.itertuples()])
""")
md("""
2026 年双向模型的多单替换净增加 0.066 个百分点，新增空单贡献 −0.269 个百分点。最终相对纯多减少 0.203 个百分点。其 95% 区块区间为 [−1.865, +1.543] 个百分点。尚不能确定加入空单在总体上有利或有害。前两组对照同时改变了阈值和方向，第三组才固定了两边的原始信号。单独做空账户有自己的可用容量，其收益不能直接加到多头账户。[多头订单变化](diagnostics/test_long_changes.parquet) · [组合贡献](diagnostics/capacity.csv)
""")


md("""
## 05　统计与经济验收

开发验证要求两季度和压力情形都盈利，至少 40 笔、15 个币种。历史复核的每个阶段都需要 100 笔、30 个币种、60 个入场日，扣去最佳币种、最佳周、有利资金费、异常按全损和联合压力后均盈利。还检查成交容量和四因子日截距的 HAC 95% 下界。近期另要求前八月、Qlib 对应的最近 90 天及进出价一分钟不利偏移的敏感性均为正。

每个复核期对每个账户做五项单侧符号随机化检验，各 99,999 次。前两项固定订单和数量，按每次、每周对一笔订单的正反向净额半差翻号，反向使用自身保护和资金费。其余三项分别对周净额、周扣 BTC 净额及逐币净额翻号。取最大 p，再在十个账户内作 [Holm 校正](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)。两期均须通过 5% 门槛。另将 V5 的十二项合并校正作敏感性对照。翻号依赖零假设下的对称性和组间可交换性，重用历史不能通过一次多重校正消除。区间用 7 日循环区块重抽 20,000 次。

日截距扣除 BTC、ETH 相对 BTC、山寨币相对 BTC 和动量，HAC 滞后 7 日。回归仅使用因子存在的日期，全部窗口均保留账户其他日期。下表截距下界单位为基点 / 日。胜率与回报按账户报告。高胜率本身不满足验收门槛。
""")
code("""
for tag,tab in [("external",e),("test",t)]:
    table(name(tag)+" 多单 空单 币种 入场日 胜率 净收益 回撤 去正费 去最佳币 去最佳周",
       [[z.key,z.longs,z.shorts,z.coins,z.days,f"{z.win:.2%}",*[pct(q) for q in (z.ret,z.dd,z.no_credit,z.drop_coin,z.drop_week)]] for z in tab.itertuples()])
    table(name(tag)+" 逐笔方向 周方向 周净额 周扣BTC 按币 最大p 十项Holm 22项Holm 截距下界",
       [[z.key,*[fmt(q,5) for q in (z.p_coin,z.p_week_side,z.p_week_net,z.p_week_btc,z.p_symbol,z.raw,z.holm,z.pool22)],fmt(z.lo_bp)] for z in tab.itertuples()])
table("2026 前八月 最近90天 分钟不利 缺分钟笔数 去最佳五笔 异常数 超容量 疑问结算笔数 疑点全损",
 [[z.key,pct(z.early_return),pct(z.qlib_return),pct(z.minute),z.missing_minutes,pct(z.drop5),z.anomaly,z.over_volume,z.suspected,pct(z.gap_floor)] for z in t.itertuples()])
""")
md("""
Break 早期有 1.445% 的净收益，逐笔随机方向检验 p 为 0.00756，周净额 p 为 0.19195，周扣 BTC 后为 0.21708。十项校正后为 1。2026 年回报 −0.600%。早期有相对方向优势的迹象，尚不足以支持跨时期盈利。九个涉及做空的账户都没有通过验证期要求。对全部十个账户继续展示复核结果能完整披露失败及诊断，不能通过后期表现补救早期筛选。

## 06　FIGHT/USDT 是否适合反手

只在正式评价结束后取 2026 年 11 月 28 日起的评分，按每个模型重建包含 FIGHT 的全市场排队。单币回放不受其他币的名额竞争，混合排队只报告最终可进入的 FIGHT 交易。盈亏单位为 USDT，时间为 UTC 信号收盘。没有将这些盈利回填正式回测，未扣该币挤出的其他交易。空白表示没有取得名额。
""")
code("""
f=read("fight",D)
table("案例 信号 单币成交 排队成交 首次信号 首次方向 多单 空单 多单净额 空单净额 净额",
 [[r.key,r.opportunities,r.solo,r.filled,"—" if pd.isna(r.first) else r.first[5:16],{1:"多",-1:"空",0:"—"}[r.side],
   r.longs,r.shorts,fmt(r.long_net,2),fmt(r.short_net,2),fmt(r.net,2)] for r in f.itertuples()])
checks=[]
for k in ("fit","account"):
    r=json.loads((HERE/f"replica_{k}.json").read_text())
    assert r["files"]==r["identical"] and not r["different"] and r["predictions"]==digest(PREDICT)
    checks.append(["重训" if k=="fit" else "回放",r["files"],r["identical"]])
assert len(read("qlib",D))==30
table("复算 比较文件 逐字节相同",checks)
""")
md("""
本例 PathLong 进入九笔多单，模拟净额 +197.70 USDT。PathBoth 进入八笔多单和一笔空单，合计 +96.96 USDT，其中空单 −12.88 USDT。两个账户的差额还包含同币预约与其他标的竞争导致的多单变化。Mirror 单独反手净亏 177.62 USDT。FIGHT 是研究起点，不能拿来证明选币成功。

**研究决定**　多空都纳入后续研究的可选方向。本轮没有足够证据接纳新策略。最值得复核的限制是空头的实际资金费负担和退出风险。若研究持有至下次结算前后的决策，需要逐时点可见的预估费率和可验证的历史发布时间，不能提前知道最终结算值。后续须使用未参与设计的新时段。

[案例明细](diagnostics/fight.csv) · [多空模型预测](models/frozen/scores.parquet) · [净值与仓位](output/test/PathBoth_5m.parquet) · [研究复算](README.md) · [准入清单](output/accepted.json)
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
    nb.write(book, ROOT/"Review_v6.ipynb")
    exporter = HTMLExporter(template_name="lab",exclude_input=True,exclude_input_prompt=True,exclude_output_prompt=True)
    page, _ = exporter.from_notebook_node(book)
    page = re.sub(r"<script\b.*?</script\s*>", "", page, flags=re.S|re.I)
    page = re.sub(r'<link\b[^>]+(?:https?:)?//[^>]*>', "", page, flags=re.I)
    page = re.sub(r'<title>.*?</title>', '<title>V6 做空能否改善异动策略</title>', page)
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
    assert page.count('src="data:image/png;base64,') == 3 and page.count('<table') == 14
    for desc in ["双向与单向账户在两段历史的收益与区间","做空价差、资金费、费用及异常处罚归因","共用原始信号的三个账户收益曲线"]:
        page = page.replace("No description has been provided for this image",desc,1)
    (ROOT/"Research_v6.html").write_text(page,encoding="utf-8")
    print(f"Executed {len(book.cells)} cells in quant, embedded fourteen tables and three figures.")


if __name__ == "__main__":
    build()
