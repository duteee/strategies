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
# 结算前，模型能判断该不该等吗？

**V8　·　条件开仓与提前平仓　·　五分钟异动交易　·　截至 2026-12-13 UTC**

**六项新候选中两项通过开发验证，零项通过两段历史验收。** 四项固定时点对照中两项也通过验证。早期和近期六组择时差额的校正 p 全部为 1。V7 使用过相同历史，本次检验针对新提出的机制，无法作为独立前瞻证据。

|问题|结果|
|---|---|
|衰竭空单遇到预计付费应提前平仓吗？|2026 年有 480 笔实际提早平仓，其中 196 笔改善。省下净资金费 2.160 个百分点，错过价差 3.112 个百分点，账户少赚 0.941 个百分点。|
|损失主要发生在哪一段？|平仓后最初 15 分钟价差加资金费少赚 0.106 个百分点。到原退出之间再少赚 0.846 个百分点。短窗口预测不足以支持整笔平仓。|
|多头学到开仓优势了吗？|2026 年同样 2,551 笔选择，模型择时赚 0.629%，始终提前赚 1.226%，始终等待赚 0.319%。三者在联合压力下均亏损。|

[V7 原始研究](../v7/Research_v7.html)　·　[本轮预设方法](protocol.md)　·　[完整失败原因](output/final.csv)　·　[已执行 Notebook](Review_v8.ipynb)　·　[复算说明](README.md)

## 01　如何把预测转成比较

沿用 V7 的 Qlib 快照、历史永续面板和因果时钟。t 棒收盘后做决策，普通行情截至 t 收盘，结算和合约溢价仅使用 t−1 及更早。E 是预报的结算时点，E=t+6，t 棒收盘距 E 还有 25 分钟。预测时不知道后来的真实结算和价格。费率采用 [历史代理](../v7/proxy7.py)，未获得交易终端的完整预报轨迹。[时点及费率复核](../v7/audit/README.md)

1. **短时跨越 Span**。在 V7 的结算前异动中选币，要求此前日内上冲幅度至少 18%，另有流动性、振幅、近期结算与信号历史要求。不限制资金费方向。E−20 分钟棒 VWAP 入场，E+5 分钟棒退出。只选预期净收益为正且超过 20 基点和校准第 90 百分位的机会。
2. **条件开仓 Switch**。模型估计提前减等待的净收益差 Lead。选币分数为等候收益加 Lead 的正部，门槛同上，各自校准。Lead 为负才等到 E+5 分钟入场。最长持有终点固定在提前入场加六小时。Now 固定提前，Late 固定等候。对照使用完全相同的订单、数量和名额。
3. **条件退出 Exit**。空头复用 V7 衰竭做空 Fade，多头复用启动做多 Start，在已入选且预约后的在途信号中重新评估。预计付费至少五个基点且 Stay 低于 −10 基点，才在 E−10 分钟棒平仓。价格保护有优先权。Stay 估计继续持有到 E+5 分钟比提早平仓的贡献，不假定退出后能重新进场。

账户后缀 S 为空头，L 为多头。每个账户独立使用 100,000 USDT，单笔目标至多 500，流动性与波动率进一步限量。同币不重叠，预约上限十个。双边各 10 基点另计冲击，收盘逆向 15% 触发退出，延迟一根完整棒后模拟成交。异常至少整笔名义损失，空头不截断真实亏损。联合压力每侧 20 基点，进出各再延迟五分钟，重走价格保护和资金费路径。FIGHT 全程排除。
""")
code("""
from base8 import *
from IPython.display import HTML,display
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
require(SPEC,PRED,LOCK,DONE)
DIAGNOSTICS=HOME/"diagnostics"
def read(name,folder=RESULT):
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
def diag(name): return read(name,DIAGNOSTICS)
final=read("final")
assert not final.historical_pass.any() and list(t.index)==list(e.index)==list(v.index)==KEYS
assert list(v[v.pass_valid].key)==["SwitchL","ExitL","NowL","LateL"]
assert json.loads((RESULT/"accepted.json").read_text())==[]
series=["external","valid","test"]
study_rows=[]
for k,(_,l,r,n) in sorted(FOLDS.items(),key=lambda item:item[1][1]):
    f=json.loads((MODEL/k/"summary.json").read_text())
    assert f["expiry"]+DAY<=f["split"]
    study_rows.append([k,l,r,f["rows"],f["censored"],f["cal"],f["events"]]+[fmt(1.e4*f["thresholds"][s],1) for s in KEYS[:4]])
table("折 起日 结束日 训练 删失 校准 预测 SpanS SpanL SwitchS SwitchL",study_rows)
""")
md("""
结束日不含当天，末四列是基点门槛。早期自 2021 年、近期自 2024 年 7 月分别扩窗。训练用 128 个可见输入，含历史去趋势特征、相对 BTC 收益、成交、已结算费率及溢价。每折训练八个树模型，对应两侧各四个目标，共 64 个独立回归器。每个 XGBoost 回归器 64 轮，深度 3，学习率 0.06，L2 为 15，叶最小权重 100。预留 60 天只校准门槛，此前再隔离 24 小时。2026 年不重训。

目标使用完整六小时路径筛除缺标样本，含不利资金费，不计有利资金费。除等待入场模型外，对已预估的应付费用作单独调整，训练时加回，推断时扣除。Lead 对两条各自有止损的净额路径做差，使用同一数量与归一分母。Stay 比较两种平仓时间的成本与价格差，不模拟重新入场。完整账本计入双向真实费率。

## 02　预测有没有抓住择时差异

预报需要支付至少 5 基点的各侧事件，按 6 小时标签完整的样本比较。IC 为跨币与时间的 Spearman 秩相关，均值与绝对误差用基点表示。正负预测组依各自预测的零点切分，下表给出每组实际平均值，独立于账户筛选和仓位竞争。事件重合，未对行数作独立样本推断。
""")
code("""
quality=diag("quality")
pay=quality[(quality.pool=="pay")&quality.target.isin(["lead","stay"])]
table("时段 侧 预测量 样本 估计 实际 IC 符号一致 正预测组实值 负预测组实值 绝对误差",
 [[tag(n),z.side,z.target,z.n,fmt(z.pred*1e4,2),fmt(z.obs*1e4,2),fmt(z.ic,4),rate(z.sign_match),
   fmt(z.pos*1e4,2),fmt(z.neg*1e4,2),fmt(z.mae*1e4,2)] for n in series for z in pay[pay.tag.eq(n)].itertuples()])
fig,axs=plt.subplots(1,2,figsize=(10.45,3.35),layout="constrained")
for a,metric,title in zip(axs,["lead","stay"],["提前开仓相对等待","跨越结算相对提前平仓"]):
    df=pay[(pay.side=="S")&(pay.target==metric)].set_index("tag").loc[series]
    y=np.arange(len(df))
    a.barh(y-.16,df.pos*1e4,height=.3,color=teal,label="模型预测正")
    a.barh(y+.16,df.neg*1e4,height=.3,color=red,label="模型预测负")
    a.axvline(0,color=navy,lw=.7)
    a.set_title(title+"　空头实值",loc="left",fontsize=12)
    a.set_yticks(y,[tag(q) for q in series])
    a.invert_yaxis()
    a.set_xlabel("每笔平均增量　基点")
    a.legend(ncol=2,loc="upper center",bbox_to_anchor=(.5,-.25),frameon=False)
    grid(a,"x")
plt.show()
""")
md("""
**2026 年问题出在等待成本预测。** 在 15,496 个预计空头付费、具有完整标签的事件里，提前入场平均优势为 11.60 基点。模型预测提前有利的样本实际多赚 7.11 基点，判为应该等候的样本反而多赚 14.26 基点。排序 IC 从早期 +0.0474 变为近期 −0.0427。图中预测为负的样本在近期依然给出正的平均值。模型无法稳定地区分哪一笔值得等待。V7 的费率误差表只统计正确命中时刻的事件，分母与这里的完整价格路径不同。

[按池、方向与目标的诊断](diagnostics/quality.csv) · [2026 逐事件预测与实值](diagnostics/test_observed.parquet) · [训练程序](fit8.py) · [最终模型门槛](fit/frozen/summary.json)
""")


md("""
## 03　同一批订单，模型真的改善了执行吗？

六项配对比较固定选币、预约和下单数量。表中模型减去基准，所有贡献均为账户百分点，正值表示改善。改动数只统计双方都成交且实际入场或离场时点不同的订单。费用包含交易费、冲击和异常处理的差额。完整账户差额包括任何单侧未成交。
""")
code("""
pairs=diag("pairs")
ordinary=pairs[pairs.variant=="trades"].copy()
stress=pairs[pairs.variant=="stress"][["tag","model","baseline","pnl"]].rename(columns={"pnl":"pressure"})
ordinary=ordinary.merge(stress,on=["tag","model","baseline"],validate="one_to_one")
table("时段 模型 基准 共同成交 有改动 改善 价差 资金费 费用 净增 压力增量",
 [[tag(n),z.model,z.baseline,z.common,z.changed,z.improved,pt(z.price),pt(z.funding),
   pt(z.fees+z.penalty),pt(z.pnl),pt(z.pressure)] for n in series for z in ordinary[ordinary.tag.eq(n)].itertuples()])
effect=pd.concat([read(q+"_pairs") for q in ("external","test")],ignore_index=True)
table("时段 模型 基准 净增 95%区间 p Holm",
 [[tag(z.tag),z.model,z.baseline,pt(z.delta),ci(z.lo,z.hi),fmt(z.p,5),fmt(z.holm,5)] for z in effect.itertuples()])
fig,axs=plt.subplots(1,2,figsize=(10.5,3.6),layout="constrained")
for a,n in zip(axs,("external","test")):
    s=effect[effect.tag==n].reset_index(drop=True)
    y=np.arange(len(s))
    a.axvline(0,c=navy,lw=.9)
    a.hlines(y,s.lo*100,s.hi*100,color=grey,lw=3)
    a.scatter(s.delta*100,y,s=34,c=np.where(s.delta>0,teal,red),zorder=3)
    a.set_yticks(y,s.model+" − "+s.baseline,fontsize=9)
    a.set_xlim(-2.4,1.6)
    a.invert_yaxis()
    a.set_title(tag(n)+"　择时损益增量与 95% 区间",loc="left",fontsize=11.5)
    a.set_xlabel("百分点")
    grid(a,"x")
plt.show()
""")
md("""
检验用完整日收益差按七日组单侧翻号 99,999 次，每段对六项做 Holm 校正。区间按七日循环区块重抽 20,000 次。两段全部区间包含零。2026 年条件开仓空头有 911 次等待，对照全部提前，改善 438 笔。相对全部等候则少赚 0.409 个百分点。开仓模型没有显著优于任一对照。

### 资金费省下了，价格收益在哪一段流失？

以下为判定后的记账拆分。比较 Exit 与原账户，对每笔实际提前平仓的订单，先看提前退出价到 15 分钟后同一币的成交均价，再看到原型的退出价。原型更早离场就截到该处。两段按真实名义额和各期间的结算拆分，只在实际成交计成本。中间点仅用于分解，未构造新的交易。
""")
code("""
early=diag("early")
early["during"]=early.price15+early.fee15
early["later"]=early.after_price+early.after_fee
np.testing.assert_allclose(early.during+early.later+early.costs,early.net,atol=1.e-10)
table("时段 账户 触发 提早 改善 前15分价差 前15分费用 后续价差 后续费用 其他 净变化",
 [[tag(n),z.key,z.flags,z.changed,z.won,pt(z.price15),pt(z.fee15),pt(z.after_price),pt(z.after_fee),pt(z.costs),pt(z.net)]
 for n in series for z in early[early.tag.eq(n)].itertuples()])
fig,axs=plt.subplots(1,2,figsize=(10.6,3.5),layout="constrained")
for a,col,desc in zip(axs,["S","L"],["衰竭空头","启动多头"]):
    s=early[early.key.eq("Exit"+col)].set_index("tag").loc[series]
    y=np.arange(3)
    for j,(k,name,c) in enumerate([("during","最初 15 分钟",blue),("later","余下持有期",red),("net","含成本合计",teal)]):
        a.barh(y+(j-1)*.235,s[k]*1e5,height=.20,label=name,color=c)
    a.set_title(desc+"　提前退出的影响",loc="left",fontsize=12)
    a.set_yticks(y,[tag(n) for n in series])
    a.invert_yaxis()
    a.axvline(0,c=navy,lw=.8)
    a.set_xlabel("账户增量　USDT")
    a.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.26),fontsize=8.4)
    grid(a,"x")
plt.show()
""")
md("""
2026 年 ExitS 的 482 笔费率退出标志中，两笔恰逢原型也在同一棒退出，实际改变 480 笔，其中 477 笔原本会至少多持有 15 分钟。前段价差损失约 655 USDT，资金费改善 548 USDT。后段价差损失 2,458 USDT，资金费改善 1,612 USDT。交易成本及处罚改善约 11 USDT。账户净损失约 941 USDT。**判定整笔退出需要评估原仓位余下的价值，单看结算前后的几根棒有明显局限。**

[逐单提前退出](diagnostics/test_ExitS_early.parquet) · [分段归因](diagnostics/early.csv) · [改动明细统计](diagnostics/pairs.csv) · [对照代码](cut8.py)

## 04　全账户收益与敏感性

下列顺序不按盈利排名。前六项是本轮候选，最后四项只作对照。每段收益为各自期间的累计净额除以初始本金，未复利或年化。验证覆盖 2025 年后两个季度。早期为 2022 年至 2024 年 6 月。近期为 2026 年初至 12 月 13 日。
""")
code("""
table("账户 Q3 Q4 验证 验证压力 过验证 早期 早期压力 2026 近期压力",
 [[k,pct(z.q3),pct(z.q4),pct(z.ret),pct(z.stress),"是" if z.pass_valid else "否",pct(e.at[k,"ret"]),pct(e.at[k,"stress"]),
   pct(t.at[k,"ret"]),pct(t.at[k,"stress"])] for k,z in v.iterrows()])
for period,df in [("早期",e),("2026",t)]:
    table(period+" 笔数 币数 天数 胜率 回撤 年化夏普 去收款 去币 去周 去五笔 异常 超量",
    [[z.key,z.n,z.coins,z.days,rate(z.win),pct(z.dd),fmt(z.sharpe_daily,2),pct(z.no_credit),pct(z.drop_coin),
      pct(z.drop_week),pct(z.drop5),z.anomaly,max(z.over_volume,z.stress_over)] for z in df.itertuples()])
ms=diag("minute_supplement").set_index("key")
table("账户 前八月 最近90天 缺偏移笔数 分钟不利 补查未解 补查不利 价差 资金费 执行成本 处罚",
 [[z.key,pct(z.early_return),pct(z.qlib_return),z.missing_minutes,pct(z.minute),int(ms.at[z.key,"remaining"]),
   pct(ms.at[z.key,"updated"]),pt(z.price),pt(z.funding),pt(-z.fees),pt(-z.penalty)] for z in t.itertuples()])
""")
md("""
天数为入场日，最大回撤用五分钟盯市。去收款只扣不利资金费，去币、去周、去五笔独立删除最佳贡献，余下不再复投。超量取正常和压力中超出整根棒成交量较多的场景。最末表最后四列是整个 2026 复核期的损益贡献，单位为百分点。

前八月和最近 90 天各自独立回放，中间有间隔。后者对应指定 Qlib 数据，进出均采用向后移一分钟的五分钟 VWAP 与原成交价中更不利者。无法核实时按至少全损处理。补查 18 份日档后，43 笔缺失、52 个不同进出窗口全部核对成功，补充结果只在这一列展示，未替换正式验收。程序使用自建永续账本，并以 Qlib 的 risk_analysis 核对 30 条日收益曲线。分钟压力与补查无法还原真实排队、延迟、保证金及强平风险。

[开发验证](output/valid.csv) · [早期](output/external.csv) · [近期](output/test.csv) · [独立子窗口](output/windows.csv) · [一分钟补查](diagnostics/minute_supplement.csv) · [Qlib 核验](diagnostics/qlib.csv)
""")


md("""
## 05　显著性、风险与判定

保留 [V7 的经济与统计标准](../v7/protocol.md)。开发验证至少 40 笔、15 币，两个季度、合计和联合压力均正。每段复核至少 100 笔、30 币、60 个入场日。常规、压力、去收款、去最佳周和币、异常全损及四因子日截距的 95% 下界均正，无超量订单。近期前八月、Qlib 及分钟不利也要盈利。日因子为 BTC、ETH 减 BTC、其他币减 BTC、动量，采用七日 Bartlett HAC 协方差。

每账户检验同一订单的随机方向、同周随机方向、七日盯市净额、七日扣 BTC 净额和按币种净额。方向比较以实际净额与相同入场和数量下反向重放退出路径的差的一半为统计量。各自单侧翻号 99,999 次，极端次数与分母均加一。先取五项中最大 p，再分别对本轮十项、V5 至 V8 共五十项作 Holm 校正。早期及近期均要求两种校正后 p 不高于 0.05。Switch 还要在两段显著优于两种固定时点，Exit 要显著优于原型。对照账户不计为策略。

最后两列单位为每日基点。区块和按币种翻号检验依赖符号可交换假设，不能完全覆盖非平稳行情、共同市场冲击与早期未登记的研究尝试。
""")
code("""
for df,period in [(e,"早期"),(t,"2026")]:
    table(period+" 逐单方向 同周方向 七日净额 扣BTC 按币 最大p Holm10 Holm50 截距 下界",
      [[z.key]+[fmt(getattr(z,k),5) for k in [*b.inference.PRIMARY,"raw","holm","pool50"]]+[fmt(z.alpha_bp),fmt(z.lo_bp)]
       for z in df.itertuples()])
replicas=[]
for name,title in [("models","训练、校准与评分"),("accounts","成交、压力与统计")]:
    m=json.loads((HOME/(name+".json")).read_text())
    assert m["identical"]==m["count"] and not m["different"]
    replicas.append([title,m["count"],m["identical"]])
table("独立进程复算 文件数 字节一致",replicas)
""")
md("""
**单项胜过随机方向的信号不足以入选。** 2026 年 ExitL 的逐单随机方向 p 为 0.02059，同一账户七日净额检验为 0.21706。早期亏损 5.438%，近期还有超量订单。SwitchL 的 2026 年联合压力收益为 −0.513%，早期也是负值。早期与近期，十项账户的 Holm 校正结果全部为 1。

**如何理解这次失败。** 有些事件的报价下跌足以覆盖负费率，但收盘前的预测排序没有跨期稳定性。提前退出空头后，失去余下持仓的影响超过了最初 15 分钟。后续应把持有到原定退出、部分缩仓以及结算后重新开仓的全部后续现金流作为不同决策的目标。还需要此前未参与研究的时间段、当时可见的费率轨迹和流动性记录，才适合继续做确认性检验。当前数据不能证明存在两个可用策略，也不能证明所有同类策略都无效。

[正式名单](output/accepted.json) · [预先固定的核算及检验](run8.py) · [早期配对](output/external_pairs.csv) · [近期配对](output/test_pairs.csv) · [完整复算](repeat8.py) · [核对说明](README.md)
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
    nb.write(book, ROOT/"Review_v8.ipynb")
    exporter = HTMLExporter(template_name="lab",exclude_input=True,exclude_input_prompt=True,exclude_output_prompt=True)
    page, _ = exporter.from_notebook_node(book)
    page = re.sub(r"<script\b.*?</script\s*>", "", page, flags=re.S|re.I)
    page = re.sub(r'<link\b[^>]+(?:https?:)?//[^>]*>', "", page, flags=re.I)
    page = re.sub(r'<title>.*?</title>', '<title>V8 结算前，模型能判断该不该等吗？</title>', page)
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
    assert page.count('src="data:image/png;base64,') == 3 and page.count('<table') >= 12
    for desc in ["预计付费的空单预测正负组实际增量","两段历史的择时增益与区间","提前平仓后最初十五分钟和其余时段的贡献"]:
        page = page.replace("No description has been provided for this image",desc,1)
    (ROOT/"Research_v8.html").write_text(page,encoding="utf-8")
    print(f"Executed {len(book.cells)} cells in quant, embedded  {page.count('<table')} tables and three figures.")


if __name__ == "__main__":
    build()
