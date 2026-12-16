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
# 5 分钟异动研究　从首次预警到次日大涨

**V4　·　Binance USDT 永续　·　行情截至 2026-12-13 UTC　·　历史模拟**

**通过全部检验的策略为 0 个，距目标还差 2 个。** 原定 12 项中，回踩收复 C、持续上涨 E 和多阈值右尾 G 通过了开发期验证。没有一项同时达到两段历史的经济和统计要求。额外训练了两个判断涨跌先后的模型，单列为事后探索。维持[空准入清单](output/accepted.json)。

- **识别启动。** 在事后涨幅至少 50% 的 983 个单日窗口里，扫描器预警 540 次。E 选中 129 个，真正赶在观察截止前完成模拟新开仓的只有 61 个。两版都预警的行情里，新版整体更晚。
- **预测右尾。** E 选出的 2,635 个有标签事件中，次日涨至少 20% 的占 15.86%，跌至少 20% 的占 20.49%。控制阶段、七日区间和波动率后，下跌风险的增幅更大。
- **保留大盈利。** 跟踪退出 K 较同一入场 G 在 2026 年多赚 2.10 个百分点，早期历史少赚 0.64 个百分点。拟合 Q 退出也未给出稳定的增量证据。

全文的“次日”指延迟入场后满 24 小时。“收益”按每个模拟账户的 100,000 USDT 初始本金计，包含空仓时间，非标的涨幅，均未年化。时间使用数据集 UTC。候选字母限本轮使用。打开 [Notebook](Review_v4.ipynb) 可检查表格、图形和断言。

## 01　实验边界与信息时钟

[研究约定](protocol.md) 和 [程序清单](method.sha256) 先于正式拟合锁定。[修订记录](amendments.md) 说明首次运行的程序问题。2026 年曾用于旧版研究，称为历史复核。另从 [Binance 公共行情档案](https://github.com/binance/binance-public-data) 补齐一个更早市场样本。这个样本此前未用于本项目的策略选择，单独从 2021 年开始向前训练，绝不把 2025 年权重倒推到 2022 年。两段都属于回顾研究。

**数据基础。** 早期共核对 14,494 份月档，构建 302 个合约的五分钟面板。近期面板 667 个合约，沿用 V2 的合约历史和最近 90 天的微软 Qlib 快照，补主动成交量与成交笔数。逐个核对快照 529 份聚合缓存，13,603,818 个有效五分钟观察与执行数组一致，并从 Qlib 提供器重读 29 个样本合约。用 Qlib 的风险分析复核 36 组日收益总额和年化信息比率。资金费、可成交性、反向退出与五分钟盯市由 Python 事件账本处理。[行情核对](qlib_audit.py) · [历史来源](history/README.md) · [独立复核](qa/README.md)
""")

code("""
from base import *
import experiment as exp, learn
from IPython.display import HTML, display
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
assert Path(sys.prefix).name.lower() == "quant"
exp.check()
D=OUT/"diagnostics"
R=D/"race"
verify(R/"locked.sha256")
def loadcsv(path):
    return pd.read_csv(path)
def tab(head,rows):
    x=pd.DataFrame(rows,columns=head.split())
    display(HTML(x.to_html(index=False,border=0,classes="audit")))
def pct(v):
    return "—" if pd.isna(v) else f"{v:.2%}"
def gain(v):
    return "—" if pd.isna(v) else f"{v:+.2%}"
def pval(v):
    return "—" if pd.isna(v) else f"{v:.5f}"
def interval(lo,hi):
    return f"[{lo*100:.2f}, {hi*100:.2f}]"
def period(tag):
    return dict(valid="开发验证",test="2026",external="早期挑战",qlib="最近90日",early="前八月",case="案例")[tag]
navy="#183a59"
green="#008675"
rust="#bd4c31"
amber="#b98422"
slate="#62788f"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"figure.dpi":122,"font.size":10,"text.color":navy,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#c8d5df",
                     "axes.titlecolor":navy,"axes.labelcolor":navy,"xtick.color":navy,"ytick.color":navy})
def style(ax,axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color="#e1e9ef",lw=.8)
def bykey(name):
    return loadcsv(OUT/(name+".csv")).set_index("key",drop=False)
v,t,h,dec=[bykey(k) for k in ("validation","test","external","final")]
assert list(t.key)==list(h.key)==list(v.key)==list(dec.key)==list(learn.NAMES)
assert dec.loc[dec.passed,"key"].tolist()==json.loads((OUT/"accepted.json").read_text())==[]
assert list(v[v.pass_valid].key)==list("CEG")
assert len(loadcsv(ROOT/"qlib_risk.csv"))==36
for a in (t,h):
    np.testing.assert_allclose(a.raw,a[inference.PRIMARY if isinstance(inference.PRIMARY,list) else list(inference.PRIMARY)].max(axis=1))
    np.testing.assert_allclose(a.holm,inference.holm(a.raw.values))
    np.testing.assert_allclose(a.ret,a.price+a.funding-a.fees-a.penalty,atol=1e-11)
folds=json.loads((ROOT/"qa/fits.json").read_text())
assert len(folds)==8 and all(x["feature_count"]==79 and x["embargo_bars"]>=DAY for x in folds)
tab("折 预测期开始 结束日含 训练行 剔除缺标签 隔离根数 校准行 打分行",
    [[s["fold"],learn.FOLDS[s["fold"]][1],str((pd.Timestamp(learn.FOLDS[s["fold"]][2])-pd.Timedelta(days=1)).date()),
      *[f"{s[k]:,}" for k in ("training","incomplete_labels","embargo_bars","calibration","scored")]] for s in folds])
""")

md("""
**可用信息。** 近期从 2024 年 7 月开始，2025 年第三、第四季度各在季初重训，2026 年不再重训。早期挑战每半年扩窗重训。最后 60 天单独估计分数阈值，不使用校准时段标签。训练标签到期后再留至少一天。79 个输入无币名与日历日期，包含 8 小时相位、主动成交、交易笔数、已知费率与量价特征。FIGHT 全程不参与拟合。中位数逐折估计。为保持早晚时期可比，本轮没有使用 V3 的跨所、盘口和持仓量特征。训练要求完整路径，遇到缺失可能删掉本会提前退出的样本，表中列出删失数。回放时不能据未来缺档取消订单。

**去趋势和市场影响。** 只用过去 24 个小时观测的对数价格估计线性趋势，计算当前预测残差和扣趋势的一小时回报。另以向 1 收缩并限制在 0 至 3 的 BTC 贝塔计算多尺度相对收益。账本按原始可交易价格计价，另检验扣 BTC 后的周净额和日四因子截距。没有用全期双向滤波。模型同时看到趋势与残差，可能保留市场暴露。

## 02　先找启动，再看是否赶得上

每个五分钟收盘检查过去一日振幅至少 10%，一小时成交额至少 100 万 USDT，当前至少 5 万，过去 12 根全有成交且第三小值至少 1 万。最近已知结算不超过 9 小时。排除 BTC、ETH、[静态排除清单](base.py) 和案例币。每币每阶段冷却 4 小时。静态排除依赖历史代码映射，CVXUSDT 等同名代码存在误排风险。

- **首次突破和再加速** 要求严格高于先前 3 小时最高价的 1.001 倍，半小时涨至少 3.5%，一小时领先 BTC 至少 3 个百分点，成交额至少为此前 6 小时半小时均值的 1.6 倍（均值下限 5 万 USDT）。前 24 小时是否触发过相同条件决定所属阶段。
- **回踩收复和冲高破位** 要求曾从滚动低点上冲至少 18%，距日高回落 4.5% 到 35%。15 分钟回升至少 1.8% 并收复前半小时高点，或半小时跌至少 2.5% 并跌破前半小时低点。上冲幅度按过去一天各时点相对当时滚动日低点计算，最远可看近 48 小时。

**覆盖率的分母由事后收益决定。** 在两版标的交集里，每个 UTC 整点作一次锚定。若等一根入场至 24 小时后 VWAP 涨至少 50%，且行情完整，同币至少间隔 24 小时计一次。预警截至首次收盘涨到 20% 的那根，最长 12 小时。流动性子样本仅要求锚定时一小时和当前成交额过线。这个诊断不能估计随机一次预警能赚多少钱。[口径](diagnostic_plan.md) · [逐个窗口](output/diagnostics/episodes.csv)
""")

code("""
cov=loadcsv(D/"coverage.csv").iloc[:2]
tab("事后窗口 个数 V3预警 V4预警 两版均有 V4较早 V4较晚 同时 V4领先中位",
    [[label,z.n,f"{z.prior} · {pct(z.prior/z.n)}",f"{z.new} · {pct(z.new/z.n)}",z.both,z.earlier,z.later,
      z.both-z.earlier-z.later,f"{z.median_minutes:.0f} 分钟"] for label,z in zip(["全部","已有流动性"],cov.itertuples())])
entry=loadcsv(D/"entry_coverage.csv")
tab("多头方案 选中窗口 新开仓 截止前已成交 提前至少30分 及时占全部 及时占有流动性",
    [[z.key,z.selected,z.fill,z.strict,z.half_hour,pct(z.coverage),pct(entry.loc[(entry.key==z.key)&(entry['sample']=="liquid"),"coverage"].iloc[0])]
     for z in entry.loc[entry["sample"].eq("all")].itertuples() if z.key not in ("K","L")])
""")

md("""
**V4 的改进集中在覆盖范围。** 总预警率从 39.57% 提升至 54.93%，锚定时已有流动性的子样本只从 79.29% 提升到 82.38%。两版都能发现的 330 个窗口里，V4 中位晚了 35 分钟。V3 与 V4 的条件和触发频率不同，不能把覆盖率之差解释为纯模型提升。

“新开仓”只统计锚定后产生且完成模拟成交的订单。“截止前”进一步要求入场五分钟 VWAP 整根完成，且严格早于上述观察截止收盘。已有仓位和提前开仓不算。E 选中却未新开仓的 41 个窗口中，首个信号有 26 次已有同币持仓或待成交，8 次同币仍在预留期，7 次名额已满。另有 27 次开仓太晚。这个统计不衡量既有头寸的收益。[未开仓归因](output/diagnostics/attrition.csv) K、L 共用 G 入场，D、H 是空头。M、N 属于补充分析。[逐单时差](output/diagnostics/entry_times.csv)

### FIGHT/USDT　11 月 28 日后的隔离案例

先按既定规则完成全市场评估，再单列这个已经知道结果的案例。V4 首次预警比 V3 早 25 分钟，E 当时的上涨评分仅 8.87%，低于冻结门槛 12.94%。从 V4 第一次预警到 E 第一次发出交易信号，相隔 **7 小时 10 分钟**。
""")


code("""
c=pd.read_parquet(OUT/"case_scores.parquet")
ct=pd.read_parquet(OUT/"case"/"E_trades.parquet")
z=pd.read_parquet(V3/"cohort.parquet",columns=["sym","tag","t"])
old_t=int(z.loc[(z.tag=="case")&(z.sym==CASE),"t"].min())
z0=c.iloc[0]
order=ct.iloc[0]
cut=json.loads((MODELS/"frozen"/"design.json").read_text())["cut"]["E"]
assert (old_t-z0.t)*5==25 and (order.t-z0.t)*5==430 and z0.u20<cut
ticks=np.arange(*WINS["case"])
prices=bars("recent",CASE)[ticks,C].astype(float)
idx=date(ticks+1)
def cp(i):
    return prices[i-ticks[0]]
def ts(d):
    return pd.Timestamp(d).strftime("%m-%d %H:%M")
tab("节点 UTC 价格 说明",[
    ["V4 首次预警",ts(date(z0.t+1)),f"{z0.px:.6f}",f"上涨评分 {pct(z0.u20)}"],
    ["V3 首次入池",ts(date(old_t+1)),f"{cp(old_t):.6f}","原版异动条件"],
    ["E 首次信号",ts(order.signal_utc),f"{cp(order.t):.6f}",f"上涨评分 {pct(order.priority)}"],
    ["E 首次成交棒开始",ts(order.entry_start_utc),f"{order.p0:.6f}",f"名义 {order.nominal:.2f} USDT"],
    ["E 首次退出棒开始",ts(order.exit_start_utc),f"{order.p1:.6f}",f"首笔净额 {order.pnl:+.2f} USDT"]])
fig,ax=plt.subplots(1,2,figsize=(10,3.6),layout="constrained",gridspec_kw={"width_ratios":[1,1.35]})
for a in ax:
    style(a)
    a.plot(idx,prices,lw=1,color=navy)
    a.set_ylabel("USDT")
ax[0].set_xlim(pd.Timestamp("2026-11-29 11:00"),pd.Timestamp("2026-11-29 15:00"))
early=(idx>="2026-11-29 11:00")&(idx<="2026-11-29 15:00")
ax[0].set_ylim(np.nanmin(prices[early])*.91,np.nanmax(prices[early])*1.12)
ax[0].xaxis.set_major_locator(mdates.HourLocator(interval=1))
ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax[0].set_title("11 月 29 日　两版首次预警",loc="left")
for j,name,color in [(z0.t,"V4  12:10",green),(old_t,"V3  12:35",rust)]:
    ax[0].scatter(date(j+1),cp(j),c=color,s=34,zorder=5,label=name)
    ax[0].axvline(date(j+1),color=color,lw=1,ls=":")
ax[0].legend(frameon=False,loc="upper right",fontsize=9)
ax[1].scatter(date(ct.enter.to_numpy()+1),ct.p0,marker="^",s=46,c=green,edgecolors="white",linewidths=.6,zorder=5,label="E 成交")
ax[1].scatter(date(ct.leave.to_numpy()+1),ct.p1,marker="v",s=40,c=rust,edgecolors="white",linewidths=.6,zorder=5,label="E 退出")
ax[1].xaxis.set_major_locator(mdates.DayLocator(interval=3))
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
ax[1].set_title("案例全程　五分钟收盘与成交均价",loc="left")
ax[1].legend(ncol=2,frameon=False,loc="upper left",fontsize=9)
plt.show()
tab("E入场棒起点 退出棒起点 入场VWAP 退出VWAP 名义USDT 资金费 净额USDT",
    [[ts(z.entry_start_utc),ts(z.exit_start_utc),f"{z.p0:.6f}",f"{z.p1:.6f}",f"{z.nominal:.2f}",f"{z.funding:+.2f}",f"{z.pnl:+.2f}"] for z in ct.itertuples()])
""")

md("""
表中成交时间为五分钟棒起点，图中成交均价画在该棒结束时。E 首笔成交均价约为首次预警收盘的 2.89 倍，八笔合计约赚 153 USDT，首笔贡献约 100 USDT。此处按只交易该币的独立账户回放，未与其他币竞争仓位，不计入全市场结果。[各方案案例](output/case.csv)

## 03　预测极端右尾，还是预测双向大波动

以下按**事件**给出概率。保留有完整时限的信号，再单列能计算路径标签的数量。盘中上冲、回落用入场棒之后至退出棒之前的高低点。24 小时终值使用两端的 VWAP。途中下跌 15% 与收盘触发止损是两个口径。相近时段的事件可能重叠，不能把行数当独立试验次数。
""")

code("""
st=loadcsv(D/"stage_metrics.csv")
cn=dict(first="首次突破",repeat="再加速",reclaim="回踩收复",breakdown="冲高破位",all="合计")
s=st[(st.tag=="test")|((st.stage=="all")&st.tag.isin(["external","qlib","valid"]))]
tab("时段 阶段 登记 有路径 盘中≥20% 终值≥20% 终值≥50% 盘中≤−15% 冲高后非正",
    [[period(z.tag),cn[z.stage],z.registered,z.known,*[pct(i) for i in (z.hit,z.sustained,z.big,z.adverse,z.reversal)]] for z in s.itertuples()])
tab("时段 目标 实际率 预测均值 AUC AP Brier Q05覆盖 Q50覆盖 Q95覆盖",
    [[period(z.tag),f"涨≥{a}%",pct(z.sustained if a==20 else z.big),pct(getattr(z,f"u{a}_mean")),
      *[f"{getattr(z,f'u{a}_'+u):.4f}" for u in ("auc","ap","brier")],
      *([pct(q) for q in (z.c05,z.c50,z.c95)] if a==20 else ["—"]*3)]
     for z in s[s.stage.eq("all")].itertuples() for a in (20,50)])
dirn=loadcsv(D/"direction.csv")
sel=loadcsv(D/"selection.csv")
chosen=dirn[dirn.key.eq("E")&dirn.criterion.isin(["up20","up50","down20"])]
names_y={"up20":"次日涨 ≥20%","up50":"次日涨 ≥50%","down20":"次日跌 ≥20%"}
assert len(dirn)==60 and len(chosen)==6
tab("E时段 终点条件 选中数 入选发生率 匹配基准 增量百分点 周p 按币p Holm",
    [[period(z.tag),names_y[z.criterion],z.selected,pct(z.selection),pct(z.expected),f"{100*z.lift:+.2f}",
     pval(z.p_week),pval(z.p_asset),pval(z.holm)] for z in chosen.itertuples()])
fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout="constrained")
for ax,tag in zip(axes,["external","test"]):
    w=chosen[chosen.tag.eq(tag)].set_index("criterion").loc[["up20","up50","down20"]]
    x=np.arange(3)
    for delta,y,name,color in [(-.185,w.expected,"匹配基准","#93acc3"),(.185,w.selection,"E 入选",green)]:
        b=ax.bar(x+delta,100*y,width=.34,label=name,color=color)
        ax.bar_label(b,fmt="%.1f",padding=3,fontsize=9)
    style(ax)
    ax.set_xticks(x,[names_y[u] for u in w.index],fontsize=9)
    ax.set_ylim(0,27)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_title(period(tag)+"　延迟入场后 24 小时",loc="left")
    ax.legend(ncol=2,frameon=False,loc="upper left",fontsize=9)
plt.show()
""")

md("""
AP 是平均精确率，需结合目标发生率解读。AUC 衡量排序，Brier 是概率均方误差，Q05、Q50、Q95 是收益低于相应[预测分位数](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html)的比例，均按全阶段样本计算。

**方向诊断属于事后分析。** 在每个方案可选的阶段内，按从窗口起点计的 7 日区间、阶段和波动率分档（15%、30%、60%）分组，以组内全体均值按入选构成加权。基准包含入选样本。对中心化的入选与结果乘积按周、按币翻号，取较大 p，跨 5 个方案、6 项指标和 2 段历史共 60 项校正。它只能控制这些可观测分组。

2026 年 E 的次日涨至少 20% 比匹配基准高 **1.80 个百分点**，而次日跌至少 20% 高 **3.46 个百分点**。前者校正后 p 为 0.10640，后者为 0.00060。早期上涨增量有统计信号，但同期大跌概率也提高。预测大波动的能力不足以说明做多能赚钱，更不能据此把方向翻转当作有效空头。[全部方向诊断](output/diagnostics/direction.csv) · [入选分母](output/diagnostics/selection.csv)

### 打分是在识别方向，还是识别振幅

把样本限定为 E 能选择的首次突破和再加速，使用已有的 20% 或 50% 上行分数。依次比较该分数区分上行与其余事件、任一方向大幅变动与其余事件、以及仅在已知发生大幅变动时区分上涨与下跌的能力。
""")

code("""
tails=loadcsv(D/"tail_discrimination.csv")
tab("时段 门槛 事件 上行 下行 上行AUC 双侧AUC 条件方向AUC 方向95%区间 可用重抽",
    [[period(z.tag),f"±{z.barrier:.0%}",z.n,z.up,z.down,f"{z.up_auc:.3f}",f"{z.abs_auc:.3f}",f"{z.conditional_auc:.3f}",
      f"[{z.lo:.3f}, {z.hi:.3f}]",z.valid_draws] for z in tails.itertuples()])
""")

md("""
在 2026 年突破池，20% 分数识别双侧大幅波动的 AUC 为 0.729。只看已经涨跌至少 20% 的 3,230 件事件，随机取一涨一跌，上涨事件得到更高分的比例约为 **35.1%**（同分算一半）。这解释了高分也会吸引大跌品种。条件方向使用未来结果限定样本，开仓时无法知道是否会有大波动，不可把该指标翻转成实时胜率。

这是事后诊断。按 7 日组整体有放回重抽 20,000 次，只在重抽结果同时有两类时计算方向 AUC，报告分位数区间。早期 50% 的下行事件只有 10 个，区间对个别样本敏感。不同周仍可能受同一币种驱动。未做多指标显著性宣称。[检验代码](tail_check.py)

## 04　12 项方案的选币与账户回放

**规则组。** A 要求首次突破前波动收缩且此前振幅小于 22%。B 在再加速时要求半小时主动买入失衡超过 8%，收盘在近四小时区间的最高 20% 内。C 在回踩收复后要求主动成交增强且 15 分钟买方占优。D 在冲高破位时要求半小时卖方失衡超过 6%，做空。

**模型组。** E 对首次和再次突破按 LightGBM 的次日上涨 20% 概率排序。F 对非破位事件用上、下分位数之和加两倍中位数。G 按上涨 10%、20%、50% 的概率分别加权 0.10、0.16、0.34，扣除下跌 10%、20% 概率的 0.10、0.14 倍。H 用 XGBoost 预估非首次阶段做空的收益。I、J 分别限首次和再加速或收复，按 50% 多头收益预测、30% G、20% 的 F 除以三组合。分数须为正且超过历史校准段第 90 百分位，I 用第 85 百分位。K、L 沿用 G 入场。[模型实现](learn.py)

**模拟执行。** 收盘决策后等一整根，按再下一根五分钟 VWAP 入场。收盘不利偏离 15% 触发保护，延迟执行，无法保证损失上限。最长 24 小时，无固定止盈。每侧 10 基点另计成交冲击，结算按持有区间计，入场根结算排除、退出根计入。异常路径按预设全损规则处理。压力测试每侧增至 20 基点并将进出各再推迟五分钟，重新走退出和资金费路径。

每单目标取 500 USDT、45 除以波动率（下限 6%）、当前成交额及一小时第三小成交额各 0.5% 的最小值。低于 25 USDT 放弃，按信号价定数量，实际成交额会偏离目标。最多十仓，同币不重叠，按最长时段预留名额。无凯利放大。以下压力、回撤、分期回报均按账户计。
""")


code("""
tab("候选 Q3验证 Q4验证 验证合计 验证压力 验证 早期挑战 早期压力 2026 2026压力",
    [[z.key+" "+dec.loc[z.key,"name"],*[gain(q) for q in (z.q3,z.q4,z.ret,z.stress)],"通过" if z.pass_valid else "未过",
      *[gain(q) for q in (h.loc[z.key,"ret"],h.loc[z.key,"stress"],t.loc[z.key,"ret"],t.loc[z.key,"stress"])]]
      for z in v.itertuples()])
fig,axes=plt.subplots(1,2,figsize=(10,4.9),layout="constrained",sharey=True)
for ax,f,name in zip(axes,[h,t],["早期挑战　912 天","2026 复核　347 天"]):
    x=np.arange(len(f))
    ax.hlines(x,100*f.lo,100*f.hi,color="#92afc5",lw=2,label="95% 区块区间")
    ax.scatter(f.ret*100,x,s=30,color=green,zorder=4,label="净收益")
    ax.scatter(f.stress*100,x,s=26,color=rust,marker="x",zorder=4,label="联合压力")
    ax.axvline(0,lw=1,color=navy)
    ax.set_yticks(x,[k+"   "+dec.loc[k,"name"] for k in f.key])
    ax.set_ylim(11.65,-.65)
    ax.xaxis.set_major_locator(plt.MultipleLocator(5 if name.startswith("早期") else 3))
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_title(name,loc="left")
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.06),fontsize=8.5,handlelength=1.4,columnspacing=1.3)
    style(ax,"x")
plt.show()
for frame in (t,h):
    tab(period(frame.tag.iloc[0])+" 笔数 币种 入场日 胜率 均名义 平均敞口 最大回撤 日夏普年化 净收益 95%区间(%)",
       [[z.key,z.n,z.coins,z.days,pct(z.win),f"{z.mean_usd:.0f}",pct(z.avg_exposure),pct(z.dd),f"{z.sharpe_daily:.2f}",gain(z.ret),interval(z.lo,z.hi)] for z in frame.itertuples()])
""")

md("""
**经济准入。** 验证两季度、合计、压力各为正，至少 40 笔、15 币。两段复核各需 100 笔、30 币、60 个入场日，常规、压力、去正资金费、去最佳币、去最佳周、异常单全损均为正。检查进出不超过整根成交量。完整五分钟 VWAP 可成交是模拟假设，超过 1% 的占比另计冲击，缺退出价时占比以 100% 记并计入异常，不能据此认定真实容量。2026 年另要求 1 至 8 月、Qlib 最近 90 天、分钟不利各为正。回撤取五分钟盯市，表中平均敞口为持仓名义额均值相对初始本金。敞口小使账户回撤小，单笔可能损失全部名义额。区间按 7 日循环区块重抽 20,000 次，只反映单个账户的历史抽样波动。

## 05　能否排除运气与共同市场走势

**预设单侧显著性水平 5%。** 方向检验在相同入场、相同数量下重放反向头寸自己的止损和退出，用正反方向净额差的一半做逐笔和同周成组随机翻号。另分别对七日盯市净额、扣 BTC 后七日净额及同币合计净额翻号。每项 99,999 次，翻号统计量去除为零的贡献。前两项只检验给定交易计划下的方向选择，无法证明选币优于其他异动币。聚类翻号依赖零假设下的符号对称性和组间可交换性，无法完全消除重叠持仓或跨周相关。

每个账户取五项最大的 p，两段分别对全部 12 项作 [Holm 多重校正](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)。两段都需校正后 p ≤ 0.05。另做 BTC、ETH 相对 BTC、山寨币相对 BTC、动量四因子回归，要求日截距的 95% 区间下界大于零，HAC 滞后 7 日。2026 年因子在 7 月 1 日有 1 个缺失日，回归使用 346 天，账户仍计 347 天。表中截距及下界为基点 / 日。
""")

code("""
for f in (t,h):
    tab(period(f.tag.iloc[0])+" 逐笔方向 同周方向 周净额 周扣BTC 按币 最大p Holm 截距 下界",
      [[z.key,*[pval(q) for q in (z.p_coin,z.p_week_side,z.p_week_net,z.p_week_btc,z.p_symbol,z.raw,z.holm)],
       f"{z.alpha_bp:+.2f}",f"{z.lo_bp:+.2f}"] for z in f.itertuples()])
assert (t.holm==1).all() and (h.holm==1).all()
""")

md("""
G 在早期逐笔随机方向对照下 p = 0.00619，同一时期周净额 p = 0.24536，五项最大 p = 0.31525。即使只看这一账户，也没有排除按周聚集的盈亏波动。两段各 12 项校正结果均为 1。**不拒绝原假设不代表证明策略等价于抛硬币。** 它表示现有证据不足以按既定风险标准认定有效。完整门槛逐项列在[淘汰原因](output/final.csv)。

## 06　资金费、极端单笔和成交假设

先分解 2026 年收益，再独立重算成本、延迟和集中度。价格项与资金费相加，减去两侧成本及异常处罚得到净收益。去正资金费逐次删除有利结算，保留不利结算。删除最佳周、币种或交易不重新填补仓位。每项是独立情景，不直接相加。
""")

code("""
sens=loadcsv(D/"sensitivity.csv")
q=sens[sens.tag.eq("test")].set_index("key")
tab("2026 价格 资金费 双侧成本 异常处罚 净收益 去正资金费 去最佳币 去最佳周 去前5笔",
   [[z.key,*[gain(j) for j in (z.price,z.funding,-z.fees,-z.penalty,z.ret,z.no_credit,z.drop_coin,z.drop_week,q.loc[z.key,"drop5"])]] for z in t.itertuples()])
ms=bykey("minute_supplement")
tab("2026 只提成本 只加延迟 联合压力 前八月 最近90日 分钟不利 补查后 疑点订单 疑点全损",
   [[z.key,*[gain(j) for j in (q.loc[z.key,"cost"],q.loc[z.key,"delay"],z.stress,z.early_return,z.qlib_return,z.minute,ms.loc[z.key,"updated"])],
      z.suspected,gain(z.gap_floor)] for z in t.itertuples()])
tab("早期挑战 去正资金费 去最佳币 去最佳周 异常全损 去前5笔 成交占比超1%笔数 最大占比",
   [[z.key,*[gain(j) for j in (z.no_credit,z.drop_coin,z.drop_week,z.worst_bad,sens.loc[(sens.tag=="external")&(sens.key==z.key),"drop5"].iloc[0])],
     z.cap_over,pct(z.cap_max)] for z in h.itertuples()])
""")

md("""
E 的 2026 年价格贡献约 1,447 USDT，资金费净贡献约 1,410 USDT，成本及异常处罚约 1,141 USDT。剔除五笔最大盈利后由 +1.72% 转为 −0.89%。最近 90 天单独回放也为负。压力测试在少数方案中可能表现更好，原因是成交推迟后部分路径和退出时刻同时改变。

**分钟检查。** 固定订单时点，仅将进出两侧 VWAP 各向后挪一分钟计算不利差价，丢弃有利差价。原本缺值按至少全损计。最近 90 天 6,267 笔中有 132 笔缺分钟口径，跨账户可能重复。核对 68 份日档后，154 个去重窗口中 150 个通过，4 笔仍按缺值处理。补查只作敏感性，不覆盖主检验。它与整根推迟、重走止损路径的压力测试有不同作用。[分钟核验](minutes/summary.json)

**资料缺口。** 早期五分钟面板修复后仍缺 1,797 根，另隔离 40 处 VWAP 异常。早期结算用同根合约开盘价近似计价，另有 1,977 条结算没有可配开盘价，20 条位于内部缺口，其余在合约行情首尾之外。结算历史另有 404 个可疑币种时点，集中在 14 个 UTC 时刻。原始公开资料无法判断当时实际到账，表中把重叠订单按至少全损重算，未将这个补充诊断追加入主验收。真实队列、逐笔可得性、强平、合约更名和下架偏差仍未消除。[独立资金费审计](qa/funding_review.md) · [数据检查](prices/verification.json) · [按月账本](output/diagnostics/months.csv) · [币种贡献](output/diagnostics/assets.csv)
""")


md("""
## 07　固定入场以后，跟踪退出或强化学习能否改善收益

G 保留 15% 收盘保护，最长 24 小时。K 在上涨达到 20% 后，若收盘较此前最高收盘回撤至少 12% 则提交退出。L 用有限时域的[拟合 Q 方法](https://jmlr.org/papers/v6/ernst05a.html)，在距信号 3、6、12 小时时决定持有或退出，每个决策点倒序拟合 48 轮。持有价值包含下一检查点的增量现金流及可继续持有价值。同折训练集内递推可能存在乐观偏差。回放只看当时状态，三种方法都不提前释放预留仓位。
""")

code("""
du=loadcsv(D/"duration.csv")
rows=[]
fig,axs=plt.subplots(2,1,figsize=(10,5.1),layout="constrained")
for a,tag in zip(axs,["external","test"]):
    ref=pd.read_parquet(OUT/tag/"G_orders.parquet")
    comp=loadcsv(OUT/(tag+"_exits.csv")).set_index("key")
    for k,col,lab in zip("GKL",[navy,green,rust],["G 最长24小时","K 跟踪退出","L 拟合Q"]):
        plan=pd.read_parquet(OUT/tag/(k+"_orders.parquet"))
        pd.testing.assert_frame_equal(ref,plan)
        daily=loadcsv(OUT/tag/(k+"_daily.csv"))
        a.plot(pd.to_datetime(daily.date),100*daily.net.cumsum(),lw=1.3,label=lab,color=col)
        z=du[(du.tag==tag)&(du.key==k)].iloc[0]
        g=comp.loc[k] if k in comp.index else None
        rows.append([period(tag),k,int(z["count"]),f"{z['mean']/60:.1f}",pct(z.full),gain(daily.net.sum()),
                  "参照" if g is None else f"{100*g.delta:+.2f}","—" if g is None else interval(g.lo,g.hi),
                  "—" if g is None else pval(g.holm)])
    style(a)
    a.axhline(0,color=slate,lw=.8)
    a.set_title(period(tag)+"　累计净收益",loc="left")
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    a.xaxis.set_major_locator(mdates.MonthLocator(interval=4 if tag=="external" else 2))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
axs[0].legend(frameon=False,ncol=3,fontsize=9,loc="upper left")
plt.show()
tab("时段 方法 成交 平均小时 持满比例 收益 较G百分点 差额95%区间 Holm",rows)
""")

md("""
两组退出增量在两段历史中的区间都跨过零。2026 年 K 对 G 的差额校正后 p = 0.27330，早期增量的符号相反。G、K、L 的入场计划逐行一致，只能算一类风险来源。[退出比较](output/test_exits.csv)

## 08　看到上下两端都变大后，再检验涨跌先后

下列两个模型在看到前述结果后提出，先写[补充协议](race.md)，再按相同的八个训练折和交易成本执行。它们没有新的独立确认集，无论结果如何都不进入原准入清单。

- **M** 用三类 XGBoost 估计收盘先涨 20%、先跌 15%、都没触线的概率。按 0.20 乘先涨概率减 0.15 乘先跌概率排序，超过校准期第 90 百分位且为正才买。
- **N** 用两组 LightGBM 估计持续上涨且全程未跌至止损线的概率，以及触发止损的概率。先要求前者达到校准段中位数，再按前者占两者之和的比值取历史高分。持续上涨要求先触上沿且 24 小时终值仍涨至少 20%。

两者只看非破位的三个阶段。+20% 用于打标签，回放不在该处止盈。表中的路径基于入场棒起连续 288 次收盘，信号入选与模拟成交笔数分开列。
""")

code("""
rx=loadcsv(R/"exploratory.csv")
hit=loadcsv(R/"hits.csv")
assert not rx.admitted.any()
tab("时段 候选 有标签事件 先涨20% 先跌15% 未触线 持续且无止损 曾触止损 AUC",
    [[period(z.tag),z.key if z.key!="all" else "全池",z.n,*[pct(j) for j in (z.first,z.down,z.neither,z.sustained,z.stopped)],
      "—" if pd.isna(z.auc) else f"{z.auc:.3f}"] for z in hit[hit.tag.isin(["external","test"])].itertuples()])
tab("时段 方法 成交 净收益 压力 回撤 逐笔p 周净额p 两项Holm 合并14项",
    [[period(z.tag),z.key,z.n,*[gain(i) for i in (z.ret,z.stress,z.dd)],*[pval(i) for i in (z.p_coin,z.p_week_net,z.holm,z.pooled)]]
     for z in rx[rx.tag.isin(["valid","external","test"])].itertuples()])
""")

md("""
AUC 在各时段全池计算，M 的目标为先涨，N 的目标为持续且无止损。2026 年 M 提高了先涨比例，但先跌达 28.57%，高于先涨的 24.70%。N 的先跌比例较全池略低，持续且无止损的比例也从 8.53% 降到 8.01%。N 两段常规净收益小幅为正，联合压力均转负。M、N 在开发验证的两个季度都亏损。把 14 项一起校正也无法消除事后选题造成的偏差。[补充结果](output/diagnostics/race/exploratory.csv)

## 09　可复算范围与研究结论

以下在隔离目录从锁定的事件与行情面板重新计算训练标签、拟合模型、生成预测和重放账户。对照文件哈希，不含外部原始档案再次下载。主组 454 份、补充组 83 份输出一致。文件相同证明当前环境可复算，不能证明数据完整、市场可成交或策略有效。
""")

code("""
checks=[]
for k,label in [("recent","近期训练"),("history","早期训练"),("valid","验证回放"),("test","近期、分窗与案例回放"),("external","早期回放"),("race","事后探索训练及回放")]:
    info=json.loads((ROOT/("replica_"+k+".json")).read_text())
    parts=[i for i in info.values() if isinstance(i,dict)]
    checks.append([label,sum(o["n"] for o in parts),sum(o["bytes"] for o in parts),info["lock"][:14]])
assert sum(i[1] for i in checks[:-1])==454 and checks[-1][1]==83 and all(i[1]==i[2] for i in checks)
tab("重建环节 文件数 逐字节一致 关联清单SHA256前缀",checks)
""")

md("""
**结论。** 当前信号能缩小需要检查的异动范围，但没有证明它能在成本和风险约束下稳定选中只向上延续的行情。最主要的反证是方向不稳定、入场过晚、盈利集中和对有利结算的依赖。未通过的策略不接入交易端，不增加仓位。

**下一次检验。** 保留本次失败样本。先记录所有触发和未入选事件，按交易所事件时间及本地接收时间分别保存成交、盘口、持仓和可验证的强平观测。未来特征只能在实际收到后生效，缺档要有标识。[离线评分工具](forecast.py) 已核对 581 个合约的 64,192 条历史事件，未接入实时数据，未启动监控。预留 2027 年作为观测期，只记录冻结模型的所有分数。候选、时窗和统计分母须在新的独立数据揭盲前固定。继续改变同一段历史上的阈值不能产生新的独立证据。

[复算说明](README.md) · [原始研究约定](protocol.md) · [验证期](output/validation.csv) · [早期挑战](output/external.csv) · [2026 年](output/test.csv) · [逐项结论](output/final.csv) · [完整性检查](release_check.py)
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
    nb.write(book, ROOT/"Review_v4.ipynb")
    exporter = HTMLExporter(template_name="lab",exclude_input=True,exclude_input_prompt=True,exclude_output_prompt=True)
    page, _ = exporter.from_notebook_node(book)
    page = re.sub(r"<script\b.*?</script\s*>", "", page, flags=re.S|re.I)
    page = re.sub(r'<link\b[^>]+(?:https?:)?//[^>]*>', "", page, flags=re.I)
    page = re.sub(r'<title>.*?</title>', '<title>V4 启动与极端右尾研究</title>', page)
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
    assert page.count('src="data:image/png;base64,') == 4 and page.count('<table') >= 17
    for desc in ["FIGHT 首次预警与成交时刻","次日涨跌尾部与匹配基准","12 项净收益与循环区块区间","固定入场后的三条账户净收益曲线"]:
        page = page.replace("No description has been provided for this image",desc,1)
    (ROOT/"Research_v4.html").write_text(page,encoding="utf-8")
    print(f"Executed {len(book.cells)} cells in quant, embedded {page.count('<table')} tables and four figures.")


if __name__ == "__main__":
    build()
