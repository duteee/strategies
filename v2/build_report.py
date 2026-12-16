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
# 异动币 5 分钟因子研究

**研究结论　|　100 组参与验证，2 组入围，0 组通过终评**  
2024 年 7 月至 2026 年 12 月 13 日　·　币安 USDT 永续　·　所有时间为 UTC

在 2026 年 347 日的历史复核中，急跌回补净赚约 120 USDT，截面模型净赚约 50 USDT。每个账户使用 100,000 USDT 固定本金。仅改变多空方向的公平硬币检验分别给出 p = 0.23544 和 0.29383。两项证据均不足以拒绝随机方向假设。两者在最近 90 日分别亏损 0.163% 和 0.813%。**没有策略获得准入，终评没有回写模型或交易系统。**

先读 [旧流程审查](legacy_audit.md)、[冻结约定](protocol.md) 和 [修订记录](amendments.md)。[隔离复算](replication.json) 校验过 1,975 份按时期拆分的合约面板，重算标签、训练模型、选择候选与回放，结果目录的 159 个文件与初次生成的结果逐字节一致。此检查证明计算可重复，不能证明策略有效。

原 E、F 的历史证据留在归档目录，执行入口已经删除。旧研究曾研究 2026 年市场，本轮也已知 FIGHT 剧烈上涨这一事实。终评是按时间隔离的历史复核，无法恢复真正的前瞻盲测。

## 1　先看最容易推翻收益的假设

主口径为扣除成交成本、已付资金费和异常惩罚后的累计收益。两套策略独立核算，不相加。置信区间用 20,000 次按 7 日循环抽样的总收益分位数，空仓日保留。下表的最大回撤基于 5 分钟权益，收益率以固定初始本金计算。
""")

code("""
import json, sys
from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import display, HTML
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
from data import ROOT,OUT,DATA,DAY,CASE,sha
from choose import verify,decide
from evaluate import LOCK, TRIALS
from universe_rules import FAMILIES
from inference import holm
assert Path(sys.prefix).name.lower()=='quant'
verify('design.sha256')
verify(LOCK)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                     'axes.unicode_minus':False, 'figure.dpi':120,'font.size':10})
def pct(x):
    return f'{x:+.3%}'
def table(labels,rows):
    display(HTML(pd.DataFrame(rows,columns=labels.split()).to_html(index=False,border=0,classes='audit')))
def get(file):
    return pd.read_csv(OUT/(file+'.csv'))
v=get('validation')
all_results=get('final')
short=all_results.loc[all_results.pass_valid]
assert len(v)==100 and len(short)==2 and not all_results.passed.any()
assert json.loads((OUT/'accepted.json').read_text())==[]
names={'rebound-2-4h':'急跌回补','model-3-24h':'截面模型'}
keys=list(names)
def trades(k,window='test'):
    return pd.read_parquet(TRIALS/window/(k+'_trades.parquet'))
def daily(k):
    return pd.read_csv(TRIALS/'test'/(k+'_daily.csv'),parse_dates=['date']).set_index('date')
def light(ax):
    ax.spines[['right','top','left']].set_visible(False)
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
rows=[]
for r in short.itertuples():
    z=trades(r.key)
    assert CASE not in set(z.sym)
    np.testing.assert_allclose(z.pnl,z.qty*z.side*(z.p1-z.p0)+z.funding-z.fees-z.penalty,atol=1e-8)
    np.testing.assert_allclose([z.pnl.sum()/1e5,daily(r.key).net.sum()],r.ret,atol=1e-10)
    rows.append([names[r.key],r.n,r.coins,r.days,f'{r.win:.2%}',pct(r.ret),pct(r.dd),
                f'{r.lo:+.2%} 至 {r.hi:+.2%}', f'{r.sharpe_daily:.2f}'])
table('入围账户 交易 币种 入场日 胜率 净收益 最大回撤 95%区间 日收益夏普¹',rows)
""")

md("""
¹ 使用 365 日年化、无风险收益取零。以微软 Qlib 的算术收益分析复核日均收益和风险比率，5 分钟回撤另算。[Qlib 结果](qlib_risk.csv) 可直接查看。胜率与期望收益是两个量，截面模型虽有 55.5% 的盈利交易，收益仍高度集中。
""")

code("""
fig,axes=plt.subplots(2,1,figsize=(10.4,5.25),sharex=True,layout='constrained')
for ax,k in zip(axes,keys):
    d=daily(k)
    for c,label,color in [('net','原成本','#135775'),('stress','双倍基础成本并再延迟五分钟','#b84c2f'),
                          ('btc_net','扣同段 BTC 方向贡献','#16816d')]:
        ax.plot(d.index,d[c].cumsum(),label=label,color=color,lw=1.45,ls='--' if c=='btc_net' else '-')
    ax.axhline(0,color='#415565',lw=.8)
    ax.axvline(pd.Timestamp('2026-09-15'),color='#778998',lw=1,ls=':')
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=2))
    ax.set_title(names[k],loc='left',weight='bold')
    light(ax)
axes[0].legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.52,1.37),fontsize=9)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m'))
axes[-1].set_xlabel('2026 年月份（UTC）　虚线竖标为 Qlib 样本开始日')
plt.show()
""")

code("""
rows=[]
for r in short.itertuples():
    z=trades(r.key)
    money=lambda x:f'{x:+,.2f}'
    rows.append([names[r.key],money(z.price.sum()),money(z.funding.sum()),money(-z.fees.sum()),
                 money(-z.penalty.sum()),money(z.pnl.sum()),r.anomaly,f'{r.mean_usd:.2f}'])
table('账户 价格损益 资金费 交易成本 异常调整 净额USDT 异常笔数 均单USDT',rows)
s=get('minute_supplement').set_index('key')
rows=[[names[r.key],pct(r.early_return),pct(r.qlib_return),pct(r.stress),pct(r.no_credit),
       pct(r.drop_coin),pct(r.drop_week)] for r in short.itertuples()]
table('账户 1至8月 近期90日 全期联合压力 扣有利资金费 去最佳币 去最佳周',rows)
""")

md("""
1 至 8 月和最近 90 日分别从空仓开始，两个窗口之间留有 9 月上半月，不能直接相加。去掉表现最好的币或表现最好的一周，两组都转亏。截面模型有两笔 42USDT 和 DENTUSDT 的退出报价异常，按名义全损或更差结果入账，未假装按最后可见价格顺利离场。此项是保守假设，无法还原下市结算。

## 2　选币、因子与模型

**共同币池**　过去 24 小时振幅至少 20%，过去 4 小时振幅至少 5%。近 24 小时内至少一次收盘较当时滚动一日低点上涨 15%，因此最远回看约 48 小时。最近 1 小时成交额至少 100 万 USDT，最近完整 5 分钟至少 5 万，前 12 根必须有成交，成交额从小到大第三个值至少 1 万。最近已结算费率不超过 9 小时。BTC 和 ETH 只作基准。FIGHT 从拟合、选择和检验剔除。

**急跌回补**　过去一小时相对 BTC 的波动调整后收益低于 −8%，较日内滚动高点回撤超过 8%，当前成交额大于此前 11 根平均值的两倍，且当前收盘高于开盘。做多，最长 4 小时，按相对跌幅从大到小处理同刻信号。成交额分母最低 1 万。规则没有机器学习训练。

**截面模型**　每半小时使用 5 分钟输入，24 小时振幅超过 30%。LightGBM 预测扣资金费后的多头收益除以事前波动。预测绝对值至少为训练期绝对预测值第 85 百分位数的 1.5 倍。按预测符号交易，最长 24 小时，按绝对预测值降序。终评做多 47 笔、做空 571 笔。训练目标按固定持有期生成，执行时另有共同风控退出，二者存在差异。

**事前去趋势**　对信号以前 24 个逐小时对数收盘拟合直线，外推一小时，当前价格相对外推值的偏离进入特征集。同段历史对 BTC 的回归斜率向 1 收缩并限制在 0 至 3，计算多周期相对收益。选出的规则使用相对收益，模型使用趋势、残差、波动、量价、资金费和时间特征。原始成交价始终保留。
""")

code("""
folds=get('model/folds')
assert (pd.to_datetime(folds.validation)-pd.to_datetime(folds.label_end)>=pd.Timedelta(days=1)).all()
f=folds[folds.h==288]
table('预测月或冻结日 训练样本 排除标签 最晚标签结束 本折预测量 训练分位阈值',
      [[r.validation,f'{r.n:,}',r.unlabelled,r.label_end,f'{r.predictions:,}',f'{r.cut:.4f}'] for r in f.itertuples()])
""")

md("""
从 2024 年 7 月起用一年历史作为首次训练来源，2025 年 7 至 12 月每月扩窗重拟合。每折在预测前清除未到期标签，额外隔离至少一天。2026 年 1 月 1 日行是冻结版本，预测量一列只统计验证折。全期模型不读币名。12 小时与 24 小时模型固定 70 棵树、12 片叶、单叶至少 500 样本，使用绝对误差，波动标准化目标裁至 ±2。训练标签来自每半小时观察的异动币，持有区间可能重叠，行数不能当成独立样本量。2026 年冻结版本的 24 小时模型中，增益最高的三个输入是过去一日收益、较一日低点的涨幅和调整后的一日相对收益。排名相关在终评期衰减，增益不能视作因果解释。训练覆盖、特征增益和选择记录详见 [时间折](results/model/folds.csv)、[增益](results/model/importance.csv) 和 [全部试验](results/validation.csv)。

下表给出事后选取的诊断指标。每半小时至少五个异动币才计算 Spearman 排名相关性，对未来 24 小时含资金费、未扣成交费的多头回报排序。先算同刻截面，再按日等权。仅在标签可见的历史记录上计算，标签重叠且有缺失。该表不能直接用作收益或显著性证明。
""")

code("""
ic=get('information').pivot(index='feature',columns='window',values='ic')
table('因子 验证期平均排名相关 终评期平均排名相关',
      [[label,f'{ic.loc[k,"valid"]:+.4f}',f'{ic.loc[k,"test"]:+.4f}'] for k,label in
       [('pred288','24 小时模型'),('rel288','一日相对涨幅'),('span24','一日振幅'),('vol288','一日波动'),
        ('residual','对数价格趋势残差'),('rate','最近费率'),('surge','末根成交突增')]])
""")

md("""
## 3　全部候选及淘汰原因

六个初始机制共有 68 个参数组合。修复数据与异常处理后又加入结算时段与同刻相对强弱各 16 个。2025 年下半年 100 组里，11 组常规收益为正，5 组加压收益为正。验证阶段还要求第三、四季度分别为正、至少 40 笔和 15 个币。各机制按周收益均值除以标准差排序，优先从满足条件者中取首位。该阶段决定入围资格，失败机制的代表一并参加统计校正。
""")

code("""
pd.testing.assert_frame_equal(decide(v),get('selected'))
rows=[]
for r in all_results.itertuples():
    group=v[v.family==r.family]
    val=group[group.key==r.key].iloc[0]
    rows.append([FAMILIES[r.family],len(group),r.key,pct(val.ret),pct(val.stress),
                 '入围' if r.pass_valid else '对照',pct(r.ret),pct(r.stress),'未通过'])
table('机制 尝试数 代表规则 验证净额 验证压力 资格 终评净额 终评压力 终评',rows)
""")

code("""
fig,ax=plt.subplots(figsize=(10,4.25),layout='constrained')
for index,(f,name) in enumerate(FAMILIES.items()):
    g=v[v.family==f]
    pos=np.linspace(-.23,.23,len(g))+index
    ax.scatter(g.ret,pos,marker='o',s=22,color='#8cabc0',alpha=.93,label='基准' if index==0 else None)
    ax.scatter(g.stress,pos,marker='x',s=28,color='#bc542f',label='联合压力' if index==0 else None)
    use=g.pass_valid.values
    ax.scatter(g.ret.values[use],pos[use],facecolor='none',edgecolor='#075c4f',lw=1.8,s=108,
               label='验证入围' if index==0 else None)
ax.set_yticks(range(len(FAMILIES)),list(FAMILIES.values()))
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
ax.axvline(0,c='#143653',lw=1.2)
ax.set_title('2025 年下半年  |  每个参数组合的常规与加压回报',loc='left',weight='bold',pad=14)
ax.legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.11))
ax.set_title('2025 年下半年  |  每个参数组合的常规与加压回报',loc='left',weight='bold',pad=36)
light(ax)
plt.show()
""")

md("""
## 4　成交假设与分钟压力

信号以收盘确认。等待一整根 5 分钟线，在随后一根的 5 分钟成交均价模拟分散成交。没有用本次成交价确定数量。每笔目标名义取以下最小值，500 USDT、45 除以不低于 0.06 的日波动、信号成交额的 0.5%、最近一小时第三小的五分钟成交额的 0.5%。币数保留六位向下取整，低于 25 USDT 跳过。共用 10 个位置，同币不重叠。为保证对照口径一致，提前退出仍保留名额至最长持有期和延迟结束。

收盘偏离入场均价达到 ±18% 后触发延迟退出，到时退出优先。单边 10 bp 含假设费滑各 5 bp。超过该根成交额的 1% 后，每多 1 个百分点再加 10 bp 冲击，额外冲击封顶 10%。联合压力对进出场各再延迟 5 分钟，基础成本翻倍。入场缺成交记未成交。退出缺报价、持仓断档或零成交、费率异常、超过整根成交额，按单笔名义全损或更差结果入账。异常额已计入主账本。各项压力不相加。

资金费以已发生的结算处理，按分散成交开始计时，排除入场开头的结算，计入离场开头的结算。优先使用归档标价，缺标价用该根开盘估值。超过九小时未见结算触发异常保护，无法识别所有较短间隔漏报。现有费率、步长、分散成交、冲击和风险阈值都是研究假设，未复原历史逐档订单簿、交易规则调整、资金费瞬间的部分成交、保证金变化或强平。

**单独的近期压力**　对每笔买入价取原 VWAP 与延后一分钟的五分钟 VWAP 中更高者，卖出价取更低者。固定原日程、手续费与退出触发，只追加不利价差。首次缺分钟按全损，之后另从 38 份日档补齐 76 笔涉及的 146 个窗口。校验结果见[分钟核验](minutes/README.md)。补查结果不覆盖冻结结果。
""")

code("""
rows=[]
for r in short.itertuples():
    q=s.loc[r.key]
    rows.append([names[r.key],int(q.total),int(q.earlier_missing),int(q.remaining),
                 pct(r.qlib_return),pct(r.minute),pct(q.updated),r.cap_over,r.over_volume])
table('账户 近期笔数 原缺失 补后缺失 近期原价 原压力 补后压力 全期超1% 全期超100%',rows)
""")

md("""
## 5　趋势归因与显著性

用持有期内相同名义 BTC 的方向回报作归因，不收假想对冲费。另按日回归原始账户净收益，控制 BTC、ETH 相对 BTC、其他币等权相对 BTC、前日赢家减输家。币池要求前一日数据完整、首尾有成交、日额至少 200 万 USDT，前后各取 20%。保留空仓日。2026 年 7 月 1 日有一个成分全天无成交，四因子回归使用 346 天，缺失仍保留原日历间隔。用 [Newey–West 协方差](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html) 和 7 天滞后计算区间。日截距是事后线性归因，不能消除所有非线性或日内趋势。
""")

code("""
np.testing.assert_allclose(holm(all_results.raw),all_results.holm)
rows=[[names[r.key],pct(r.btc_net),f'{r.alpha_bp:+.3f}',f'{r.lo_bp:+.3f} 至 {r.hi_bp:+.3f}',
       f'{r.r2:.2%}',r.factor_n] for r in short.itertuples()]
table('账户 扣BTC累计回报 日截距bp 95%区间bp 解释度 样本日',rows)
rows=[[names[r.key],*(f'{n:.5f}' for n in [r.p_coin,r.p_week_side,r.p_week_net,r.p_week_btc,r.p_symbol,r.raw,r.holm])]
      for r in short.itertuples()]
table('账户 逐笔方向 同周方向 周净额 周扣BTC 分币净额 取最大值 Holm',rows)
""")

md("""
每个主检验做 99,999 次单侧随机化，种子 20261215 起按检验序号增加。逐笔或按入场周随机取方向，进出场日程、绝对币数与费用相同。每笔正反两向都按同一异常规则估值。净额检验按 7 日盯市块、同样剔除 BTC 方向后的块、同币全部仓位分别翻号。尾部计数按[加一法](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)计算。五者取最大值，对八个机制代表做 [Holm 校正](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)，要求不超过 0.05。另列 14 日分块和全部 100 项 Bonferroni 敏感性，见 [final.csv](results/final.csv)。

方向检验给定所选标的、时机和持仓日程，只回答方向选择，未证明优于所有随机选币或择时策略。块翻号依赖零假设下符号可交换及块间近似独立，尾部共振、跨周持续行情、非对称分布与先前未记录的探索会限制推断。校正 p = 1 不表示原假设为真的概率为 100%。两组置信区间均跨零。

完整准入还同时要求足够的成交笔数、币数和入场日，各压力与子时段为正，四因子截距区间下界为正，并限制两组机会重叠。两组在同币同向且一日内入场的重叠约为 1.13%。两组都没有通过。
""")

md("""
## 6　FIGHT 独立案例

排除 FIGHT 后确定的规则在 11 月 28 日至 12 月 13 日原样回放。保留验证失败的代表供诊断。单币出现过强烈行情不能证明相似信号有稳定的可交易收益。只显示两个验证入围者的进场点，坐标对应模拟入场均价。

**目标行情上的具体失败**　截面模型于 11 月 29 日 14:05 做空，名义金额 316.92 USDT。16:25 收盘价较入场均价高 14.25%，16:30 已高 33.09%，首次越过 18% 触发线。再等一整根后，16:35 至 16:40 按五分钟成交均价离场，亏损 157.40 USDT，约为名义金额的 49.7%。18% 只是按五分钟收盘检查的触发阈值，价格跳动和订单等待会使损失远超阈值。急跌回补首次做多已是 12 月 1 日 02:10。三次做多合计亏损 24.86 USDT。两组均未在主升段形成持续多头敞口。
""")

code("""
fight=get('fight_bars')
fight.utc=pd.to_datetime(fight.utc)
fig,ax=plt.subplots(figsize=(10.3,3.75),layout='constrained')
ax.plot(fight.utc,fight.close,color='#183f66',lw=1.25,label='五分钟收盘')
for k,marker,colour in zip(keys,['^','X'],['#0b8674','#ce5b28']):
    t=trades(k,'case')
    ax.scatter(t.entry_start_utc,t.p0,s=85,marker=marker,color=colour,zorder=4,label=names[k]+('做多' if t.side.iloc[0]>0 else '做空'))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
ax.set_ylabel('USDT')
ax.set_title('FIGHTUSDT  |  2026 年 11 月 28 日至 12 月 13 日',loc='left',weight='bold',pad=12)
ax.legend(frameon=False,ncol=3,loc='upper left')
light(ax)
plt.show()
c=get('case').set_index('key')
table('账户 原始信号 实际笔数 盈亏USDT 最大回撤 联合压力',
      [[names[k],int(c.loc[k,'signals']),int(c.loc[k,'n']),f'{1e5*c.loc[k,"ret"]:+.2f}',
        pct(c.loc[k,'dd']),pct(c.loc[k,'stress'])] for k in keys])
""")

md("""
## 7　数据证据和复算

指定的 Qlib 快照通过 D.features 读入，先逐分钟检查时间、完整性、OHLC 和成交量，再按 UTC 聚合，空成交分钟不设开高低。2026 年 9 月 15 日后优先使用 Qlib，公开档案补充缺失的历史成员和时间。重叠 11,623,851 根的开高低收在相对容差 0.000002 内未见冲突。月份目录主要来自[币安公共归档](https://github.com/binance/binance-public-data)的 USDT 永续行情和资金费，使用静态排除表近似过滤非币标的。仍可能错排重名代码或遗漏没有结算文件的合约。成交量为正也不代表可成交至模拟价格。

[额外历史核验](ext/README.md) · [12 月缺样补查](december/README.md) · [时段假说](clock_research/README.md) · [全部月度业绩](results/month.csv) · [逐币归因](results/symbol.csv) · [回放与测试](../README.md)
""")

code("""
summary=[]
for tag,title in [('init','2024 下半年'),('train','2025 上半年'),('valid','2025 下半年'),('test','2026 终评')]:
    q=pd.read_csv(DATA/tag/'quality.csv')
    events=pd.read_parquet(DATA/tag/'events.parquet',columns=['sym','t'])
    assert not events.sym.eq(CASE).any() and not events.duplicated(['t','sym']).any()
    summary.append([title,len(q),events.sym.nunique(),f'{len(events):,}',f'{q.compared.sum():,}',int(q.mismatch.sum())])
table('时期 有成交含预热 异动币种 入池币时点 Qlib重叠OHLC 不符',summary)
""")

md("""
当前所有结论仅限历史研究。继续使用相同的 2026 年损益调阈值会污染验收。若开发新策略，应重新冻结信号、成本和统计预算，并在未用于修改规则的独立行情上验收。交易端没有接收本轮候选。
""")


def build():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec":{"display_name":"Python (quant)", "language":"python", "name":"quant"},
        "language_info":{"name":"python"}})
    NotebookClient(book, timeout=160, kernel_name="quant",
                   resources={"metadata":{"path":str(ROOT)}}).execute()
    nb.validate(book)
    outputs = [x for cell in book.cells if cell.cell_type=="code" for x in cell.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
    for o in outputs:
        if o.output_type == "stream":
            raise RuntimeError(o.text[:500])
    nb.write(book, ROOT/"Review_v2.ipynb")
    exporter = HTMLExporter(template_name="lab",exclude_input=True,exclude_input_prompt=True,exclude_output_prompt=True)
    page, _ = exporter.from_notebook_node(book)
    page = re.sub(r"<script\b.*?</script\s*>", "", page, flags=re.S|re.I)
    page = re.sub(r'<link\b[^>]+(?:https?:)?//[^>]*>', "", page, flags=re.I)
    page = re.sub(r'<title>.*?</title>', '<title>异动币 5 分钟因子研究</title>', page)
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
.jp-RenderedHTMLCommon table.audit {width:100%;font-size:13px;font-variant-numeric:tabular-nums}
.jp-RenderedHTMLCommon table.audit td,.jp-RenderedHTMLCommon table.audit th {text-align:right;padding:8px;white-space:nowrap}
.jp-RenderedHTMLCommon table.audit th {color:white;background:#193b5a}
.jp-RenderedHTMLCommon table.audit td:first-child,.jp-RenderedHTMLCommon table.audit th:first-child {text-align:left}
.jp-OutputArea-output {overflow-x:auto}
.jp-OutputArea-output img {max-width:100%}
@media(max-width:760px){main{margin:0;padding:10px}body{padding:0}}
@media print{main{margin:0;padding:0}.jp-OutputArea{break-inside:avoid}}
</style>
"""
    page = page.replace("</head>",css+"</head>")
    assert page.count('src="data:image/png;base64,') == 3 and page.count('<table') == 11
    for desc in ["2026 年两组入围账户累计收益与联合压力", "一百个验证候选在基准和压力场景下的回报","FIGHT 价格轨迹与入围策略的入场时点"]:
        page = page.replace("No description has been provided for this image",desc,1)
    (ROOT/"Research_v2.html").write_text(page,encoding="utf-8")
    print(f"Executed {len(book.cells)} cells in quant, embedded eleven tables and three figures.")


if __name__ == "__main__":
    build()
