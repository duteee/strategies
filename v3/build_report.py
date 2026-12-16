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
# 异动之后，谁还能继续涨？

**币安 USDT 永续合约　·　5 分钟研究 V3　·　2024-07-01 至 2026-12-13 UTC**

**主实验 13 项，4 项通过 2025 年验证，0 项获得准入。** 这轮新增主动成交、持仓量、多空比、跨所行情与部分档位深度，训练了因果时间卷积网络、离线拟合 Q、岭回归与多组树模型。没有足够证据支持替换模型后能稳定提高扣费收益。原研究已看过 2026 年的行情，本文的时间隔离只能复查历史，不能提供真正未见的未来样本。

**最值得继续验证的是持续上涨的筛选能力。** 在看到主实验和 FIGHT 的失败后，额外训练的 24 小时分类器选出 478 个有完整结果的事件，其中 90 个到次日仍涨至少 20%。命中率 18.83%，同周、相近波动率随机选取的期望为 14.56%。实际账户按容量约束成交 391 笔，赚 1,438.57 USDT，去掉最赚钱的五笔只剩 52.96 USDT。按周检验净收益 p = 0.10572。**这条事后线索尚不能称为有效策略。**

所有账户独立，初始本金均为 100,000 USDT，收益率按初始本金计算，未复利、未年化。全文的回测交易均为模拟。完整证据包括[研究约定](protocol.md)、[验证前修订](amendments.md)、[全部拒绝原因](output/final.csv)、[逐单回放](output/test/)及[执行说明](README.md)。

## 01　把逐单方向和账户收益分开检验

图中圆点是 2026 年 347 个自然日的常规账户收益，横线为按 7 日循环区块重采样 20,000 次得到的 95% 区间，菱形为联合压力。深色圆点的四项先通过了开发期验证，浅色只用于对照。按研究约定，**通过 5% 显著性检验只是一项必要条件**。没有显著性证据也不能推导策略与硬币完全等价。
""")

code("""
import sys,json
from pathlib import Path
import pandas as pd,numpy as np
from IPython.display import display, HTML
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
from common import ROOT,V2,OUT,MODELS,history,WINS,verify,digest,ledger,CASE,inference
from panels import NAMES
from run_experiment import DESIGN,DEVELOP,EVALUATION
assert Path(sys.prefix).name.lower()=='quant'
for lock in (DESIGN,DEVELOP,EVALUATION):
    verify(lock)
DIAG=OUT/'diagnostics'
H=DIAG/'continuation'
verify(H/'predictions.sha256')
v=pd.read_csv(OUT/'validation.csv')
f=pd.read_csv(OUT/'final.csv')
case=pd.read_csv(OUT/'case.csv')
names=NAMES
assert len(f)==13 and f.pass_valid.sum()==4 and not f.passed.any()
assert json.loads((OUT/'accepted.json').read_text())==[]
np.testing.assert_allclose(f.holm,inference.holm(f.raw))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'figure.dpi':120,'font.size':10,'axes.titlelocation':'left'})
navy,teal,amber,red,grey='#173956','#00756C','#A45814','#AB393C','#7190A8'
def pct(x):
    return '—' if not np.isfinite(x) else f'{x:+.3%}'
def share(x):
    return '—' if not np.isfinite(x) else f'{x:.2%}'
def pval(x):
    return '—' if not np.isfinite(x) else f'{x:.5f}'
def us(x):
    return f'{100000*x:+,.1f}'
def label(k):
    return k+'  '+names[k]
def table(headers,records):
    df=pd.DataFrame(records,columns=headers.split())
    display(HTML(df.to_html(index=False,border=0,classes='audit')))
def light(ax,axis='y'):
    ax.spines[['right','top','left']].set_visible(False)
    ax.grid(axis=axis,alpha=.17)
    ax.set_axisbelow(True)
def curve(k):
    return pd.read_csv(OUT/'test'/(k+'_daily.csv'),parse_dates=['date']).set_index('date')
fig,ax=plt.subplots(figsize=(10,5.3))
sort=f.sort_values(['pass_valid','ret'],ascending=True).reset_index(drop=True)
for i,r in enumerate(sort.itertuples()):
    color=teal if r.pass_valid else grey
    ax.plot([r.lo,r.hi],[i,i],color=color,lw=2,alpha=.55)
    ax.scatter(r.ret,i,s=52,color=color,zorder=4)
ax.scatter(sort.stress,np.arange(len(sort)),marker='D',color=red,s=27,zorder=5,label='双倍基础成本与额外延迟')
ax.axvline(0,lw=.9,color=navy)
ax.set_yticks(np.arange(len(sort)),[label(k) for k in sort.key])
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.set_title('2026 年历史复核    /    所有账户的常规区间下界均低于零',color=navy,weight='bold',pad=12)
ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,-.17),fontsize=9)
light(ax,'x')
fig.tight_layout()
plt.show()
""")

md("""
下表逐单检验固定每笔下单时点、币种及数量，随机翻转持仓方向。相同机会簇内的交易可能相关。第二项让同一 7 日块的方向一起翻转，第三项按 7 日翻转账户盯市净收益，第四项对同持有区间扣除 BTC 收益后重复第三项，第五项按币种汇总净收益后翻转。每项各 99,999 次，单侧 p = (至少同样有利的次数 + 1) / 100,000。Q 的反方向退出按反向价值重新计算。

取每行五个 p 的最大值，再对 13 项统一做 [Holm 校正](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)。这检验最保守的一项是否仍有支持，翻号法依赖相应分组在原假设下可交换或对称。校正不覆盖早期其他研究，也不消除时变或跨组相关。N 的逐单 p = 0.02631，同周翻向 p = 0.06607，周净额 p = 0.28482。逐笔方向有线索，账户层面的证据不足。
""")
code("""
table('账户 逐单方向 同周方向 周净额 周扣BTC 分币 最大p Holm',
      [[label(r.key),*[pval(getattr(r,a)) for a in (*inference.PRIMARY,'raw','holm')]] for r in f.itertuples()])
""")

md("""
## 02　筛选口径和两层去趋势处理

每根 5 分钟线收盘后重建当时可见的 USDT 永续合约池，剔除 BTC、ETH、FIGHT 和按代码识别的非目标合约。最近 24 小时最高价相对最低价至少上升 30%，4 小时振幅至少 8%。过去 24 小时内要出现一次收盘价高出其当时 24 小时低点至少 25% 的情况。最近一小时成交额不低于 300 万 USDT，最新 5 分钟成交额不低于 5 万。近 12 根都有成交，第三小成交额至少 1 万，最近资金费记录至多距今 9 小时。该规则排除窄幅行情，也会保留冲高回落阶段。

- **形成信号前**用当前时点以前的 24 个小时收盘对数价拟合局部线性趋势，计算当前价格相对外推值的残差。用过去的小时收益估计向 1 收缩的 BTC β，并计算 1、4、24 小时相对收益。趋势与残差同时进入模型。没有用未来全样本趋势滤波。监督目标仍是可交易原始收益。
- **评价时**用同区间 BTC 方向调整做周检验，另以 BTC、ETH 减 BTC、山寨篮子减 BTC、前一日强弱组合解释账户日收益。组合由前一日有效行情构成，2026-07-01 因部分数据缺失，回归用 346 日，净值仍包含 347 日。截距用 7 日滞后的 Bartlett 权重 [HAC 标准误](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html)。这是收益归因，无法彻底剥离非线性暴露。
""")

code("""
table('账户 成交 币种 入场日 多头占比 胜率 净收益 最大回撤 日截距bp 95%区间bp',
 [[label(r.key),r.n,r.coins,r.days,share(r.longs/r.n),share(r.win),pct(r.ret),pct(r.dd),
   f'{r.alpha_bp:+.3f}',f'[{r.lo_bp:+.3f}, {r.hi_bp:+.3f}]'] for r in f.itertuples()])
""")

md("""
## 03　训练时看到了什么

[重新读取并核对](snapshot_check.csv)指定 Qlib 数据快照的 529 个合约，将连续有效的 1 分钟数据聚成 5 分钟。2026-09-15 至 12-13 使用 13,603,818 根本地行情并补入 273,777 根公共归档。两者重叠的 11,623,851 根开高低收在约定容差内全部相符。更早历史使用公开合约档案。[Qlib 风险分析](qlib_risk.csv)独立核对了 13 组日均收益和年化信息比率。永续合约的成交、资金费和止损由[研究账本](../v2/ledger.py)单独模拟。

下表一行样本表示一个币在一次收盘时刻具备资格，数量远大于独立行情次数。数字为覆盖行数，持仓可用要求当前持仓量为正且有一小时变化。盘口列仅对应事先按币日哈希抽取的约五分之一及案例。FIGHT 不参与训练、阈值、验收、市场篮子或配对分析。
""")

code("""
sample=pd.read_csv(DIAG/'sample.csv')
assert sample.n.sum()==1440345
stages={'init':'2024 下半年','train':'2025 上半年','valid':'2025 下半年','test':'2026 复核','case':'FIGHT 案例'}
table('样本 入池行 币种 主动成交 持仓可用 4h持仓 跨所 跨所覆盖 深度',
 [[stages[r.tag],f'{r.n:,}',r.coins,f'{r.flow:,}',f'{r.oi:,}',f'{r.oi4:,}',f'{r.bybit:,}',share(r.bybit/r.n),f'{r.book:,}'] for r in sample.itertuples()])
""")

md("""
**原始数据与已知限制**

- [币安期货 K 线](https://github.com/binance/binance-public-data)提供主动买入成交额。方向不平衡用两倍主动买入占比减一。成交笔数、单笔规模、承接等特征只读至信号收盘。时间卷积额外读取最近 24 根的 8 维序列，起始收益用更早一根的收盘价。
- [持仓量与多空比](interest/README.md)只用精确时间戳，最新记录距信号收盘 10 分钟。16,506 份日档经归档哈希校验。[跨日补丁](interest/EXTENSION.md)的 12,139 行逐项独立复算。原始数据没有可靠的完整逐笔强平史，持仓下降无法区分强平和主动离场。[交易所强平推送](https://developers.binance.com/docs/derivatives/usds-margined-futures/websocket-market-streams/Liquidation-Order-Streams)也有快照限制。
- [Bybit 永续行情](https://bybit-exchange.github.io/docs/v5/market/kline)只做辅助信息，使用两所同名合约且双方都滞后一个完整周期。47 个代码所有请求都未获得有效代码匹配。模型不读取覆盖标记，涉及跨所的模型只在两侧完整的训练行拟合。预测缺失值用训练中位数，属于外推。[历史可查性、同名迁移与幸存偏差](cross/README.md)仍在。
- [盘口](depth/README.md)取信号前 60 至 120 秒、买卖侧 1% 和 5% 深度及变化。3,113 个主样本币日中 14 个缺档。原始快照中 324,882 个存在买侧隐含均价高于卖侧的异常，未作为有效深度。深度无法还原挂单排队、撤单或精确可成交价。合约分类、历史步长、结算标价和数据实际到达延迟也存在误差。

## 04　同一训练时钟下的模型比较

2024-07 至 2025-06 为初始训练。2025 年三、四季度各在季初扩窗重训一次，预测下一季。最终拟合使用截至 2025 年末的已到期标签，并与 2026 年复核期至少隔离 24 小时。拟合每 15 分钟取一条，打分每 5 分钟进行。监督标签为等一根后入场的 VWAP 到未来出场 VWAP 的含资金费毛回报。训练目标裁剪至 ±20%，账本按实际价格路径重放。普通模型只取超过当折训练分数绝对值第 95 百分位、且至少 0.30% 的预测信号，Q 使用正价值及训练分位阈值。

**P、T、I、X** 依次为 33 维量价与费率、加主动成交、再加持仓与拥挤、再加跨所的 LightGBM。固定 72 轮、12 叶。**D0 与 D1** 在相同的盘口可用子样本分别使用 X 特征和 X 加深度。**R** 使用稳健标准化与岭回归。

**N** 使用 [PyTorch](https://pytorch.org/get-started/locally/) 的因果时间卷积网络。四层膨胀卷积只向左填充，结合当期 75 个特征，两个输出分别预测 1 小时与 4 小时回报，训练损失权重 30% 与 70%，交易只用后者。共 13,562 个参数，RTX 5080 训练 8 轮。它额外获得原始序列，比较会同时反映信息表示与算法的变化。

**Q** 按[拟合 Q 迭代](https://jmlr.org/papers/v6/ernst05a.html)做有限期最优停止。入场三选一，随后每小时选择延续或离场，最长四小时，离开异动池则退出。两方向分别拟合四个剩余时长的价值函数。训练假设小额动作不改变行情，仅近似扣基础费。没有真实下单轨迹或订单簿反馈，政策只研究方向和退出时机。

固定规则 **A** 为持仓扩张与主动买入共振，**B** 为负资金费下持仓缩减伴随上涨，**C** 为急跌减仓后短时主动买入转正，**L** 为跨所价差偏离后向均值回归。[完整阈值与训练代码](learners.py)均在回放前锁定。
""")

code("""
meta={}
for group in ['main','deep']:
    meta.update(json.loads((MODELS/'frozen'/(group+'.json')).read_text()))
table('账户 最终训练行 输入维数 训练阈值 2025Q3 2025Q4 验证净收益 联合压力 验证通过',
 [[label(r.key),f"{meta[r.key]['n']:,}" if r.key in meta else '规则',
 meta[r.key]['n_inputs'] if r.key in meta else '—',share(meta[r.key]['cut']) if r.key in meta else '—',
 pct(r.q3),pct(r.q4),pct(r.ret),pct(r.stress),'是' if r.pass_valid else '否'] for r in v.itertuples()])
""")
md("""
## 05　回放中的交易成本、时间和资金

每一账户同时最多 10 个位置。同币不重叠，信号强度优先，预留最长时段的名额。每单目标取 500 USDT、波动率预算、最新成交额和近一小时第三小成交额的限制中最小值，低于 25 USDT 放弃。初始名义金额很小，账户回撤不能等同于单笔风险。未使用凯利放大。

常规场景在信号收盘后完整等待 5 分钟，再按随后 5 分钟的成交量加权均价成交。每侧基础成本 10 bp，超过整根成交额 1% 时另计冲击，按历史结算时点计资金费。收盘偏离入场价达 ±18% 后延迟退出，不能保证在 18% 成交。成交、行情或资金费异常的订单至少按名义金额全损。每 5 分钟盯市，包含空仓日。

联合压力将进出场各再延后一根，基础成本各增至 20 bp。下表还分别只改变成本或只改变时钟。**N 的价格盈利约 3,839 USDT，净付资金费约 645，交易成本约 1,825，异常惩罚约 173，最后剩约 1,196。** 只将基础成本翻倍就转亏。Q 的常规净收益约 34 USDT，做多净赚约 1,039，做空净亏约 1,004。分项为事后归因，不能据此剔除不赚钱的方向。
""")
code("""
fr=pd.read_csv(DIAG/'friction.csv').set_index('key')
table('账户 价差盈亏 净资金费 成本 惩罚 净收益 仅加成本 仅加延迟 联合压力',
 [[label(r.key),us(r.price),us(r.funding),us(-r.fees),us(-r.penalties),pct(r.ret),
   pct(fr.loc[r.key,'cost']),pct(fr.loc[r.key,'latency']),pct(r.stress)] for r in f.itertuples()])
""")
md("""
前四列金额单位均为 USDT。2026 年第一个辅助窗口为 1 月至 8 月，最近 90 日从 9 月 15 日开始，两段独立重置。中间 14 天仍计入全年。分钟不利情景分别取进出场原 VWAP 和迟一分钟的五分钟 VWAP 中对策略较差的价格。缺任一侧先按全损计。后续从币安原始分钟档补查 163 笔，235 个去重窗口中有 232 个可验证，余下 3 个无法可靠定价，涉及 5 笔跨账户记录，维持全损。[补查记录](minutes/checks.csv)只作敏感度检查，不改原门槛。
""")
code("""
minute=pd.read_csv(OUT/'minute_supplement.csv').set_index('key')
table('账户 1至8月 最近90日 分钟不利 补查后 仍缺笔数 去最佳币 去最佳周 去正资金费',
 [[label(r.key),pct(r.early_return),pct(r.qlib_return),pct(r.minute),pct(minute.loc[r.key,'updated']),
 int(minute.loc[r.key,'remaining']),pct(r.drop_coin),pct(r.drop_week),pct(r.no_credit)] for r in f.itertuples()])
""")
md("""
验证期要求两个季度均正、总收益与压力均正，至少 40 笔、15 币。终评要求 100 笔、30 币、60 个入场日，常规、联合压力、去正资金费、去最佳币、去最佳周、异常全损、两个窗口和分钟不利均正，四因子日截距 95% 下界为正，不能超过整根成交量，校正 p ≤ 0.05。所有未通过条目见[完整终评表](output/final.csv)。在验证期被拒绝的账户即使后来赚钱也不能恢复资格。

## 06　换信息和换模型各自贡献了多少

七组比较在相同自然日对两账户净收益做差。正值代表前一账户赚得更多。每个区间用 7 日循环抽样，单侧 p 用 7 日翻号，在这组七次比较内另作 Holm 校正。**七个增量区间均跨过零。** N 相对 X 增加 0.196 个百分点，区间约为 −3.164 至 +3.522 个百分点。现有证据无法把收益瓶颈单独归因于 LightGBM 的表达能力。
""")
code("""
inc=pd.read_csv(OUT/'incremental.csv')
table('变更 比较 净收益差 95%下界 95%上界 周检验p Holm',
 [[topic,a.treatment+' − '+a.reference,pct(a.delta),pct(a.lo),pct(a.hi),pval(a.p),pval(a.holm)]
 for topic,a in zip(['主动成交','持仓与多空','跨所与训练样本','深度','岭回归','时间卷积与序列','离线 Q 与退出'],inc.itertuples())])
matched=pd.read_csv(DIAG/'matched.csv')
table('同覆盖对照 训练行 可选行 成交 净收益 压力 回撤',
 [[label(r.key),f'{r.train:,}',f'{r.observed:,}',r.n,pct(r.ret),pct(r.stress),pct(r.dd)] for r in matched.itertuples()])
""")

md("""
跨所 X 和 I 的主比较同时改变了训练行数。额外把两者的训练与交易范围限制在完全相同的双边可用行，X 净收益 1.645%，I 为 0.318%。这一差值只描述可获得历史的子样本，覆盖期和覆盖币种存在选择偏差，无独立复现样本。盘口 D1 对 D0 的增量仅 0.136 个百分点。

### 神经网络的随机性与盈利集中度

原种子为 20261215。在完成验证后、查看 2026 年盈亏前[另定四次重训](stability.md)，只改变随机初始化与批次顺序，按各自训练期分位数决定阈值。常规结果有正有负，联合压力五次全负。原种子 7 月贡献约 1,144 USDT，去掉该月全年只剩约 51 USDT。不同初始化共用一段市场，不能当作五段独立证据。
""")
code("""
seeds=pd.read_csv(DIAG/'seeds/all.csv')
table('种子 训练阈值 成交 覆盖币 净收益 联合压力 回撤 胜率',
 [[str(r.seed),share(r.cut),r.n,r.coins,pct(r.ret),pct(r.stress),pct(r.dd),share(r.win)] for r in seeds.itertuples()])
fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True,gridspec_kw={'height_ratios':[1.35,1]})
for ax,keyset in zip(axes,[['N','X','Q'],['N']]):
    for k in keyset:
        d=curve(k)
        ax.plot(d.index,d.net.cumsum(),color={'N':teal,'X':navy,'Q':amber}[k],label=label(k),lw=1.6)
    ax.axhline(0,lw=.8,color=grey)
    ax.axvspan(pd.Timestamp('2026-09-15'),d.index[-1],color=grey,alpha=.09)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    light(ax)
    ax.margins(x=.01)
axes[1].plot(d.index,d.stress.cumsum(),color=red,label='N 联合压力',lw=1.6)
for ax in axes:
    ax.legend(frameon=False,loc='upper left',ncol=3,fontsize=9)
    ax.set_ylim(top=ax.get_ylim()[1]+.007)
axes[1].xaxis.set_major_locator(mdates.MonthLocator())
axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%m 月'))
axes[0].set_title('全年按日累计净收益    /    阴影为最近 90 日',weight='bold',color=navy)
fig.tight_layout()
plt.show()
""")
md("""
### 离线 Q 的退出归因

表中第一列为每小时评估的计划持有时长，保护退出可以提前结束。实际持满上限与退出较早的样本由后续状态决定，按退出时长分组是事后观察，不能据此把 4 小时组从回测删除。方向翻转的对照会单独决定自己的退出时点。
""")
code("""
table('计划分钟 订单数 提前保护 实际均值分钟 净盈亏USDT 反向净额USDT',
 [[int(r.policy_h),r.count,r.early,f'{r.minutes:.1f}',f'{r.net:+,.2f}',f'{r.opposite:+,.2f}']
  for r in pd.read_csv(DIAG/'stopping.csv').itertuples()])
""")

md("""
## 07　FIGHT 回放揭示了哪个环节失效

2026-11-28 00:00 开盘 0.003097 USDT，12-13 最后收盘 0.037775。**第一次入池发生在 11-29 12:35 UTC，收盘价 0.003510。** 在指定案例的 4,608 个五分钟时点中有 2,473 次入池。筛选器确实看到了这次异动。此后 N 首次在 16:20 给出成交信号，方向为空，最终 16 笔空单亏约 109 USDT，4 笔多单赚约 47 USDT。Q 虽有 18 笔多单，另 2 笔空单抵消了它们的利润。

图中三角形为模拟入场，价格取成交 VWAP。折线为五分钟收盘价，采用对数轴。FIGHT 没有提供任何拟合标签，已知它上涨的事实影响了问题选择，案例盈亏无法单独提供统计证据。
""")
code("""
left,right=WINS['case']
offset=history.start('test')
price=history.bars('test',CASE)[left-offset:right-offset,history.C]
dt=history.date(np.arange(left+1,right+1))
signals=pd.read_parquet(OUT/'case_scores.parquet')
first=history.date(int(signals.t.min())+1)
fig,axes=plt.subplots(2,1,figsize=(10.3,5.3),sharex=True)
for ax,k in zip(axes,['N','Q']):
    tx=pd.read_parquet(OUT/'case'/(k+'_trades.parquet'))
    ax.plot(dt,price,color=navy,lw=1.05)
    ax.axvline(first,lw=1,color=grey,ls='--',label='首次入池')
    for side,color,marker,name in [(1,teal,'^','做多'),(-1,red,'v','做空')]:
        z=tx[tx.side==side]
        ax.scatter(z.entry_start_utc,z.p0,marker=marker,c=color,edgecolors='white',linewidth=.55,
                   s=49,label=name,zorder=4)
    ax.set_yscale('log')
    ax.set_yticks([.003,.006,.012,.024,.04],['0.003','0.006','0.012','0.024','0.040'])
    ax.tick_params(which='minor',left=False,labelleft=False)
    ax.set_ylim(.0025,.05)
    ax.set_title(label(k)+'    /    FIGHTUSDT',color=navy,weight='bold')
    ax.legend(loc='lower right',frameon=False,ncol=3,fontsize=9)
    ax.margins(x=.01)
    light(ax)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
fig.tight_layout()
plt.show()
table('账户 信号数 成交 做多 做空 净盈亏USDT 压力净额USDT',
 [[label(r.key),r.signals,r.n,int(r.longs),r.n-int(r.longs),us(r.ret),us(r.stress)] for r in case.fillna({'longs':0}).itertuples()])
""")

md("""
## 08　事后探索一　排序能否转成多空利润

在每个 UTC 整点至少 4 个可比较的标的之间，计算分数与后续 4 小时 VWAP 价格收益的 Spearman 秩相关，逐时等权。排除无法得到完整价格的响应和无排序差异的时点，未扣成本与资金费。相邻结果重叠，不能按每小时独立样本推算显著性。全池 I 与 X 在 2026 年的 12 个自然月均为正相关，相关程度不高。持仓拥挤度差用大户持仓多空比除以全体账户多空比再取对数。
""")
code("""
ic=pd.read_csv(DIAG/'ic.csv')
a,b=[ic.query('tag==@t').set_index('feature') for t in ('valid','test')]
code_names={'residual':'趋势残差','rel12':'1 小时相对收益','of15':'15 分钟主动成交','oi_1h':'1 小时持仓变化',
            'crowd_gap':'持仓拥挤度差','x_z288':'跨所标准化价差','imb1':'盘口不平衡'}
def caption(k):
    return code_names.get(k,names.get(k,k))
table('分数 验证时点 验证相关 复核时点 复核相关 复核正相关月份',
 [[caption(k),int(a.loc[k,'n']),f"{a.loc[k,'ic']:+.4f}",int(b.loc[k,'n']),f"{b.loc[k,'ic']:+.4f}",
   f"{int(b.loc[k,'pos_months'])} / {int(b.loc[k,'months'])}"] for k in list(code_names)+list(names)[:9]])
""")
md("""
查看上述结果后，另做[九组配对探索](pairs.md)。每个整点至多买入最高分、卖出最低分各一笔。取双方较低的可下单金额等额定目标，任一标的仍被占用则整对跳过。两腿分开成交、保护退出，因此存在剩余方向风险。Q 只用作排序分数。对照按对同时反转多空方向，其他 4 项检验沿用原口径，九项内部校正。所有组在最近 90 天和 2026 年联合压力下都为负。排序的弱优势不足以抵消两侧开平成本和估计误差。
""")
code("""
pairs=pd.read_csv(DIAG/'pairs'/'exploratory.csv')
tests=pairs.query("tag=='test'")
pv=pairs.pivot(index='key',columns='tag',values='ret')
table('分数 订单对 验证 复核 压力 最近90日 对内翻向p Holm',
 [[caption(r.key),int(r.pairs),pct(pv.loc[r.key,'valid']),pct(r.ret),pct(r.stress),pct(pv.loc[r.key,'qlib']),
   pval(r.pair_p),pval(r.holm)] for r in tests.itertuples()])
""")

md("""
## 09　事后探索二　把预报对象改为次日仍涨 20%

四小时双向交易容易把持续上涨视为短期偏离。[补充协议](continuation.md)先定义事件。每币每阶段第一次满足异动条件即登记，此后距上次登记至少 24 小时再登记。比较入场 VWAP 与 24 小时后的 VWAP，终点涨至少 20% 才记为命中，盘中触碰不算。异动资格仍按 5 分钟检查。

以 I 的 67 个输入分别训练 L2 逻辑回归和 60 轮、8 叶 LightGBM 分类器。两折扩窗，标签到期再隔离一天，最终训练 6,617 个登记事件。阈值取训练分数第 90 百分位。2026 年复核登记 5,636 次，5,603 次可判定结果，651 次命中。表中基准为全体可判定事件。Brier 是概率与实际 0/1 结果的均方误差，越低越好，基准概率为训练期正例率。AUC 衡量跨阈值的排序，AP 为平均精确率。
""")
code("""
hname={'all':'全部登记','logit':'逻辑回归','boost':'浅层树分类'}
cl=pd.read_csv(H/'classification.csv')
tab=cl[cl.tag.isin(['valid','test','qlib'])]
period={'valid':'验证','test':'复核','qlib':'最近90日'}
def dec(x):
    return '—' if pd.isna(x) else f'{x:.4f}'
table('窗口 方法 可判定 入选数 命中率 AUC AP Brier',
 [[period[r.tag],hname[r.key],r.known,r.selected,share(r.precision),dec(r.auc),dec(r.ap),dec(r.brier)] for r in tab.itertuples()])
""")

md("""
**先控制市场和波动率，再看命中率。** 对同周与同波动率档保持选取数量，随机交换入选标签 99,999 次。波动率按过去 24 小时五分钟对数收益标准差乘 √288 计算，分界为 15%、30%、60%。并对组内中心化的入选与命中乘积按周或币成簇翻号。每列分别在 2 个模型、3 个时窗、2 种匹配的 12 次检验内做 Holm 校正。[全部 12 行](output/diagnostics/continuation/specificity.csv)中下表只展示两重匹配条件。该检验针对事件命中率，未计费用、赔率与风险。筛选模型与假设均受此前观察影响。

浅层树在 2026 年有 90 / 478 个入选事件达标。同周基准为 11.89%，加上波动率匹配升至 14.56%。控制后高出 4.27 个百分点，按周成簇的校正 p 为 0.05067。最近 90 日 AUC 仅 0.5011，概率误差也高于先验基准。模型没有可靠地把全部样本排好，且原始分数不能直接用于凯利仓位。
""")
code("""
sp=pd.read_csv(H/'specificity.csv')
table('窗口 方法 命中/入选 命中率 匹配期望 差值 置换调整p 周簇调整p 币簇调整p',
 [[period[r.tag],hname[r.key],f'{r.hits}/{r.chosen}',share(r.actual),share(r.expected),pct(r.lift),pval(r.p_shuffle_holm),
   pval(r.p_weeks_holm),pval(r.p_coins_holm)] for r in sp.query("control=='week_vol'").itertuples()])
""")

md("""
### 同一预测，放进受容量限制的持仓账户

只做多并固定持有 24 小时，关闭主实验的双向 18% 退出，以便直接检查终点涨幅。保留交易间隔、资金费、冲击、延迟、异常全损和最多 10 仓。这项假设允许更大的路径损失，不能据此建议实盘关闭止损。预测表中 478 个已知结果的入选事件，与综合预约、窗口边界、缺失价格等限制后的 391 笔成交属于不同统计口径。执行不依据未来能否得到标签筛选。
""")
code("""
long=pd.read_csv(H/'exploratory.csv')
lc=long.query("tag=='test'")
lr=long.pivot(index='key',columns='tag',values='ret')
lm=pd.read_csv(H/'minute_supplement.csv').set_index('key')
table('方法 成交 币种 验证 复核 压力 回撤 最近90日 分钟补查后 FIGHT',
 [[hname[r.key],r.n,r.coins,pct(lr.loc[r.key,'valid']),pct(r.ret),pct(r.stress),pct(r.dd),
   pct(lr.loc[r.key,'qlib']),pct(lm.loc[r.key,'updated']),pct(lr.loc[r.key,'case'])] for r in lc.itertuples()])
table('方法 逐单方向p 周净额p 最大p 三项Holm 95%收益区间 截距下界bp 去最佳币 去正资金费',
 [[hname[r.key],pval(r.p_coin),pval(r.p_week_net),pval(r.raw),pval(r.holm),f'{pct(r.lo)} 至 {pct(r.hi)}',
   f'{r.lo_bp:+.3f}',pct(r.drop_coin),pct(r.no_credit)] for r in lc.itertuples()])
""")
md("""
**浅层树的账户跨 149 币、236 个入场日。** 6 笔行情中断等异常单按名义全损处理。最近 90 日原有两笔缺分钟价，按全损为 −0.120%，补查两笔后 +0.287%。全年按周翻号 p = 0.10572，三项校正 p = 0.31716，收益区间包含零。验证期去掉最赚钱的五笔后亏约 775 USDT，2026 年去掉十笔后亏约 729 USDT。少量大涨对收益贡献很大，这与右尾目标一致，也增加了漏单和路径依赖风险。
""")
code("""
fig,axes=plt.subplots(1,2,figsize=(10.5,3.7),gridspec_kw={'width_ratios':[1.2,1]})
z=pd.read_parquet(H/'test'/'boost_5m.parquet')
for col,desc,color in [('pnl','常规',teal),('stress','联合压力',amber)]:
    axes[0].plot(z.utc,z[col].cumsum()/100000,label=desc,color=color,lw=1.3)
axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%m 月'))
axes[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
axes[0].set_title('24 小时浅层树    /    2026 年累计收益',color=navy,weight='bold')
axes[0].legend(loc='lower right',frameon=False)
pnl=pd.read_parquet(H/'test'/'boost_trades.parquet').pnl.sort_values(ascending=False)
values=[pnl.iloc[i:].sum() for i in (0,1,5,10)]
bars=axes[1].bar(['全部','去 1 笔','去 5 笔','去 10 笔'],values,color=[teal,navy,grey,red],width=.66)
axes[1].bar_label(bars,labels=[f'{n:+,.0f}' for n in values],padding=3,fontsize=9)
axes[1].set_ylim(-1050,1800)
axes[1].set_title('扣除盈利最大的订单    /    USDT',color=navy,weight='bold')
for ax in axes:
    ax.axhline(0,lw=.8,color=grey)
    light(ax)
fig.tight_layout()
plt.show()
""")

md("""
曲线中的 10 月 23 日尖峰来自 IRYSUSDT。当天 19:15 至 19:20 的五分钟收盘价从上一根 0.20207 升至 0.31869 USDT。该段账户盯市增加 626.67 USDT。次日 09:05 开始按 VWAP 退出后，整笔只实现 226.74 USDT。该币在 Qlib 与公共归档重叠的 22,176 根开高低收一致。期间浮盈无法保证按该价变现。

**FIGHT 的首次入池尤其关键。** 该次登记对应的延后成交价至次日成交价上涨 425.17%。浅层树打分 8.69%，低于当折 17.62% 的阈值，逻辑回归也未选中。两个模型都只成交 3 笔，各亏约 26 USDT。全登记基线成交 9 笔，赚约 875 USDT，但该基线在排除 FIGHT 的整个历史复核期亏损 0.618%。不能按这个已知赢家反向挑选基线。

## 10　研究决定与下一步

1. **交易准入保持关闭。** 不按事后结果改阈值、删掉不利标的或切换随机种子。既不放大仓位，也没有把任何结果回写交易端。主实验[准入清单](output/accepted.json)为空。
2. **保留 24 小时模型做前瞻观察。** 优先检查它能否在首次加速时识别延续，并按周、币种、波动率和收益集中度归因。未来样本按时间顺序只评价一次，提前记录候选、完整预测分母、错失和成交成本。近期 AUC 接近 0.5 且曾漏掉 FIGHT 主升段，当前不能把预测分数当作校准后的胜率。
3. **后续研究按信息质量排序。** 先取得可验证到达时间的盘口、逐笔成交与强平观测，再区分持续主动买入和被动回补。单独定义只允许持有和退出的对照，才能分开估计方向模型与退出模型各自的贡献。现有 Q 在同一实验里同时改变两者。

### 可复算范围

[隔离复算](replication.json)校验 1,975 份分期价格数组，重算开发目标、重训 3 组时点的全部模型，99 个权重与训练记录、4 份开发期预测、232 份主实验结果逐字节一致。该复算从锁定的输入面板开始，没有重新下载网络数据。补充检验的结果与代码另行保留，不计入这 335 个文件。[主测试记录](tests.log)和[执行顺序](README.md)可用于复核时钟、费用、持仓与案例隔离。原始文件校验只能发现数据变化，不能保证交易所档案完整或按时到达。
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
    nb.write(book, ROOT/"Review_v3.ipynb")
    exporter = HTMLExporter(template_name="lab",exclude_input=True,exclude_input_prompt=True,exclude_output_prompt=True)
    page, _ = exporter.from_notebook_node(book)
    page = re.sub(r"<script\b.*?</script\s*>", "", page, flags=re.S|re.I)
    page = re.sub(r'<link\b[^>]+(?:https?:)?//[^>]*>', "", page, flags=re.I)
    page = re.sub(r'<title>.*?</title>', '<title>V3 异动之后，谁还能继续涨？</title>', page)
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
    assert page.count('src="data:image/png;base64,') == 4 and page.count('<table') >= 14
    for desc in ["13 项模拟账户净收益的区块区间与联合压力","时间卷积、跨所模型和离线 Q 的累计收益","FIGHT 的价格轨迹与时间卷积及离线 Q 的入场方向","24 小时浅层树收益和剔除最大盈利后的敏感性"]:
        page = page.replace("No description has been provided for this image",desc,1)
    (ROOT/"Research_v3.html").write_text(page,encoding="utf-8")
    print(f"Executed {len(book.cells)} cells in quant, embedded {page.count('<table')} tables and four figures.")


if __name__ == "__main__":
    build()
