# 旧研究独立审查

**审查日 2026 年 12 月 15 日。** 本文所有相对路径以旧研究根目录为准，归档后仍按原目录结构定位。数据日期均为 UTC，收益以固定本金计。本次只读既有源文件、快照及账本，补算样本覆盖、漏选信号、资金费贡献与成交容量。未重写旧结果，未进行实际交易。

**结论。** 可以保留行情聚合、现金流核对、部分统计计算作为历史证据。A–D 未通过原检验。E/F 在约定的成交和借币假设下通过了条件方向检验，尚无充分证据支持按这些价格和规模获得可执行收益。两者依赖期现双市场，与“在高波动的永续合约中找出可交易机会”存在明显偏差。建议移除可运行的 E/F，留存历史报告及逐笔记录。不能从成交压力下的亏损直接推出总体收益等同随机方向。

## 一、数据完整性影响选币

| 复核对象 | 实测与出处 | 对结论的影响 |
| --- | --- | --- |
| 指定 Qlib 快照 | `prepare.py / build` 严格合并五个完整分钟。旧 `cache/universe.csv` 共有 770 个 USDT 合约、19,240,257 根有效 5 分钟线，其中 700,814 根成交额为零，约 3.64%。快照 `report.json` 另记录 MDTUSDT 为 error | 正价格的 K 线不能单独作为可成交证明。异常要进入覆盖报告，不能按“全市场无缺漏”解释 |
| 历史成分 | `factors.py / build` 要求所有入选币都延续到样本最后一根。独立比对旧 `sizing_validation/gap_manifest.csv` 与本地九月压缩包，在 9 月 15 至 30 日找到 **9 个不在快照、却各有完整 4,608 根** 的永续合约 | 说明当时的交易池有遗漏。不能根据其是否存在于较晚的快照筛掉历史成分，也不能据此断言偏差的正负 |
| 早期公共归档 | `results/history_coverage.csv` 有 596 个代码。EOS、FRONT、GAIB、MATIC 加 USDT 的 4 个数组全空，另有 56 个有数据但在 8 月 31 日前或当日末根前结束。AIAUSDT 有 135 根内部缺口 | 从资金费目录反查行情的 `public_data.py / catalog` 不能保证每个合约都有 K 线。缺失、停牌、下架需要分开记录，不能按零收益平仓或回看未来决定不入场 |
| 组合实际暴露 | `sizing_validation/diagnostics.json` 的 survivor 记录显示，1–8 月预算组合在后续 Qlib 名单外的 29 个币交易 257 笔。仅保留日后名单重跑，组合收益由 +13.179% 变为 +11.281% | 说明样本边界能实质改变结果。此项为原报告的敏感性实验，与九月补查属不同时间段 |

九月新增核对逐份验证了归档文件 SHA-256。缺失合约为 EPIC、HEI、JUP、MITO、MOVR、STG、SYRUP、USDC、VELODROME，均为 USDT 合约。以 9 月 15 日零历史起步，用 `history.py / possible` 与 `pairs.py / conditions` 复算原候选，A、B、C、E、F 分别多出 **24、38、9、4、0** 条。E 的 4 条均来自 HEI。D 还需要原始分钟特征，本次未计。这里只核对候选，未假定成交、盈利或 9 月以后仍持续交易。复核办法见文末。

原 `sizing_validation/qlib_audit.py` 对近期配对池 343 个币、8,890,560 根完整五分钟线逐字段检查，输出在 `sizing_validation/output/qlib_alignment.csv`。这能说明纳入的数据与快照一致，无法覆盖快照之外的币。原 `run.py / check_source` 核查 report 与 audit 元数据，而 `prepare.py / build`、`history.py / aggregate` 发现同名缓存便复用。跨快照、处理代码或字段发生变化时，需要将原始输入、处理版本和参数一同纳入缓存身份。

## 二、因子与训练过程

1. **目标错位。** `pairs_probe.py / eligible` 需要同币现货成交额，`pairs.py / conditions` 分别交易突发折价与持续折价叠加负资金费。旧 `sizing_validation/spot_catalog.txt` 中没有 FIGHTUSDT。即便不做案例隔离，旧池也无法用该策略覆盖这个目标。FIGHT 应只作冻结后的案例展示。先用其他币定义有时间戳的放量、波动和趋势条件，再在真实可交易的市场上计算收益。
2. **预警标签与可实现收益差异很大。** `alerts.py / alert_rows` 的 max24 为未来 24 小时最高五分钟收盘，`compare_alerts.py` 有同时点近邻对照。按 `results/alert_controls.csv` 复算，末段扩张预警 90 次中 26 次一度上涨至少 30%，只有 9 次到 24 小时末仍达到该幅度，末端收益中位数 −7.31%。启动预警 322 次对应 46 次、19 次和 −6.44%。这些是价格变化，不含交易费用。峰值可评估预警，交易研究必须提前定义可执行退出。
3. **探索次数远多于最终规则。** `scan.py / quick` 生成开发期 8,280 行、验证期 8,238 行，见 `results/dev_grid.csv` 和 `valid_grid.csv`。两个表有 8,238 组同键配置。多组共享样本和阈值，这些行不代表独立试验。另有 `refine.py / trial` 调整持有期、止盈止损和方向。验证分用于排名，不能再用同段分数作确认。快速网格用未来开盘路径判断并按该价退出，正式 `strategy.py / replay` 用收盘触发、下一开盘退出，两种模拟口径不同。
4. **旧 ML 只是探索。** `learn.py / fit` 限定开发期，切除了跨训练边界的标签，并剔除 FIGHT。主程序以前 20 日拟合，在后 20 日计算分数，尝试七个持有期、两种截尾口径、两个方向。入口与 `checks.py / ml_table` 都用整段后 20 日预测的 98% 分位数筛选，早期阈值使用了后续分布。该做法限于开发诊断，不能按原样转为逐时交易。A–D、E/F 是规则策略，未发现它们调用这些预测作为正式入场条件。E/F 没有经过机器学习训练，`sizing_validation/replay.py / calibrate` 估计的是仓位上限。
5. **时间顺序。** A–D 以 40/20/30 日开发、验证、测试。E/F 的开发发生在 2026 年 9–11 月，配对的 2025 年下半年与 2026 年 1–8 月均在此之前。旧 `pairs_protocol.md` 与 `sizing_validation/protocol.md` 已说明部分复用。新增现货腿不能恢复已看过的永续行情的独立性。重用这些日期要标为历史复查。按[滚动时间验证](https://otexts.com/fpptr/tscv.html)划分每折，在拟合结束前剔除尚未成熟的标签，标准化、分位数、去趋势回归及阈值全部限制在各自已知历史内。冻结信号、成本和规则后才能打开新的确认区间。

## 三、成交、资金费和仓位

主复核取 2026 年 1–8 月、100,000 USDT 的压力预算组合。按 `sizing_validation/output/holdout_budget_trades.parquet` 逐笔计算，1,847 笔基准交易中 E 有 1,505 笔，F 有 342 笔。表中每行均相对同一本金，情景不能相加。

| 同一组合的成交实验 | 净回报 | 证据位置与约束 |
| --- | ---: | --- |
| 原价格假设 | +13.179% | `output/metrics.csv`，原 5 分钟开盘价成交 |
| 两腿同延约一分钟 | +12.567% | `output/minute.csv`，按原日程重估下一有成交分钟 |
| 两腿逐次择差 | −9.717% | 同表 adverse_1m。四次买卖各取较差的参考价，属于压力场景 |
| 限量后原价格 | +2.920% | `output/capacity.csv`，原日程 1,775 笔获配、72 笔拒绝 |
| 限量且同延约一分钟 | +2.729% | 同表 both_1m |
| 限量且逐腿择差 | −3.228% | 同表 adverse_1m |

上表路径均以 `sizing_validation/` 为前缀。固定时延和事后逐腿择差回答不同问题，后者无法估计真实平均滑点。原信号、名额、退出和资金费日程在这些分钟情景中保持不变。若成交延迟跨过资金费时点，或拒单释放组合名额，必须按新事件顺序重新回放。

- **时间边界。** `sizing_validation/replay.py / replay` 在入场开盘使用该整根 5 分钟成交额大于零的条件，并以当根开盘价计算数量且按同价成交。后验成交校验与事前决策需隔离。此期预算记录 noFill 为 0，不能把原盈利归因于此条件。需要把信号可见、报单、首次可成交、成交完成、盯市与结算分别记时。
- **容量。** `sizing_validation/capacity.py / main` 按前 15 分钟各腿成交额第 20 分位数的 1% 设上限，435 笔入场时再缩量。按 `output/capacity_trades.parquet` 复查，限量后仍有 750 笔的四次买卖中至少一腿超过首个有成交分钟成交额的 1%，2 笔超过 100%。K 线提供总量，无法证明限价排队、盘口深度和两腿同步。下一版应按已知历史计算订单数，按后续成交窗口逐段限量、处理未成交和退出受阻，不能在看完下一整根后回到该根开盘成交。
- **资金与借贷。** 单独运行 F 的资金费收入相当于该账户净利润的 76.09%。在共享预算下，F 子账本的资金费收入为 4,064.85 USDT，净利润为 4,125.39 USDT。两种运行模式的订单不同。历史月档按临近开盘代理结算标价，缺少真实借币库存、召回和浮动借款利率。新研究应将实际结算纳入主收益，分开披露公开时点、适用持仓与估值代理，未核实的现货借贷假设不宜充当核心收益来源。
- **仓位和尾部风险。** 核对 `holdout_kelly_trades.parquet` 与 `holdout_budget_trades.parquet`，逐行逐列相等。全部 1,847 笔的约束项为 stress，凯利上限没有改变订单。按 `sizing_validation/output/risk.csv` 有两笔亏损超过 200 USDT 的名义预算，最差 −245.01 USDT。预算采用假定的 30% 冲击，无法限制极端跳空。五分钟收盘回撤也未反映根内极值。

## 四、趋势与统计验收

**一个会改变结论的例子。** `results/holdout.csv` 里的 B 在末 30 日净回报 +13.03%，逐笔随机多空 p 为 0.04130，按入场日净额翻号 p 为 0.11351，四规则 Holm 校正后为 0.45404。原研究正确地把 B 判为未通过。按 `results/funding.csv`，补计资金费后回报降至 +6.60%。另一个 1–8 月区间的带资金费收益为 −43.80%，见 `results/history_stats.csv`。

- `inference.py / inference`、`pairs_validation.py / evaluate` 和 `sizing_validation/statistics_ef.py / inference` 的随机方向实验固定时间、仓位与价格。它们可以问这些时点选择方向是否有帮助。它们没有重抽选币、择时、仓位竞争、交易成本和停开规则。新检验可同时设定条件随机方向、同一时刻在可交易池匹配波动及成交额的替代标的，以及同风险基准。若变更方向会改变止损、退出或风险状态，需要按每个随机路径完整重算。
- 旧 `timing.py / comparisons` 另做同币同周对照，采用固定时间退出。末段 F 的 111 笔中只有 64 笔进入对照，覆盖 19 个币和 5 个周块。其比较不能代表所有成交，也不能据五个周块给出精细的独立时间推断。
- `trend_audit/audit.py / components` 补做固定现货尺度的归因，`forecast` 使用此前 288 根基差，`trend_audit/market.py / hac` 用日频市场因子及 [Newey–West 标准误](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html)。前者是冻结日程的利润拆分，事前筛选才会改变候选。该筛选使组合回报从 +13.18% 变为 +12.09%。日频线性截距无法单独排除盘中趋势暴露。建议并列保留原始净损益、滞后估计的趋势或市场残差、分行情结果，以及与同风险基准的差额。不能以全样本拟合后的残差价直接撮合。
- `sizing_validation/run.py / main` 的 passed 要求正收益、异常交易全损后仍为正、最低天数和币数、方向与净额检验通过，未要求分钟容量与成交压力通过。小 p 与压力转负在逻辑上可以同时出现。新规则应在观察确认结果前明确主成交模型、压力红线、最低成交覆盖、回撤、集中度和显著性，逐项给出淘汰原因。用 [Holm 校正](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) 控制预先定义的确认检验族，同时保留全部研发尝试。独立确认样本可以将开发与确认区分开。事后反复查看确认段再调整参数，会消耗这种独立性。
- 对称翻号要求相应的条件交换性或对称性。多次抽样不会增加独立交易日数。应以相同日历和空仓日进行客观比较，报告跨日持仓、连续时间块、成本估计误差及去掉头部币后的敏感性。5% 是预设的第一类错误控制水平，不能直接解释为未来赢面。

## 五、归档前的只读复核记录

下方片段在旧代码删除前已运行，用于展示当时的方法。当前旧代码根为 [legacy](../legacy/README.md)，其中执行脚本已经删除或改为文本，片段内的旧导入不再可用。历史行情缓存留在上一级 cache，旧版独立交易逻辑不再运行。

```python
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd
import hashlib
from history import possible
from pairs import conditions
u = pd.read_csv('cache/universe.csv')
g = pd.read_csv('sizing_validation/gap_manifest.csv')
g = g[~g.sym.isin(u.symbol)]
for sym, group in g.groupby('sym'):
    files = {}
    for r in group.itertuples():
        if not r.bytes: continue
        f = Path(f'cache/public/{r.key}/{sym}-2026-09.zip')
        if not f.exists(): f=Path(f'sizing_validation/cache/gap/{r.key}-{sym}.zip')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r.sha256
        files[r.key]=f
    if '5m' not in files: continue
    b = pd.read_csv(files['5m'])
    b = b[b.open_time>=pd.Timestamp('2026-09-15').value//10**6]
    if b.empty: continue
    assert len(b)==4608 and np.all(np.diff(b.open_time)==300000)
    a=b[['open','high','low','close','quote_volume','volume']].to_numpy(np.float32)
    early = possible(sym,a)
    counts={tag:sum(e[-1]==tag for e in early) for tag in 'ABC'}
    if len(files)==3:
        spot=pd.read_csv(files['spot'],header=None).drop_duplicates()
        t=(spot[0].to_numpy()//1000-pd.Timestamp('2026-09-15').value//10**6)//300000
        q=np.full((len(b),4),np.nan)
        take=t>=0
        q[t[take],:3]=spot.loc[take,[1,4,7]]
        q[:,3]=pd.Series(q[:,2]).rolling(12).sum()
        r=pd.read_csv(files['fundingRate'])
        i=(r.calc_time.values-pd.Timestamp('2026-09-15').value//10**6)//300000
        m=i>=0
        rates=np.column_stack([i[m],r.last_funding_rate.values[m],a[i[m],0]])
        z=conditions(sym,a,q,rates)
        counts.update({tag:(z.strategy==tag).sum().item() for tag in 'EF'})
    print(sym,counts)

base = Path('sizing_validation/output')
budget = pd.read_parquet(base/'holdout_budget_trades.parquet')
kelly = pd.read_parquet(base/'holdout_kelly_trades.parquet')
pd.testing.assert_frame_equal(budget, kelly, check_exact=True)
print(budget.groupby('strategy')[['basis','funding','fees','borrow','pnl']].sum())
cap = pd.read_parquet(base/'capacity_trades.parquet')
cap = cap[cap['mode']=='budget']
print((cap.qty < cap.forecast_qty).sum(), (cap.peak_share>.01).sum(),
      (cap.peak_share>1).sum(), cap.adverse_1m.sum()/100000)
```
