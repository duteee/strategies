# 币安 USDT 永续异动研究 · 5 分钟

每版已执行的 Notebook 都保留了图表、结果和代码，可直接打开查看。要在本地生成七份离线 HTML 报告，请在仓库根目录的 `quant` 环境中运行 `python export_reports.py`。脚本读取已保存的单元格输出，无需行情数据，也不会执行训练或回测。它会逐份比对原报告的 SHA-256，并保留已有文件。导出环境使用 `nbconvert 7.17.2` 和 `nbformat 5.11.1`。

仓库保留源码、实验协议、主要验收表和校验清单。原始行情、批量下载清单、逐笔账本、模型权重、过程日志和部分细分统计表仅保存在本地。各版本说明中的 HTML 链接在导出后可用。访问原始明细、重新执行 Notebook 或核验完整研究包需要按对应版本的说明准备数据。

## V8　结算前的条件开仓与提前平仓

[已执行 Notebook](v8/Review_v8.ipynb) · [复核说明](v8/README.md) · [正式验收](v8/output/final.csv) · [平仓损益拆分](v8/diagnostics/early.csv)

XGBoost 多空分别拟合。六项新候选中两项通过开发验证，零项通过历史验收。另有四项同订单固定时点对照。2026 年衰竭做空有 480 笔实际提早平仓，损益差额主要来自结算窗口之后错过的剩余持仓收益。V5 至 V8 合计五十项校正也未给出可入选的策略。

## V7　上涨衰竭做空、资金费与进出时机

[已执行 Notebook](v7/Review_v7.ipynb) · [复核说明](v7/README.md) · [正式验收](v7/output/final.csv) · [分方向损益](v7/diagnostics/legs.csv) · [开平仓归因](v7/diagnostics/timing.csv)

多空分别训练，18 个模拟账户均未通过开发验证。等待结算后做空对账户净收益的影响从早期 +2.241 个百分点变为 2026 年 −1.626 个百分点。衰竭空单在 2026 年同时延后开仓和提前平仓，资金费改善 3.869 个百分点，净收益下降 1.363 个百分点。原始验收与分钟补查分列。没有可交付实盘的策略。

## V6　做空与多空双向对照

[已执行 Notebook](v6/Review_v6.ipynb) · [复核说明](v6/README.md) · [正式验收](v6/output/final.csv) · [逐方向收益](v6/diagnostics/legs.csv)

六个纯空账户、三个双向账户及一个纯多对照，开发验证通过 0 个。2026 年有空单的九个账户里，八个空头部分的价格收益为正，九个空头部分的净收益为负。多空共用十个名额，单列资金费、冲击、异常处罚及挤出的交易。没有接入交易端。

## V5　提前预警、波动和方向分步学习、微观结构

[已执行 Notebook](v5/Review_v5.ipynb) · [数据与复算](v5/README.md) · [正式验收](v5/output/final.csv) · [微观结构配对研究](v5/output/micro/increment.csv)

正式 12 项中 1 项通过开发验证，0 项通过两段历史共同验收。方向排序与上涨概率分开核算。成交、持仓量和盘口只在相同事件上做增量对照。FIGHT 单列，未发布交易策略。

## V4　启动阶段、极端右尾与退出

[已执行 Notebook](v4/Review_v4.ipynb) · [数据与复算指南](v4/README.md) · [12 项验收结果](v4/output/final.csv) · [准入清单](v4/output/accepted.json)

主实验 12 项中 3 项通过开发期验证，0 项通过全部验收。新增早期历史挑战，FIGHT 仅作案例。[两个涨跌先后模型](v4/output/diagnostics/race/exploratory.csv) 属于事后探索。预警覆盖、成交覆盖、次日方向和账户净收益分别评价。未向交易端发布策略。

## V3　主动成交、持仓、盘口、跨所与深度学习

[已执行 Notebook](v3/Review_v3.ipynb) · [数据与复算指南](v3/README.md) · [13 项结果](v3/output/final.csv) · [准入清单](v3/output/accepted.json)

主实验 13 项中 4 项通过开发期验证，0 项获得准入。额外的[次日延续研究](v3/output/diagnostics/continuation/exploratory.csv)有正向线索，账户层面未通过 5% 检验，属于事后探索。未接入交易端。

V5 新增的[盘口时效复查](v5/depth/summary.md)发现，两版重叠且原先可用的 2,285 行盘口中有 103 行未通过新检查。引用 V3 的盘口结论时应保留这一限制。V3 原始报告未改。

## V2　量价与费率基线

**本轮没有通过全部验收的策略。** 已从研究和交易工程移除 E、F。历史记录仅供审计。当前研究没有下单接口，候选不得自动接入交易端。

- [已执行的 Notebook](v2/Review_v2.ipynb)
- [旧流程审查](v2/legacy_audit.md) 与 [退役证据](legacy/README.md)
- [本轮约定](v2/protocol.md)、[运行中修订](v2/amendments.md)、[100 项验证](v2/results/validation.csv)、[8 项终评与拒绝理由](v2/results/final.csv)
- [准入结果](v2/results/accepted.json)、[终评锁定清单](v2/evaluation.sha256)、[隔离复算结果](v2/replication.json)

## 如何解读结论

使用币安公开历史合约池及指定微软 Qlib 一分钟数据。2024 年 7 月到 2025 年 6 月为初始训练与发现阶段，2025 年下半年为滚动验证。100 项试验只留下两组候选。终评使用 2026 年 1 月 1 日到 12 月 13 日 UTC 的 347 天。2026 年市场曾出现在旧研究，终评仍属历史复查。FIGHT 全程隔离，只在末尾回放。

| 账户 | 2025 下半年验证 | 2026 终评 | 双倍基础成本且再延 5 分钟 | 仅最近 90 天 | 逐笔方向 p | 八项 Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 急跌回补 4 小时 | +0.257% | +0.120% | −0.763% | −0.163% | 0.23544 | 1.00000 |
| 截面回归 24 小时 | +0.398% | +0.050% | +0.007% | −0.813% | 0.29383 | 1.00000 |

每个账户以 100,000 USDT 固定本金独立核算，单笔目标上限 500 USDT，最多 10 仓。收益与回撤受名义规模约束，不可简单按倍数外推。两组收益的 95% 区间均包含零，在单侧 5% 水平不能排除随机方向，没有证据支持两组已具备稳定优势。所有阈值、各次修订和局限详见报告。

## 用原环境复核

所有命令在当前本地缓存上离线执行。默认运行测试和报告一致性检查。`--inputs` 额外核实历史档案与面板摘要。`--reproduce` 从核实过的行情面板和信号特征开始，使用临时目录重算标签、训练、验证、回放与统计，不替换正式结果。`--review` 独立重算 Qlib 风险统计并执行 Notebook 生成报告。不要使用关闭断言的 Python 优化选项。

```powershell
Set-Location -LiteralPath 'D:\stock\Quant\binance_strategy'
$py = 'C:\Users\li\.conda\envs\quant\python.exe'
& $py -B run.py
& $py -B run.py --inputs --reproduce --review
```

[环境版本](v2/requirements.txt) 对应 Anaconda quant。原快照为 `D:\stock\data\qlib_data\binance_data\futures_20261215_021342_233521`。在 v2 目录内，`snapshot.py` 通过 Qlib 的 D.features 从该快照生成严格五分钟数据，`data.py init train valid test` 构造四段行情面板，`features.py init train valid test` 产生特征，`model.py` 拟合两种期限，`choose.py` 选择，`evaluate.py --seal` 检测终评锁定文件，`evaluate.py` 进行固定重放，`explain.py` 做事后分析。前述底层构建命令会重写缓存，原地复核推荐使用上面的隔离入口。任何输入摘要变化均应调查原因，保留原样本、原结论和原锁。已使用的 2026 年样本不能继续充当新模型的独立验收集。

## 数据与代码索引

| 内容 | 入口 |
| --- | --- |
| 原始归档与数据风险 | [额外历史年](v2/ext/README.md)、[12 月补充](v2/december/README.md)、[近期行情对齐](v2/data/test/quality.csv)、[分钟压力](v2/minutes/README.md) |
| 参考因子、固定规则与截面排序 | [特征](v2/features.py)、[初始规则](v2/rules.py)、[时段假说](v2/clock_research/README.md)、[扩展规则](v2/universe_rules.py) |
| 模型训练与独立诊断 | [训练](v2/model.py)、[时间折](v2/results/model/folds.csv)、[因子排名相关](v2/results/information.csv) |
| 执行与统计 | [交易账本](v2/ledger.py)、[市场回归](v2/market.py)、[检验与门槛](v2/inference.py)、[各时间窗口](v2/results/windows.csv) |
| 收益与归因 | [急跌回补日收益](v2/results/replays/test/rebound-2-4h_daily.csv)、[截面模型日收益](v2/results/replays/test/model-3-24h_daily.csv)、[逐月](v2/results/month.csv)、[逐币](v2/results/symbol.csv) |
| 本地逐笔成交 | `v2/results/replays/test/rebound-2-4h_trades.parquet`、`v2/results/replays/test/model-3-24h_trades.parquet` |
| 独立案例及加压 | [FIGHT](v2/results/case.csv)、[补充分钟结果](v2/results/minute_supplement.csv)、[Qlib 风险核对](v2/qlib_risk.csv) |
| 测试 | [研究与账本测试](v2/test_research.py)、[市场因子测试](v2/test_market.py)、[隔离复算](v2/reproduce.py) |

交易工程仍保留已有账户的历史账本和只减仓清偿能力。研究报告不替代逐档成交、保证金、跳空及强平模拟，不提供任何实际获利保证。
