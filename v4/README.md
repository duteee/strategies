# V4　启动阶段、极端右尾与退出

[离线报告](Research_v4.html) · [已执行 Notebook](Review_v4.ipynb) · [研究约定](protocol.md) · [逐项淘汰原因](output/final.csv) · [准入清单](output/accepted.json)

**主实验 12 项，开发验证通过 3 项，全部准入 0 项。** 补充的 M、N 是看到结果后提出的两个模型，不参加原验收。2026 年是旧版使用过的历史复核。新增 2021 年至 2024 年上半年行情用于独立向前训练和早期历史挑战，两个时段均已揭盲。FIGHT/USDT 仅用于事后案例。没有向交易程序发送信号。

## 先看哪些证据

|问题|结果和代码|
|---|---|
|发现了多少大行情，能否赶上|[预警](output/diagnostics/coverage.csv) · [成交覆盖](output/diagnostics/entry_coverage.csv) · [错过原因](output/diagnostics/attrition.csv) · [阶段扫描](stages.py)|
|涨到过、收盘仍涨、先跌后涨如何区分|[阶段统计](output/diagnostics/stage_metrics.csv) · [条件方向](output/diagnostics/tail_discrimination.csv) · [匹配比较](output/diagnostics/direction.csv) · [标签](targets.py)|
|如何训练和比较|[八折与阈值](learn.py) · [训练审计](qa/fits.json) · [账本](book.py) · [验收代码](experiment.py) · [统计函数](../v2/inference.py)|
|账户证据|[开发验证](output/validation.csv) · [早期挑战](output/external.csv) · [2026 复核](output/test.csv) · [分窗](output/windows.csv) · [退出比较](output/test_exits.csv)|
|逐笔查账示例|[E 原订单](output/test/E_orders.parquet) · [成交](output/test/E_trades.parquet) · [压力](output/test/E_stress.parquet) · [五分钟权益](output/test/E_5m.parquet) · [日净额](output/test/E_daily.csv)|
|事后分析|[敏感性](output/diagnostics/sensitivity.csv) · [涨跌先后设计](race.md) · [补充成绩](output/diagnostics/race/exploratory.csv) · [先触线概率](output/diagnostics/race/hits.csv)|
|原始资料与质量|[月档与补档](history/README.md) · [早期转换](prices/README.md) · [资金费](qa/funding_review.md) · [Qlib 核对](qlib_sample.json) · [修订](amendments.md)|
|时钟和成本|[独立检查](qa/README.md) · [异常时段](controls.py) · [分钟补查](minutes/summary.json) · [分钟重算](output/minute_supplement.csv)|

时间按 UTC，`t` 为相对 2024-07-01 00:00 的五分钟棒开盘编号，可以是负数。`signal_utc` 为该棒结束，`entry_start_utc` 和 `exit_start_utc` 是成交棒开始。`ret`、`stress` 为相对初始 100,000 USDT 的小数回报。成交明细 `pnl` 和 `nominal` 单位 USDT。表中各账户独立模拟，不能把净额直接相加。板块行情和 BTC 风险用四因子回归另查。`depth` 表示一小时第三小的五分钟成交额，不代表真实盘口。

## 直接复核

在 Windows PowerShell 使用 Anaconda 的 quant 环境，Notebook 内核名也是 `quant`。版本见 [依赖快照](requirements.txt)。保留 Python 断言。以下读取现有结果，不重新采集行情。哈希校验要读约 13 GB。只需查看时直接打开 HTML 即可。

```powershell
Set-Location -LiteralPath "D:\stock\Quant\binance_strategy\v4"
$py = "C:\Users\li\.conda\envs\quant\python.exe"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "3"
& $py -B release_check.py
& $py -B -m unittest test_v4 test_extra -v
& $py -B forecast.py --replay
```

[独立复算器](replicate.py) 和 [补充复算器](repeat_race.py) 在临时目录重训或重放，比较后只更新各自校验摘要。主组从已固定的行情和事件开始，分任务重算训练标签、144 个模型目录文件、10 个标签与打分文件、300 个账户相关文件。补充组再对比 83 个文件。控制台和摘要里的 `bytes` 指逐字节相同的文件数。两轮对比全数一致。重算各环节时使用冻结的上游输入，复算不检验原始行情真伪。

```powershell
foreach ($task in "recent","history","valid","test","external") {
    & $py -B replicate.py $task
    if ($LASTEXITCODE -ne 0) { throw "复算中断 $task" }
}
& $py -B repeat_race.py
```

## 从面板重建

以下是生成顺序。在新的研究副本运行，保留相对路径以及 V2、V3 的数据和对应校验记录。不要覆盖归档。重建 HTML 和 Notebook 会产生新的执行时间与单元标识，故不要求其与原文件逐字节相同。研究清单只接受已锁定的同一份输入或完全一致的重建，不应为通过校验而删除已有清单。

1. 本地源为 `D:\stock\data\qlib_data\binance_data\futures_20261215_021342_233521`。早期月档、日档和结算补档由 [history](history/README.md) 生成，面板由 [prices](prices/README.md) 生成。另需保留 [qa 的资金费审计](qa/funding_review.md) 所列原始来源和异常清单。近期 [拼接器](assemble.py) 使用本地 V2/V3 和 `dec` 月末资料，重取缺档可加 `--fetch`，外部源可能已修订。
2. 使用上一节的环境变量和目录。先生成面板与特征，再分别拟合、锁定、复核。`qlib_audit.py` 检查指定日历及 Qlib 提供器样本。`minutes.py` 使用公开归档对缺少一分钟错位报价的成交做事后补查。
3. 下列综合生成命令仅适用于独立研究副本。每个环节成功后才能运行下一个环节。追加探索不会改写原 12 项的验收清单。

```powershell
& $py -B experiment.py method
& $py -B assemble.py
& $py -B stages.py recent history
& $py -B targets.py recent history
& $py -B experiment.py recent history validate freeze
& $py -B experiment.py test external decide case
& $py -B qlib_audit.py check risk
& $py -B minutes.py
& $py -B diagnose.py
& $py -B direction.py
& $py -B race.py
& $py -B entry_coverage.py
& $py -B attrition.py
& $py -B tail_check.py
```

再执行独立复算命令及 [检查说明](qa/README.md) 中的检查。`& $py -B build_report.py` 将用 quant 内核执行 Notebook 并导出无远程脚本的 HTML。V4 的本地清单不能证明时间戳、阻止人为改写全部清单或恢复历史留出集的独立性。

## 后续观测的边界

[固定评分程序](forecast.py) 的 `--replay` 命令只验证历史，使用已存模型逐条重算 64,192 条事件的 14 项分数，含未入选事件。它也核对前缀不变性并拒绝重复键、错日期、额外结果列和案例币。所有 V4 方案仍未通过准入。

我将数据截止后下一个完整 UTC 年（2027）设为可选的离线观测期。`--day YYYY-MM-DD EVENTS_PARQUET` 只接收当日按 `stages.py` 构建、剔除案例币的 83 列事件表，列为 `t`、`sym`、`stage`、`px` 与 [冻结设计](models/frozen/design.json) 中 79 项输入。以棒的开盘日期归档。在 `forward/日期` 下保存所有分数、输入及模型哈希，并记录前一天摘要是否存在。拒绝覆盖同一天。没有新行情时不创建任何观测结果。记录不含账户、下单或准入逻辑。

这是离线观测工具，未接入实时数据、未启动后台任务，也不能由特征表本身证明上游事件无遗漏或确在当时可得。新的方向性策略需在独立数据出现前另行固定经济假说、全体候选、样本期和验收标准。现有结果无法凭一次观察转为准入。
