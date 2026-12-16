# V8　条件择时与资金费

**六项新候选中两项通过开发验证，零项通过历史验收。四项固定时点对照不计入策略。** 本轮与 V7 使用相同历史，属于新机制的研究，不能充作独立前瞻验证。没有接口向实时交易系统发送信号或订单。

[离线报告](Research_v8.html) · [已执行 Notebook](Review_v8.ipynb) · [预先固定的方法](protocol.md) · [所有失败原因](output/final.csv) · [正式接受清单](output/accepted.json) · [前一轮报告](../v7/Research_v7.html)

## 从问题查证据

|问题|证据|
|---|---|
|信号和标签是否只用当时可得的信息|[原始事件检查](../v7/audit/README.md) · [方向模型](fit8.py) · [训练截止与校准门槛](fit/frozen/summary.json) · [输入列表](../v7/fit/frozen/design.json)|
|能否估计早入场与等候的收益差|[各方向与目标](diagnostics/quality.csv) · [2026 全部结算前预测](fit/frozen/prediction.parquet) · [事后标签](diagnostics/test_observed.parquet)|
|模型改变时机后是否多赚|[同订单比较](diagnostics/pairs.csv) · [早期检验](output/external_pairs.csv) · [近期检验](output/test_pairs.csv)|
|离开市场后哪一段损益变化最大|[拆账程序](cut8.py) · [统计](diagnostics/early.csv) · [提前结束的空单](diagnostics/test_ExitS_early.parquet)|
|如何复查一次真实模拟|[原始计划](output/test/ExitS_orders.parquet) · [常规成交](output/test/ExitS_trades.parquet) · [压力成交](output/test/ExitS_stress.parquet) · [五分钟盯市](output/test/ExitS_5m.parquet) · [日净额](output/test/ExitS_daily.csv)|
|策略是否合格|[开发验证](output/valid.csv) · [早期](output/external.csv) · [2026](output/test.csv) · [单独窗口](output/windows.csv) · [分钟补查](diagnostics/minute_supplement.csv) · [Qlib 风险复核](diagnostics/qlib.csv)|

## 解读

沿用 [V7 数据](../v7/README.md)、微软 Qlib 数据快照与五分钟永续回放。全部 UTC。早期是 2022-01-01 至 2024-06-30，验证覆盖 2025 年后两个季度，近期是 2026-01-01 至 12-13。t 为五分钟棒开盘序号，原点 2024-07-01 00:00，收盘时决策。E 为根据已知结算间隔预报的下一次时点。

Span 检查 E−20 至 E+5 分钟短窗口。Switch 用两个入场方案的预期差择时，Now、Late 分别固定在 E−20 和 E+5 分钟，三者同数量及原始截止时点。Exit 只更改原策略的退出，空用 Fade、多用 Start。模型在结算前决定是否 E−10 分钟退出。后缀 S 代表空，L 代表多。每列账户独立，不能把收益相加当作多策略组合。早期和 2026 各做十项 Holm 和 V5 至 V8 五十项合并 Holm，并检验六项择时差额。历史检验不会自动发布模型。

账户值以初始十万 USDT 为分母。`diagnostics/early.csv` 的 `price15` 和 `fee15` 是实际提前退出至其后 15 分钟内的价格和资金费差，原仓位先结束就以其实际结束时间截断。`after_price` 和 `after_fee` 是余下贡献。各项按退出方案减去未改时点的原型，正值有利。逐笔表金额为 USDT。时点分析是判定完成后的损益核对，未替换正式账本。Qlib 的 90 天原始分钟压力把无法重建的成交按至少名义全损处理。补查 43 笔全部解决，仅列为诊断。

## 在 quant 环境复核

```powershell
Set-Location -LiteralPath "D:\stock\Quant\binance_strategy\v8"
$py = "C:\Users\li\.conda\envs\quant\python.exe"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "3"
& $py -B test8.py
& $py -B verify8.py
& $py -B ../v7/verify7.py
```

[模型复算](models.json) 与 [账户复算](accounts.json) 在独立临时目录比较全部 90 份和 201 份文件。`verify8.py` 核对摘要、成交、两组压力、十项和五十项校正、方向与结论。完整重跑应在保留 V2 至 V7 原相对位置的研究副本执行，使用本次程序及协议。输入依赖 V7 已冻结的发行清单。以下命令按顺序逐条运行。报告需要 Jupyter 的 `quant` 内核，重新生成的时间及 Notebook 元数据可能不同。第一次创建新摘要才用 `--seal`。原有摘要无法通过该参数替换。

```powershell
& $py -B test8.py
& $py -B fit8.py lock
& $py -B fit8.py fit
& $py -B run8.py valid freeze external test decide
& $py -B repeat8.py models accounts
& $py -B diagnose8.py
& $py -B cut8.py
& $py -B minutes8.py
& $py -B report8.py
& $py -B verify8.py --seal
```
