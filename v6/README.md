# V6　双向异动研究

[离线报告](Research_v6.html) · [已执行 Notebook](Review_v6.ipynb) · [冻结规则](protocol.md) · [逐项验收与原因](output/final.csv) · [正式准入](output/accepted.json)

此次在原样反向、下跌概率、短期挤空风险以及多空分别预测净收益之间做对照。覆盖 6 个纯空账户、3 个双向账户及 1 个纯多对照。开发验证通过 0，全部历史门槛通过 0。所有结果均为研究模拟，FIGHT 在训练和正式回测之外。V4 与 V5 已查看这些历史段。本轮不产生实盘指令。

## 数据与复核

|用途|资料|
|---|---|
|时钟与原始数据|[五分钟面板](../v4/README.md) · [Qlib 快照核对](../v5/snapshot_check.csv) · [资金费限制](../v4/qa/funding_review.md)|
|模型|[新训练程序](train6.py) · [八折明细](models/folds.csv) · [2026 参数](models/frozen/design.json) · [预测](models/frozen/scores.parquet)|
|回放|[主程序](run6.py) · [验证](output/valid.csv) · [早期](output/external.csv) · [近期](output/test.csv) · [分段](output/windows.csv)|
|逐笔与账户|[信号排队](output/test/PathBoth_orders.parquet) · [成交](output/test/PathBoth_trades.parquet) · [压力](output/test/PathBoth_stress.parquet) · [权益](output/test/PathBoth_5m.parquet) · [按日](output/test/PathBoth_daily.csv)|
|归因|[计算](diagnose6.py) · [逐方向](diagnostics/legs.csv) · [阶段](diagnostics/stages.csv) · [多单变化](diagnostics/capacity.csv) · [双向增量](output/test_pairs.csv) · [FIGHT](diagnostics/fight.csv)|
|QA|[13 项测试](test6.py) · [Qlib 核验](diagnostics/qlib.csv) · [复算器](repeat6.py) · [训练比较](replica_fit.json) · [账户比较](replica_account.json) · [完整性检查](verify6.py)|

沿用 V5 的 [Anaconda quant 依赖](../v5/requirements.txt) 与本地 V2 至 V5 目录。V6 读取已封存的原始预测、训练标签及面板，重新训练路径回归器与挤空分类器，V5 树模型与卷积网络使用当时保存的分数。本机 Qlib 来源为 `D:\stock\data\qlib_data\binance_data\futures_20261215_021342_233521`。没有重新下载数据。上游摘要、源文件与对应阶段的清单保存在各自版本目录中。哈希是本地完整性凭据，无法证明结果首次查看时间。

```powershell
Set-Location -LiteralPath "D:\stock\Quant\binance_strategy\v6"
$py = "C:\Users\li\.conda\envs\quant\python.exe"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "3"
& $py -B verify6.py
& $py -B test6.py
```

以下选项在 V6 下用独立临时目录复算并写入 `replica_*.json`。更换软硬件或版本后应另存研究副本，以免变动覆盖首次摘要。训练复算使用开发期数据，账户复算直接用冻结分数。回放时 V5 Direct 的每笔反向收益、反向退出棒和数量均与 Mirror 比较。价格、费用和资金费按原始精度计算。空单损失不封顶，异常时至少损失初始名义额。该处理不表示真实交易所的强平行为。

```powershell
& $py -B repeat6.py fit
& $py -B repeat6.py account
```

从源码重建时，在一份独立研究目录中保留 V2 至 V5 的原相对结构，在空的 V6 下放入程序、协议和协议摘要。按以下顺序执行，每步确认成功。生成报告需要名为 `quant` 的 Jupyter 内核，HTML 嵌入图片，不依赖外部脚本。Notebook 重跑会产生新单元编号和执行时间。不要覆盖已封存的报告及清单。

```powershell
& $py -B run6.py method fit validate freeze external test decide case
& $py -B diagnose6.py
& $py -B repeat6.py fit
& $py -B repeat6.py account
& $py -B test6.py
& $py -B report6.py
```

## 读表

`side` 为 1 时多头，为 −1 时空头。`t` 的零点是 2024-07-01 00:00 UTC，每步五分钟，决策于该棒收盘。`stage` 的 0 至 4 沿用 V5，5 是旧版冲高破位。`ret` 为账户累计净回报，`price` 为价格损益，`carry` 或 `funding` 为带正负号的资金费。账户表的比例均以初始十万 USDT 为分母，明细交易表的 `pnl` 是 USDT。案例的 `first` 为取得名额的第一笔交易对应信号时刻。`diagnostics/legs.csv` 中每个方向的净贡献均按全账户本金计。加总时只对同一个账户同一时期求和。不同账户可以持有相同标的和时段，不能当作独立样本。
