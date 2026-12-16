# V7　上涨衰竭做空与资金费时机

**0 / 18 通过开发验证，0 / 18 通过历史验收。两项有效策略的目标尚未达到。** 多空分别拟合。BTC、ETH 用作基准，FIGHT 仅在判定完成后单独重放。流程没有交易接口，未部署策略。早期和近期历史曾用于研究，按旧标准复核的结果不具备新盲测的独立性。

[离线报告](Research_v7.html) · [已执行 Notebook](Review_v7.ipynb) · [冻结协议](protocol.md) · [修订说明](amendments.md) · [逐项判定](output/final.csv) · [准入清单](output/accepted.json)

## 从问题查证据

|要核实什么|查看位置|
|---|---|
|候选如何进入模型|[扫描](scan7.py) · [训练段探索](diagnostics/discovery.csv) · [目标](labels7.py) · [训练](train7.py) · [使用的特征和门槛](fit/frozen/design.json) · [生成方向信号](rules7.py)|
|各阶段的方向、净额和尾部概率|[预测诊断](diagnostics/prediction_quality.csv) · [诊断代码](skill7.py)|
|溢价可用性、缺档、预测误差|[合约溢价档案](premium/README.md) · [结算时刻核对](clock/README.md) · [费用代理](proxy7.py) · [误差](diagnostics/proxy.csv)|
|入场 vs 平仓|[预报费率分桶](diagnostics/funding.csv) · [周期](diagnostics/cycle.csv) · [价格轨迹](diagnostics/clock_path.csv) · [持仓](diagnostics/anchor_positions.csv) · [账户变化](diagnostics/changes.csv) · [拆分](diagnostics/timing.csv)|
|2026 年衰竭空的原始账本|[计划](output/test/Fade_orders.parquet) · [成交](output/test/Fade_trades.parquet) · [压力](output/test/Fade_stress.parquet) · [五分钟净值](output/test/Fade_5m.parquet) · [每日](output/test/Fade_daily.csv)|
|各账户收益和风险|[验证](output/valid.csv) · [早期](output/external.csv) · [近期](output/test.csv) · [子窗口](output/windows.csv) · [按方向](diagnostics/legs.csv) · [Qlib 指标](diagnostics/qlib.csv)|
|显著性及误差|[模拟精度](diagnostics/monte_carlo.csv) · [早期配对](output/external_pairs.csv) · [近期配对](output/test_pairs.csv) · [近期重合](output/test_overlap.csv)|
|分钟偏移或缺失是否改变判断|[原假设拆分](diagnostics/minute.csv) · [一分钟档案和摘要](diagnostics/minutes/manifest.csv) · [逐时点比价](diagnostics/minutes/checks.csv) · [单独补查](diagnostics/minute_supplement.csv)|
|数据与复算|[时间及现金流检查](audit/README.md) · [48 小时完整性](diagnostics/complete_history.csv) · [同棒结算风险](diagnostics/boundary.csv) · [案例](diagnostics/fight.csv) · [复算脚本](repeat7.py) · [验收核对](verify7.py)|

## 时间、数据和口径

- 指定 Qlib 快照为 `D:\stock\data\qlib_data\binance_data\futures_20261215_021342_233521`。沿用 [V5 快照核验](../v5/snapshot_check.csv)、[V4 五分钟行情](../v4/README.md)及 V6 成交逻辑。五分钟策略由本目录的[永续账本](ledger7.py)与[执行入口](run7.py)回放。另用微软 Qlib 的 `risk_analysis` 复核日净额。没有把现货换仓规则用作永续账本。
- 全部 UTC。`t` 为自 2024-07-01 00:00 起的五分钟棒开盘编号，可为负。t 棒收盘才决策，正常 t+2 棒 VWAP 成交。结算和溢价只读到 t−1。实际结算费仅供标签、资金流水及核对使用。溢价预报为历史近似，不能恢复交易所客户端每一秒的读数。
- `external` 早期为 2022-01-01 至 2024-06-30，`valid` 为 2025 年后两季，`test` 为 2026-01-01 至 12-13。`early` 和 `qlib` 各自重放近期的前八个月和最后 90 天。`case` 为 2026-11-28 起 FIGHT 单币，加入竞争的结果在 `diagnostics/fight.csv`。主模型和正式统计禁止使用案例数据。
- `side` 为 +1 表示多头，−1 表示空头。`ret` 和各贡献以十万 USDT 本金为分母，CSV 存小数。`price`、`funding` 带符号，账户与交易表的 `fees`、`penalty` 从损益中扣除。成交明细金额单位是 USDT。比较表的各分项已经转成对净收益的带符号贡献。`deferred` 和 `exited` 分别为单独切换开、平仓规则的触发数，不能把它们相加当成受影响的成交数。
- `minute` 是 Qlib 对应 90 天的正式不利价格情景。缺失按全损下限处理。`minutes7.py` 固定原订单，沿用 V4 的一分钟日档校验与成交额加权均价计算，仅改变诊断。110 笔缺口中有 108 笔可补，两笔仍保留全损。补查未进入训练或准入表。

## 本地复核

以下在 PowerShell 中执行，启用 Python 断言。`verify7.py` 检查研究包、已保存的复算记录、溢价和时钟摘要、账本及所有表的判定。首次上游核验使用 [V6 检查器](../v6/verify6.py)。完整复核可按下面命令运行。无需访问账户。

```powershell
Set-Location -LiteralPath "D:\stock\Quant\binance_strategy\v7"
$py = "C:\Users\li\.conda\envs\quant\python.exe"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "3"
& $py -B verify7.py
& $py -B test7.py
& $py -B clock/test_clock.py
& $py -B premium/test_premium.py
& $py -B ../v6/verify6.py
```

`repeat7.py` 在临时目录重训、重算，再对照锁定版本。早期 90 份、近期 54 份、账户 445 份都相同。诊断与报告后生成，不包含在这 589 份中。复算命令会写入摘要，推荐在保留原相对路径的副本执行。报告生成需要名为 `quant` 的 Jupyter 内核，重跑会生成新的渲染文件和执行时间。

## 从本地面板重建

在独立副本保留 V2 至 V6、V7 程序、`protocol.md` 和摘要、`amendments.md`、`clock`、`premium`。从公开源重取时先参照 [溢价说明](premium/README.md) 和 [时钟说明](clock/README.md) 还原输入，公开历史后续可能修订。以下命令按依赖排序，每步成功再运行下一步。正式包保留了两次修订的旧稿，复算不用旧稿做预测。源代码中锁定文件发生变化会触发断言。

```powershell
& $py -B scan7.py history recent
& $py -B labels7.py history recent
& $py -B discovery7.py
& $py -B train7.py lock
& $py -B proxy7.py history recent
& $py -B train7.py history recent
& $py -B run7.py method valid freeze external test decide case
& $py -B quality7.py
& $py -B diagnose7.py
& $py -B sensitivity7.py
& $py -B skill7.py
& $py -B detail7.py
& $py -B minutes7.py
& $py -B repeat7.py history recent account
& $py -B observe7.py --replay
& $py -B test7.py
& $py -B report7.py
```

保留 [audit](audit/README.md) 中的核验文件和 [校验逻辑](audit/verify.py)。分支复验可用 `verify7.py --check`，首次为新副本生成整包摘要用 `verify7.py --seal`。已有摘要只允许内容完全一致。V7 摘要覆盖最终程序、报告、模型、输入、账户、补充诊断和上游校验清单。运行日志和大型原始档案另存，原始档案按溢价说明独立检查。

## 新数据观察

[评分入口](observe7.py) 的 `--replay` 已核对 171,274 行非案例事件，18 个分数均与冻结输出完全一致，见 [结果](diagnostics/reload.json)。`--day YYYY-MM-DD EVENTS.parquet` 接收 2026-12-13 之后已结束的一个 UTC 日，输入仅含 [冻结模型](fit/frozen/design.json) 所列 128 项和 `sym,t,stage,px`，须按规则构造时间可见特征，禁用 FIGHT。它写入新的 `observations` 子目录，拒绝重复日期，输出始终标为未核验、不可入选。它不能证明输入的历史可见性、日期连续性或盈利。没有自动抓取、下单或后台调度。
