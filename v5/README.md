# V5　启动阶段与极端涨跌预测

[离线报告](Research_v5.html) · [已执行 Notebook](Review_v5.ipynb) · [主研究协议](protocol.md) · [验收表](output/final.csv) · [准入清单](output/accepted.json)

主实验 12 项，只有 Direct 通过开发验证，两段历史共同合格 0 项。V4 曾看过同一批市场回报。本轮没有前瞻盲测，没有把任何候选发布到交易端。字母和名称限本轮使用。

## 证据索引

|研究问题|文件|
|---|---|
|哪些币触发，信息何时可见|[扫描条件](scan.py) · [无标签事件键](events.parquet) · [持有窗口与两小时输入](dataset.py) · [早期补档和首次程序修订](amendments.md)|
|如何训练|[分步分类与校准](fit_tree.py) · [时序网络](temporal.py) · [2026 冻结设计](fit/frozen/design.json) · [实际训练轨迹](fit/frozen/trace.json)|
|预警能否提前|[983 个窗口](output/diagnostics/episodes.csv) · [覆盖率](output/diagnostics/coverage.csv) · [逐窗口选中和成交](output/diagnostics/entry_times.csv) · [FIGHT 仓位竞争](output/diagnostics/case_competition.csv)|
|波动和方向|[概率表现](output/diagnostics/performance.csv) · [方向分组](output/diagnostics/direction_bands.csv) · [反向分数与风险对照](output/diagnostics/score_controls.csv) · [命中统计](output/diagnostics/selection.csv) · [右尾成交分解](output/diagnostics/realization.csv)|
|账户|[开发验证](output/valid.csv) · [早期挑战](output/external.csv) · [2026 复核](output/test.csv) · [分窗](output/windows.csv) · [配对净额](output/test_pairs.csv) · [准入逻辑](study.py)|
|原始账本示例|[Split 计划](output/test/Split_orders.parquet) · [成交](output/test/Split_trades.parquet) · [压力成交](output/test/Split_stress.parquet) · [权益](output/test/Split_5m.parquet) · [按日](output/test/Split_daily.csv)|
|资料限制|[V4 早期数据](../v4/prices/README.md) · [原资金费问题](../v4/qa/funding_review.md) · [标签时钟独立复核](edge_audit.py) · [异常行](output/diagnostics/edge_rows.csv)|
|微观结构|[配对细则](micro_plan.md) · [分钟](minute/README.md) · [持仓](position/README.md) · [盘口](depth/README.md) · [覆盖](output/micro/coverage.csv) · [账户](output/micro/accounts.csv) · [增量](output/micro/increment.csv) · [机制](output/micro/mechanisms.csv)|
|复验|[指标与时钟测试](test_v5.py) · [训练复算](replication_train.json) · [账户复算](replication_account.json) · [微观结构复算](replication_micro.json) · [逐日重载](blind_check.py) · [逐折差异](prefix_check.csv) · [Qlib 风险](qlib_risk.csv)|

## 运行环境与复核

Windows PowerShell，Anaconda quant 环境，需启用 Python 断言。Notebook 使用名为 `quant` 的 Jupyter 内核。依赖版本见 [版本快照](requirements.txt)。与 V3 共用项目内的 `.deps`（包括 PyTorch 2.11.0+cu128），沿用本地 NVIDIA GPU。未更改交易工程或系统服务。以下命令在 V5 路径执行。

```powershell
Set-Location -LiteralPath "D:\stock\Quant\binance_strategy\v5"
$py = "C:\Users\li\.conda\envs\quant\python.exe"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "3"
& $py -B release_check.py
& $py -B -m unittest test_v5 -v
& $py -B minute/test_minutes.py
& $py -B position/test_position.py
& $py -B depth/test_depth.py
```

完整性检查会读取本地 V4 阶段和数据清单、面板、V5 输入与输出。下列三次重算分别在独立临时目录生成文件，与本地原件比较，更新独立复算摘要。训练重算使用已固定的输入和训练标签，账户重算使用原冻结分数，微观结构重算使用独立归档的特征。无需重新采集行情。改变软硬件环境可能导致浮点差异。

可另运行 `& $py -B blind_check.py`。脚本从已存文件加载八折的模型、归一化参数和门槛，按 UTC 日切分特征，重算 189,355 个预测事件的 12 组入选判断。先评分再读取对应折的参考预测。批大小不同使卷积网络最大概率差约 4.77 × 10⁻⁷。未发现入选状态变化。该复算不评价当时上游特征能否及时到达。脚本写回 `prefix_check.csv`，如需换设备复验，请保留初次结果。

```powershell
foreach ($task in "train","account","micro") {
    & $py -B repeat.py $task
    if ($LASTEXITCODE -ne 0) { throw "复算失败 $task" }
}
```

## 深度重建的顺序

只在另一个研究副本中执行。先保留 V2、V3 和 V4 相对目录及其原始清单。数据源为 `D:\stock\data\qlib_data\binance_data\futures_20261215_021342_233521` 和已经校验的公开档案。`extend.py` 利用本地缓存或下载缺失的 2026 年 12 月五分钟档案，不改 V4 价格面板。`scan.py` 同时产生选样清单，微观资料按子目录说明准备。正式运行前先阅读协议，禁止删除历史清单来掩盖输入变化。每一步成功后再继续。

```powershell
& $py -B extend.py
& $py -B scan.py
& $py -B dataset.py x
& $py -B dataset.py dev
& $py -B audit_qlib.py snapshot
& $py -B study.py method
& $py -B fit_tree.py history recent
& $py -B study.py predictions validate freeze
& $py -B study.py external test decide case
& $py -B dataset.py full
& $py -B audit_qlib.py risk
& $py -B analysis_v5.py
& $py -B explain.py
& $py -B compete.py
& $py -B edge_audit.py
& $py -B capture.py
& $py -B blind_check.py
& $py -B micro.py lock run
```

微观结构单独固定 `micro.sha256`。已锁定的复算使用 `micro.py run` 或 `repeat.py micro`。重新生成报告前需先运行上面的隔离复算。`& $py -B build_report.py` 在 quant 内核执行 Notebook 并输出离线 HTML，内嵌图片、无远程脚本。每次执行时间和随机单元编号可能不同，请保留初次发布原件。

## 阅读口径

UTC 五分钟编号 `t` 的原点是 2024-07-01 00:00，早期可为负。收盘后 t+1 已知信号，t+2 棒 VWAP 为模拟入场价。每个账户独立，用 100,000 USDT 初始本金做加法盯市。金额为 USDT，百分比在 CSV 中以小数保存，基点字段为 `bp`。`ret` 在账户表表示净回报，事件标签表中表示次日标的收益。`d` 估计已发生大幅涨跌时向上的条件概率。门槛校准只估历史分位数，没有做概率再校准。共用阶段、币种和时段的模型存在相关性。任何模型都不得由历史案例、补充诊断或单次显著检验直接启用。
