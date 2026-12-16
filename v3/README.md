# V3　异动之后，谁还能继续涨？

[完整报告](Research_v3.html) · [已执行 Notebook](Review_v3.ipynb) · [主实验 13 项](output/final.csv) · [准入清单](output/accepted.json)

**正式准入 0 项。** 2026 年市场曾被此前研究查看。仅将 2026 年作为不参与本轮训练的历史复核，FIGHT 作为独立案例。没有向交易端或外部账户发送信号。所有收益来自研究模拟，按每账户 100,000 USDT 初始本金计。

## 推荐复核路径

| 研究问题 | 文件 |
|---|---|
| 先设了什么规则 | [主协议](protocol.md)、[验证前变更](amendments.md)、[方法](method.sha256)、[开发输入](development.sha256)、[终评冻结](evaluation.sha256) |
| 什么样的币进入池 | [筛选](cohort.py)、[历时覆盖](output/diagnostics/sample.csv)、[量价和去趋势](../v2/features.py) |
| 新因子是否使用当时可见数据 | [主动成交](flow.py)、[持仓](interest/README.md)、[四小时补丁](interest/EXTENSION.md)、[跨所](cross/README.md)、[盘口](depth/README.md)、[时间对齐](panels.py) |
| 怎样训练及提前退出 | [树、线性和拟合 Q](learners.py)、[时间卷积](deep.py)、[冻结权重](models/frozen/)、[退出与回放](engine.py)、[成交账本](../v2/ledger.py) |
| 是否胜过随机和简单模型 | [验证期](output/validation.csv)、[终评](output/final.csv)、[窗口](output/windows.csv)、[七项增量](output/incremental.csv)、[排序相关](output/diagnostics/ic.csv)、[同覆盖对照](output/diagnostics/matched.csv)、[统计方法](../v2/inference.py) |
| 稳健性与集中度 | [按月](output/diagnostics/monthly.csv)、[按币](output/diagnostics/assets.csv)、[方向](output/diagnostics/sides.csv)、[成本](output/diagnostics/friction.csv)、[分钟](output/minute_supplement.csv)、[五次初始化](output/diagnostics/seeds/all.csv)、[FIGHT](output/case.csv) |
| 事后探索，均不得准入 | [配对约定](pairs.md)、[配对结果](output/diagnostics/pairs/exploratory.csv)、[次日延续约定](continuation.md)、[分类结果](output/diagnostics/continuation/classification.csv)、[分组检验](output/diagnostics/continuation/specificity.csv)、[账户结果](output/diagnostics/continuation/exploratory.csv)、[去掉盈利大单](output/diagnostics/continuation/tails.csv) |
| 能否复现 | [Qlib 核对](snapshot_check.csv)、[风险核算](qlib_risk.csv)、[主测试](tests.log)、[持仓](interest/unit_v3.log)、[跨所](cross/unit_v3.log)、[盘口](depth/unit_v3.log)、[隔离复算](replication.json) |

在 `output/test/` 目录，键名加 `_orders.parquet` 为预约单，`_trades.parquet` 为成交及费用，`_stress.parquet` 为联合压力成交，`_5m.parquet` 为含空仓的盯市路径，`_daily.csv` 为日收益。主表收益字段为初始本金比例，订单金额字段为 USDT，时间均为 UTC。`N` 为时间卷积，`Q` 为拟合 Q。成交的 `opposite` 记录反向操作的净损益。`case`、`valid`、`qlib` 各窗口独立重置。`output/diagnostics/continuation/test/boost_trades.parquet` 是 24 小时模型的 391 笔成交，[登记明细](output/diagnostics/continuation/test/outcomes.csv)包含未成交、未选中与无法标记结果的事件。

## 在本机复核

既有 Anaconda 环境 `quant`，原始数据 `D:\stock\data\qlib_data\binance_data\futures_20261215_021342_233521`。在本文件所在目录启动 PowerShell。固定随机种子和 CPU 线程。Notebook 使用 `quant` 内核，通过本地结果和锁文件计算图表。复算训练需保留相邻的 `v2`、此处的 `panels` 等输入及锁文件，执行环境见 [版本表](requirements.txt)。额外分类实验用 scikit-learn 1.9.1。GPU 使用 RTX 5080、官方 PyTorch 2.11.0+cu128，额外依赖仅放在 `.deps`。新环境可参照 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 匹配兼容的驱动与官方源。更换硬件、软件版本或线程数后不能保证逐字节相同。

```powershell
Set-Location -LiteralPath 'D:\stock\Quant\binance_strategy\v3'
$py = 'C:\Users\li\.conda\envs\quant\python.exe'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '3'
& $py -B release_check.py
& $py -B -m unittest -v test_v3 test_results
& $py -B reproduce.py
```

`reproduce.py` 在工作区内创建独立临时目录，重算标签、重训模型并重放 13 项账户，完成后仅更新复算记录。该命令不重抓原始档案，不包括事后的配对、24 小时任务和多种子检查。`check_snapshot.py` 使用 Qlib 的 `D.features` 读回全部 529 个源合约再聚合，与本地缓存的 SHA-256 和执行数组逐值核对。`release_check.py` 检查当前发布清单。为防止覆盖已审计结果，以下重建命令建议在包含相对目录结构的副本中使用。

## 已有本地档案下的重建顺序

1. 复用 V2 锁定的分期价格、资金费和行情面板。`cohort.py` 生成候选。持仓、跨所和盘口按各自目录说明重建，持仓量必须再叠加 `extra4h.parquet`。主动成交已缓存 12 月日档，离线执行 `flow.py init train valid test case`。首次获取 12 月日档额外使用 `flow.py fetch`。
2. 运行 `panels.py base`，然后分别运行 `panels.py interest`、`panels.py cross`、`panels.py depth`。训练期只从已到期标签取样，缺失标价不能影响订单筛选。原来只做非神经模型拟合、随后在查看盈亏前废止的版本保存在 `revision1`。
3. 运行 `run_experiment.py method dev train neural validate freeze review`。方法、开发输入和终评三个锁的内容若不匹配将报错。锁定后不要把新模型混入原目录。检查 [训练日志](fit_main.log)、[神经网络](fit_neural.log)、[验证](validation.log)、[复核](review.log)。
4. 补充分析按下列命令运行。分钟补查若本地档案不足会访问币安公共日档。根据所需分析选择运行，不写回主实验准入结果。

```powershell
& $py -B check_snapshot.py
& $py -B qlib_review.py
& $py -B supplement_minute.py
& $py -B diagnostics.py
& $py -B friction.py
& $py -B stability.py
& $py -B pairs.py
& $py -B supplement_minute.py pairs
& $py -B continuation.py
& $py -B supplement_minute.py continuation
& $py -B specificity.py
& $py -B build_report.py
```

## 解读边界

主实验要求通过所有门槛，包括单侧 5% 的多重校正。历史价格中的可见变化并不保证实盘可按 VWAP 成交。盘口缺档、归档事后可见性、非随机下架、资金费到达时间和缺失的真实强平历史仍限制推断。24 小时任务是在见过结果后新增的，只研究次日价格延续，不沿用主实验的 18% 退出。当前应保持零准入，未对交易程序、仓位上限或风控参数作任何改动。
