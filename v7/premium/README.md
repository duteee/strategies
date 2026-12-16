# V7　五分钟合约溢价指数

## 来源和可见时刻

输入为 V4 的 [早期成交面板](../../v4/prices/quality.csv) 和 [近期成交面板](../../v4/recent/quality.csv)。V7 的工作仅使用合约代码、成交日历和成交额，不读模型、研究标签、成交账户或策略盈亏。每个合约只对至少有一根正成交额记录的月请求 USDⓈ-M [官方月档](https://data.binance.vision/?prefix=data/futures/um/monthly/premiumIndexKlines/)，2026 年 12 月 1–13 日按同样条件请求[日档](https://data.binance.vision/?prefix=data/futures/um/daily/premiumIndexKlines/)。文件列表以 [plan.csv](plan.csv) 记录，下载地址、状态、字节及 SHA-256 见 [manifest.csv](manifest.csv)。

[币安市场数据文档](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data)使用开盘时间识别溢价指数 K 线。取每行第 5 列 close 原始小数。比如 0.001 表示 0.1% 的溢价。输出保存为单精度浮点数，有效的零原样保留。原始溢价指数、当时公开的预估费率、实际结算费率有不同含义。这里无法取回每个历史决策时刻显示的预估费率或当时实际收包时间，不能提前用结算结果作输入。

- `history/{sym}.npy` 从 2021-01-01 00:00 UTC 起算，长度 367,776。`recent/{sym}.npy` 从 2024-07-01 00:00 UTC 起算，长度 258,048。两者均与同段 V4 数组逐行对齐。
- 索引 t 指向开盘时刻，记录须满足 `close_time = open_time + 299999` 毫秒。第 t 根的 close 最早在 t+1 的起点才可用于判断。任何需要保留传播延迟的模型可再滞后一根或更多。
- 按 UTC 毫秒精确定位，不排序平移、不填前值。错位、跨档、非有限、重复时点、时间不合或价格范围矛盾的原始行不能写入。同一时点重复则全部排除。没有数据的位置均为 NaN。原档内有溢价但合约本身无交易的行按原档保留，交易资格仍须检查成交面板。
- 请求集合按合约月或日的正成交额确定，不应把请求是否存在、全档样本数、当期缺档统计或清单作为输入。对具体的有交易决策行，该行自身已经满足该月或该日请求条件。这些规则仍不能保证供应商未做事后修订。

## 主档及日档增量

**建模读取 `daily_repair/{history,recent}/{sym}.npy`**。顶层 `history`、`recent` 均为主档原件，日期及数组形状完全相同。每段的 302、667 表示该段合约数，同一个合约可在两段出现。

| 指标 | 早期 | 近期 |
|---|---:|---:|
| 有成交额的五分钟 | 59,950,700 | 114,423,662 |
| 主档请求 | 6,984 | 20,062 |
| 主档成功 | 6,983 | 20,030 |
| 主档原始行 | 59,890,803 | 114,348,039 |
| 主档匹配的有量窗口 | 59,703,828 | 113,755,044 |
| 补充日档请求 | 1,218 | 1,477 |
| 补充日档成功 | 1,215 | 523 |
| 补充日档额外匹配 | 244,656 | 149,982 |
| 最终匹配 | 59,948,484 | 113,905,026 |
| 最终缺失 | 2,216 | 518,636 |
| 最终匹配率 | 99.9963% | 99.5467% |

以上比例由全市场正成交额的五分钟记录计算。两段合计 173,853,510 / 174,374,362，匹配率 99.7013%。这个数字不代表特定信号的可用性或连续历史特征的覆盖率。主档合计 27,013 份成功，另 33 个合约月无档，[对象索引复核](missing.csv)亦未找到相同粒度的对应日档。较大的空档见 2025–2026 年部分中文代码，无法用合法的同期观测填充，不做插值。

主档内部有整日缺失。例如 2026-06-29 的 524 个有量合约均未匹配到月档溢价。2021-07-01、07-24 至 07-27 也发生过跨合约空档。对月档可用但对应的某个正成交额时点缺数据的合约日，另查同源 5 分钟日档。全部标准由日期、成交额和是否已有溢价值确定。[增量来源清单](daily_repair/manifest.csv)列出每次请求。额外读取 1,738 份日档的 498,874 行，对已有的 104,170 行逐项比较，float32 下没有差异。仅在确有当根成交且无主档值时用日档记录的同一根 close，新增 394,638 行，另有 66 行不在有量缺口范围。若同一天与主档有任何冲突，整份日档不用于新增观测。本次未发生冲突。余下 957 个缺失日通过 [86 份按合约月保存的对象清单](daily_repair/absence.csv)核验。

6 月 29 日恢复 149,982 根，余下缺 864 根。FIGHTUSDT 在近期全部有成交的 93,453 根中匹配 92,589 根，11 月 28 日至 12 月 13 日的 4,608 根全部匹配。不同日期、流动性与标的的缺失程度不同，不应仅比较某模型刚好有值时的结果。

- [总体和两种覆盖口径](summary.json) · [逐日缺口及恢复量](daily.csv)
- 主档逐文件[早期](history_coverage.csv)及[近期](recent_coverage.csv) · 主档逐币[早期](history_panels.csv)及[近期](recent_panels.csv)
- 日档逐文件[早期](daily_repair/history_coverage.csv)及[近期](daily_repair/recent_coverage.csv) · 最终逐币[早期](daily_repair/history_panels.csv)及[近期](daily_repair/recent_panels.csv)

## 完整性与重建

全部成功主档均比对本地清单及 ZIP CRC。按文件相对路径 与前缀 `V7-5m-` 拼接后的 SHA-256 对 200 取余为 0 固定抽样，另纳入全部 FIGHTUSDT，抽检[发布方摘要](checksums.csv)，独立用标准库 CSV 与 UTC 日历逐行重算并比对对应数组切片（包括 NaN）。[早期](history_sample.csv)和[近期](recent_sample.csv)分别留存每档抽检行数。主档独立重算共 160 份、921,460 行。补充日档另由标准库重新解析所有成功的 1,738 份，独立生成合并数组并逐值比对。对日档以相对路径散列对 25 取余为 0，加所有 FIGHTUSDT，共抽验[70 份公开摘要](daily_repair/checksums.csv)。未抽样的文件没有逐个请求官方校验码。

在本目录运行本地复核，读取原始 V4 量价面板，不触发外部请求。第二个命令还会重新检查原始压缩档并重写相同的两个抽样清单及两份数组校验记录。请勿使用 Python 的 `-O`。

```powershell
$py = 'C:\Users\li\.conda\envs\quant\python.exe'
& $py -B test_premium.py
& $py -B verify.py --raw
```

[完整性摘要](audit.sha256)相对本目录。原 ZIP 摘要单独收录于主清单。进度日志不作为最终输入。初次取得 XRPUSDT 2023-09 发生网络截断，首次历史合并拒绝写入，重试成功后按原规则复核。独立核验脚本首次运行缺少 `Path` 导入，补齐后对两段面板重跑。数据筛选规则未改。

如需依公开源重新下载，请另建研究副本保留 V4 的基准文件，在该副本的本目录顺序运行下列命令，成功后再进入下一步。源档可能发生修订。代码按月优先，未以其他粒度替代。旧日期缺口即使后来补档也不应覆盖本轮结果。`secondary.py` 为初次抓取使用的可选反向工作队列，独立重建只需主程序。

```powershell
& $py -B source.py 12
& $py -B recover.py
& $py -B align.py both
& $py -B verify_vendor.py --final
& $py -B verify.py history --raw
& $py -B verify.py recent --raw
& $py -B supplement.py fetch build
& $py -B verify_overlay.py --proof
& $py -B coverage.py
& $py -B test_premium.py
& $py -B verify.py --only-seal --seal
```