# 币安与 Bybit 永续合约的五分钟特征

这是跨交易所的行情输入，所有计算仅用价格和成交额。研究依然假设在币安执行。没有读取策略收益、交易账户或凭据。详细定义见 [design.md](design.md)，FIGHT 只作单列案例。

## 选择数据源

实测 [Bybit 的公开 K 线目录](https://public.bybit.com/kline_for_metatrader4/) 列出 23 个名称，不含 FIGHT。[OKX 历史数据中心](https://www.okx.com/historical-data) 提供历史 OHLC，[历史 K 线 API](https://www.okx.com/docs-v5/en/#order-book-trading-market-data-get-candlesticks-history) 每次上限 300 条，IP 每 2 秒 20 次。相同时间的接口探测中，BTC-USDT-SWAP 返回 300 根，FIGHT-USDT-SWAP 返回 51001。见 [availability.json](availability.json)。

本次选用 [Bybit 的 USDT 永续 5 分钟成交价](https://bybit-exchange.github.io/docs/v5/market/kline)。以 2024-07-01 00:00 UTC 为下标 0，仅对 [候选清单](../cohort.parquet) 中的时间段和预热窗按需请求，共 8,519 页，不把结果视作全市场连续行情库。[requests.csv](requests.csv) 中 start 闭、stop 开，每根 300 秒。[manifest.csv](manifest.csv) 中 n 为单页返回条数，sha256 为解压后原始 JSON 摘要，server_ms 为服务端响应时间。重叠页面逐根核对，统计行情条数时去重。

## 数据覆盖

本次请求涉及 639 个候选名称，587 个在该窗口找到 Bybit 价格。其中 137 个获得了历史记录但不在抓取日的活动合约快照中，直接使用当前上市名单会漏掉这些标的。8,519 页均取得明确响应，741 页标记无此符号，515 页请求期内没有记录。去重后请求了 4,534,740 个币种时点，得到 3,833,422 根 K 线。每个候选最多使用其前 289 根报价。

| 阶段 | 原候选数 | 有效候选数 | 有效占比 | 有效币种 / 原币种 |
| --- | ---: | ---: | ---: | ---: |
| 初始 | 113,292 | 104,186 | 91.96% | 264 / 278 |
| 训练 | 218,572 | 196,923 | 90.10% | 343 / 376 |
| 验证 | 432,341 | 358,137 | 82.84% | 486 / 536 |
| 测试 | 673,667 | 551,610 | 81.88% | 455 / 528 |
| FIGHT 案例 | 2,473 | 2,473 | 100.00% | 1 / 1 |

排除 FIGHT 后，1,437,872 个候选中 1,210,856 个可用，占 84.21%。212,712 个时点缺少 Bybit 当前报价，7,820 个的连续历史不完整，78 个的近一小时成交活跃度不足，6,406 个未通过价格单位检查。极端真实价格偏离也可能触发该检查。样本覆盖数量和收益统计应分开解读。

FIGHT 案例期从 2026-11-28 至 12-13，4,608 个时点均有原始行情，4,584 个时点满足完整特征条件。含热身期的 Bybit 记录中有 4 根零成交 K 线，造成 24 个时点不满足连续 12 根有成交的要求。原候选清单中的 2,473 个案例时点均可用。

[8 项自动化测试](tests.log) 已通过，包括修改未来价格不影响当前结果、窗口边界、单位防错、领先方向符号和清单一致性。独立核查按币种、阶段、可用状态各取一个时间点，从原始 Bybit JSON 与币安本地数据手算，覆盖 1,926 个样本。

## 使用约定

| 文件 | 用途 |
| --- | --- |
| [aligned.parquet](aligned.parquet) | 按原清单逐行对齐，用 sym 和 t 一对一左连接，保持缺失记录 |
| [coverage.csv](coverage.csv)、[quality.csv](quality.csv) | 每阶段、币种的可用性和排除原因。每行只取第一个不合格原因 |
| [symbols.csv](symbols.csv) | 合约规格核查、独立请求区间内的有效观测条数和无效代码页数 |
| [fight_prices.parquet](fight_prices.parquet) | 11 月 28 日至 12 月 13 日的同步原始行情，包含当根收盘，仅作核查 |
| [fight_features.parquet](fight_features.parquet) | 逐时点的延迟特征，observed_bar 为 t−1，is_candidate 为原清单标记 |
| [development.parquet](development.parquet) | 先行输出的 init 和 train，已与全量的对应子集逐值比较 |

x_coverage 等于 1 代表特征完整，0 时其余 8 列均为空。不要把缺失值当成零偏离。x_basis 是币安相对 Bybit 的溢价，x_lead12 正值表示 Bybit 在过去一小时涨幅相对更高，x_share12 是 Bybit 在两所合计成交额中的占比。报价均滞后信号收盘一整根 K 线。

价格比约束只能筛出明显的同名异物和单位错配。原始合约 ID 无法在两个交易所之间直接匹配，无法排除所有代币迁移与同名历史。盘口、到达延迟和真实成交机会均未验证。可用样本受到双所上市范围和流动性限制。评估跨所特征增益时，应在相同可用样本上与无跨所特征模型对照。

## 离线复核

在本目录用 quant 环境运行。首次先执行校验，避免回放覆盖原审计产物。

```powershell
$py = 'C:\Users\li\.conda\envs\quant\python.exe'
$env:PYTHONUTF8 = '1'
& $py -B release.py
& $py -B -m unittest -v test_alignment
```

已有缓存和校验清单时可额外运行 `& $py -B align.py` 重算输出，再运行 `release.py` 验证原始字节是否相同。`fetch.py` 与 `probe.py` 是最初取公开行情和探测数据源的脚本，离线复算不调用它们。交易所的新响应带有新的服务端时间，替换原始文件会破坏封存摘要。
