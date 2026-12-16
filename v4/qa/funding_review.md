# 资金费结算时钟独立核验

本检查区分公开历史中可见的结算、两侧声明周期不同的切换、两侧声明周期相同但中间少了预期时点三种情况。第一类可以对账，第二类要按当时周期理解，第三类保留不确定性。没有读取账户流水，不能判定任何账户是否被扣费、获付或获得了补偿。

## 全样本结论

对 2021-01-01 至 2026-12-13 UTC 的在册原始来源逐个做 SHA-256 对照，包括截至 2024 年 6 月的全部 7,231 份历史资金费 ZIP。合计核验 20,770 份 ZIP、585 份 JSON，涉及 703 个代码。4 个同小时重复记录中，仅保留唯一非零费率。共得到 2,823,523 个结算点。原始来源和统计见 [来源清单](funding_sources.csv) 及 [扫描结果](funding_scan.json)。数量只涵盖清单列出的可得历史，不能证明境外交易所全量历史无遗漏。

两端声明周期相同但实际间隔更长的 407 段中，399 段没有超过 9 小时。展开得到 392 个币、14 个 UTC 时点、404 个可疑币种时点组合，全部在 2026 年。与 V2 冻结行情逐项对照，404 处均存在正成交额，结算字段均缺失。主程序的独立时间窗重构与 [逐时点清单](funding_suspect.csv) 逐键一致。边界测试和对照结果见 [检查记录](suspect_check.json)。另有 639 次普通周期切换，9 段超过 9 小时的长中断中有 1 段跨周期。42,358 对相邻记录的至少一侧缺少历史标称周期，无法按同一标准判别短缺口。

## 2026 年 6 月 24 日 UTC

[Binance 资金费历史接口文档](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History) 说明了公共历史查询。核验用 `/fapi/v1/fundingRate` 的三个单小时窗口，单次上限 1,000 条，实际返回均低于上限。下表的目标组按本地月档相邻结算时间、两侧标称周期定义，和策略、成交及未来盈亏无关。

| UTC 窗口起点 | 全市场 API 条数 | 本地月档条数 | 目标组 390 个币在 API 中的条数 |
|---|---:|---:|---:|
| [00 时](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1782259200000&endTime=1782262799999&limit=1000) | 682 | 527 | 390 |
| [04 时](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1782273600000&endTime=1782277199999&limit=1000) | 18 | 16 | 0 |
| [08 时](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1782288000000&endTime=1782291599999&limit=1000) | 681 | 527 | 390 |

390 个币的两侧 `funding_interval_hours` 都是 4。月档 00 时后直接出现 08 时记录，API 也缺失中间的 04 时记录。[FIGHTUSDT 单币查询](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1782241200000&endTime=1782305999999&limit=1000&symbol=FIGHTUSDT) 与 AUCTIONUSDT 的跨时段查询同样如此。仅在原 V2 有事件的币里要求左右紧邻另外两个 4 小时间隔时，初筛得到 387 个。对全量月档复核时，使用所有币种和两侧原始周期字段，最终得到 390 个。

三个窗口内本地和 API 共有的 1,070 条记录，毫秒时间戳与费率均一致，费率允许绝对误差 1e-10。本地范围小于 API 全市场，差异清单见 [funding_diff.csv](funding_diff.csv)。例如 04 时 API 额外两项为 ONUSDT 与 ZECUSDC。前者被锁内按代码分类的排除表剔除，后者为 USDC 计价。币安的多个公开端点可能共享上游，双源一致仍不能确定异常的业务原因。

## 其余重点样本

- [ESPORTSUSDT](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1782237600000&endTime=1782305999999&limit=1000&symbol=ESPORTSUSDT) 在 6 月 24 日从 00 时跳至 05 时，两端都写 1 小时，少 4 个预期时点。
- [CATUSDT](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1784628000000&endTime=1784825999999&limit=1000&symbol=CATUSDT) 在 7 月 21 日至 23 日有 6 段相邻结算间隔为 2 小时，2 段为 3 小时，两端写 1 小时。少了 10 个预期时点。该币 7 月 23 日 08 时至 16 时的记录两端分别写 1 小时与 8 小时，归为周期切换。
- [0GUSDT](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1770854400000&endTime=1771174799999&limit=1000&symbol=0GUSDT) 在 2 月 12 日 08 时至 09 时从 4 小时改为 1 小时，2 月 15 日 02 时至 04 时从 1 小时改为 4 小时。[1000XECUSDT](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1783900800000&endTime=1783990799999&limit=1000&symbol=1000XECUSDT) 在 7 月 13 日 08 时至 09 时从 8 小时改为 1 小时。月档声明改变且 API 节奏同步变化。官方也说明[周期可能按规则动态调整](https://www.binance.com/en/support/announcement/detail/e4445d0389ce4defa6009021fcf6ee46)，固定每 8 小时等间隔补费会产生错误。
- [AIAUSDT](https://fapi.binance.com/fapi/v1/fundingRate?startTime=1765411200000&endTime=1768953599999&limit=1000&symbol=AIAUSDT) 和 PUMPUSDT 的长中断样本分别跨 955 与 504 小时。API 与 ZIP 未返回中间的其他结算，按原始五分钟数组核验，中间只有 3 根、6 根正成交额。该类片段可能涉及停牌、代码复用或价格数据缺失，不宜按连续在市合约插值。既有执行账本针对超过 9 小时的间隔另有异常处理。

8 组单币查询的 177 条记录均逐条匹配月档，参见 [时间与费率对照](funding_pairs.csv)、[请求地址及响应校验值](funding_checks.csv) 和 [分组复核](funding_group.csv)。API 中缺失的时间点保持缺失。本核验没有将任何历史数据回填给策略。

## 使用限制

`funding_exceptions.csv` 的 `declared_long` 表示左右声明周期相同且实际间隔更长。`period_change` 表示声明改变且间隔未超过两者的较长值。`long_transition` 表示声明改变、间隔亦超过两者的较长值。对原始 API 补档无法获得历史声明周期的部分，扫描器仅统计或提示邻近节奏，保留原 9 小时保护。月档声明是事后核验依据，模型和选币均不可使用本表。

`funding_suspect.csv` 仅保留两侧声明周期相同、实际间隔比标称值长且至多 9 小时的情况，按原周期逐个列出中间预期时间。以 2024-07-01 00 时 UTC 为 t=0，每个 t 为五分钟棒的开始。只有 `enter < t <= leave` 的订单落入这一压力测试。与[交易所对资金费的说明](https://www.binance.com/en-AE/support/faq/detail/360033525031)一致，资金费计算应考虑标记价。旧档缺少标记价时用开盘价近似。入场根不收、平仓根计收是针对整根均价成交采用的边界约定，不能据此断言真实成交和结算的先后。

在可疑窗口中将每笔既定订单至少按名义本金全损重算，仅用于独立压力诊断，不能把处罚金额解读为实际资金费，也不能利用未来缺档信息删除订单。

## 复核方法

在策略根目录用 quant 运行下列命令。核验脚本只在本目录内写衍生清单，重新运行前应保留原清单以便比对。默认离线使用本地响应快照。确有缺档时，`funding_compare.py --fetch` 仅补取缺少的公开响应。源 ZIP、原行情数组和 V2/V3 历史目录均以只读方式打开。

```powershell
$py = "C:\Users\li\.conda\envs\quant\python.exe"
& $py -B v4\qa\funding_intervals.py
& $py -B v4\qa\funding_compare.py
& $py -B v4\qa\check_suspect.py
```
