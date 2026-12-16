# 异动候选的持仓与多空数据

**当前使用方式**　[四小时端点补充](EXTENSION.md) 给出全量补丁和合并方法。基础表未被覆盖，四小时字段必须叠加补丁后使用。原表和补丁共 16,506 个唯一合约日，均已下载。

## 适用范围

输入是上级锁定的 `cohort.parquet`。本模块仅读取 `sym`、`t`、`tag`，不接触收益、交易标签、下单账户或密钥。输出 [aligned.parquet](aligned.parquet) 按原始顺序保留全部候选，主键为 `sym,t`。每个阶段另存为 `init.parquet`、`train.parquet`、`valid.parquet`、`test.parquet`、`case.parquet`。仅 `case` 含 FIGHTUSDT，使用者必须在训练、调参、统计检验和市场基准估计中排除该组。

历史数据来自 Binance 的 [USDⓈ-M 每日 metrics 档案](https://data.binance.vision/?prefix=data/futures/um/daily/metrics/)。每个文件对应一个合约的 UTC 日。保留有候选的 15,378 个币日，对当日 00:00 至 01:00 开始的候选另查其前一日，共增加 350 个唯一币日，合计 15,728 份目标。4 小时变化若需要名单之外的前日数据，留空。因而 4 小时变化的缺失可能与时刻及前日是否有候选有关，不能把缺失当成零变化或当作独立随机丢失。

## 时间口径

`t` 是从 2024-07-01 00:00 UTC 起的五分钟 K 线零索引，决策时点在第 `t+1` 根开始。所有指标只取 `create_time` 精确等于第 `t−1` 根开始时刻的记录。以一根 12:00 开始的 K 线为例，12:05 收盘做决策，只读 11:55 时间戳，1 小时比较基准是 10:55。即使将 11:55 看成五分钟统计区间起点，该区间 12:00 结束，距离决策仍有整整一个五分钟区间。

[Binance USDⓈ-M 市场数据文档](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data) 对持仓量统计、头部账户与头部仓位多空比使用期末时间，对主动买卖量比使用期初时间。归档 `create_time` 没有保证历史实际发布延迟，故统一使用上述保守缓冲。每个币日按精确时间重排。非标准五分钟网格、合约错配、同刻冲突、无档和缺行均不拼接或回填。若记录只偏离标准时间数秒也不向前取整。原数据的负数和无穷值转为空值。

## 字段

| 字段 | 原始列或定义 |
| --- | --- |
| `oi_tick` | 源记录的五分钟序号，正常为 `t−1`，缺记录为空 |
| `oi_time` | UTC 源记录时间，无本地时区偏移 |
| `oi_age` | 决策时刻距源时间的五分钟区间数，正常为 2 |
| `oi` | `sum_open_interest`，合约标的数量，不能跨不同币种直接比绝对值 |
| `oi_value` | `sum_open_interest_value`，持仓名义价值 |
| `top_pos` | `sum_toptrader_long_short_ratio`，头部群体多空仓位比 |
| `top_acc` | `count_toptrader_long_short_ratio`，头部群体多空账户数比 |
| `all_acc` | `count_long_short_ratio`，全体多空账户数比 |
| `taker_ratio` | `sum_taker_long_short_vol_ratio`，主动买卖成交量比 |

头部群体按上引交易所说明为保证金余额排名前 20% 的用户。`oi`、`top_pos`、`top_acc` 和 `all_acc` 的 `_15m`、`_1h`、`_4h` 后缀依次表示相隔 3、12、48 根的相对变化，公式为 `x[t−1] / x[t−1−间隔根数] − 1`。值 0.1 表示提高 10%。计算只用两个精确时间端点，端点缺失或分母不大于零均留空。中间时段不插值。

## 核验与复算

1,440,345 个候选中 1,440,236 个有精确来源时刻。原批次 15,728 份日档里有 14,842 份乱序，323 条记录不在网格。32 份确定性样本与官方校验和一致，675 个键以原始 Decimal 端点独立验证。开发、训练、验证、终评和独立案例的五份阶段表及逐日质量记录均已在隔离目录复算并核对哈希。

- [档案清单](manifest.csv) 记录逐份 ZIP 的大小与 SHA-256。下载时检查 ZIP 的 CRC，计算时再次核对归档哈希。另以每月名单的首份档案和 FIGHT 首末两日为固定样本，对照交易所公开的 [.CHECKSUM](official.csv)。
- [逐币日质量](quality.csv) 记录归档缺失、非标准时间、错配、乱序、重复与冲突。[分阶段覆盖](coverage.csv) 和 [逐月覆盖](monthly.csv) 各指标列均为非空计数，分母为 `total`。
- [核查摘要](summary.json) 汇总关键数字。[文件哈希](files.sha256) 覆盖代码、清单与输出。[核查代码](verify.py) 重读原 CSV 时间并以 Decimal 抽验变化值，核对主键、阶段隔离、UTC 时间和逐份文件 SHA-256。合成测试还覆盖注入未来数据、严格缺失、跨日访问范围及字段顺序。

在本目录的 Anaconda `quant` 环境执行以下命令。已具备缓存时可直接运行后两项以检查，不触发联网下载。

```powershell
python -B download.py --workers 12
python -B align.py
python -B official.py
python -B -m unittest -v test_align
python -B verify.py
```

下载器只处理已锁定的清单，设置并发上限和共享请求间隔，遇到限流退避。已有 ZIP 优先复用。切勿在新候选名单下混用本次清单。当前输出描述离线可见的持仓与账户统计，不能证明实时推送及时性或大额订单可成交。
