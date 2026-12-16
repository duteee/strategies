# 2021 年 1 月至 2024 年 6 月 USDT 永续历史档案

## 资料范围

按 UTC 月份从 [Binance 永续 K 线月档](https://data.binance.vision/?prefix=data/futures/um/monthly/klines/) 和 [资金费率月档](https://data.binance.vision/?prefix=data/futures/um/monthly/fundingRate/) 分别枚举所有以 USDT 结尾的合约目录，保留历史退出交易的合约，不按当前交易所名单筛除。此处尚未过滤指数或特定非币种。历史以公开档案可恢复部分为限，目录未列出且后来被删除的对象无法由本次核查推断。

[官方对象目录](catalog.csv) 按月排序，列出 7,263 份五分钟 ZIP 和 7,231 份结算费率 ZIP，合计 14,494 份。7,279 个唯一合约月份中有 48 个只有 K 线月档，另有 16 个只有资金费率月档。后者在 [日档目录](https://data.binance.vision/?prefix=data/futures/um/daily/klines/) 中同样找不到对应五分钟文件，详见 [无行情币月](no_bars.csv)。

原始文件分层存放，月档、补充日档与接口响应不会互相覆盖。

| 位置 | 格式与用途 |
| --- | --- |
| `raw/5m/{sym}-{YYYY-MM}.zip` | 原始 12 列五分钟 K 线，首列为 UTC 毫秒开盘时刻 |
| `raw/fundingRate/{sym}-{YYYY-MM}.zip` | 原始 3 列结算档，保留真实时间、间隔和资金费率 |
| [manifest.csv](manifest.csv) | 逐月原始文件清单，`status=ok` 代表 S3 字节数、单部分 ETag、ZIP 成员、CRC 检查均通过。SHA-256 为本地重算 |
| [header_counts.csv](header_counts.csv) | 逐月表头统计。2021 年五分钟档全部无表头，2022 年上半年有表头和无表头两种档案，读取任何文件须看其 `header` 列，0 为无表头，1 为有表头 |
| [official.csv](official.csv) | 每月两类档案各取目录排序第一份，与官方 CHECKSUM 校验和核对。这 84 份是独立抽检，所有档案均另行核过 ETag 与 CRC |
| [API 清单](api_manifest.csv) | `api/fundingRate/{sym}-{YYYY-MM}.json` 为公开接口数组，`.response` 为原始响应字节，分别哈希 |
| [补充日档清单](daily_manifest.csv) | `daily/{sym}-{YYYY-MM-DD}.zip` 为原始每日五分钟档，清单给出实际需补行数、可恢复行数、表头与状态，404 表示未获取到该日档 |

无表头 K 线的列依次为 open_time、open、high、low、close、volume、close_time、quote_volume、count、taker_buy_volume、taker_buy_quote_volume、ignore。无表头首行属于行情，不应当作列名丢弃。

## 补充档案和合并约束

- [已结算 fundingRate 接口](https://fapi.binance.com/fapi/v1/fundingRate) 仅用于原始目录中有价格、无结算月档的 48 个合约月份。逐币检查代码、毫秒范围、排序、同五分钟记录和数字有效性。46 个月有数据，4,216 次结算全部未附有效 markPrice。BTCSTUSDT 2022-01 与 JUPUSDT 2024-01 均为空数组，不把缺记录换成零。接口文件独立于月档，避免重复计费。
- 仅为有月档的合约核查同月首末 K 线之间、相邻可见月份之间实际缺少的 UTC 采样点，获取与这些时点对应的官方五分钟日档。不向前扩展上市起点，也不延长最后一个可见交易日。合并时按合约和开盘毫秒精确匹配，只补原月档不存在的记录。日档若与月档重合，独立核对前 11 个原始字段，保留原月档。
- 有价格记录并不能证明有成交。`active_bars` 要求基础成交量、成交额、成交笔数均为正。若费率、成交量、价格缺失或处于暂停交易时段，使用方须保留这些异常，不能以复牌后的价格反填。

## 覆盖和追溯

62,444,167 根五分钟月档 K 线中，60,367,777 根数量、成交额、笔数均为正。额外检查 326 个币日，321 个有公开日档，318 个实际增加记录。日档补入 91,584 根，其中 74,064 根有正成交。507 根重叠记录与原月档逐字段一致。总计 62,535,751 根，60,441,841 根正成交。304 个历史代码中出现 221 个整月无成交的币月。

可见交易历史内部仍有 1,797 根缺口。ICPUSDT 2022-09 有 1,470 根，BNXUSDT 2023-02 有 177 根，TLMUSDT 2023-03 有 150 根。月度费率档及补充公开接口合计 706,181 条记录，其中 1,978 条所在五分钟区间没有 K 线。BTCSTUSDT 2022-01 全部零成交，JUPUSDT 2024-01 仅 66 根正成交，这两个月均无月档或接口结算记录。

[逐合约月度质量](quality.csv) 和 [原始汇总](coverage.json) 只统计月档。`holes` 仅包含同月实际首末之间的缺口，跨月记录见 [calendar_breaks.csv](calendar_breaks.csv)。`unusual_interval` 指同月相邻费率整点的时间差不等于后一次记录的费率周期，可能涉及周期切换。空白时间与数据不做插值。修复记录可查 [日档对照](daily_checks.csv)、[月度补缺](daily_by_month.csv) 与 [接口结算核对](api_checks.csv)。原始档与补充的汇总见 [逐月合并覆盖](effective_by_month.csv)、[逐合约合并覆盖](effective_by_symbol.csv)、[合并统计](effective.json)。统计列表示时间戳覆盖，不能保证真实撮合或标记价格可用。

[独立逐档扫描](anomalies.py) 检查成交额与币数的比值是否在日内该根高低价范围内（相对容差 0.01%），并检查主动买入量和成交额是否超过总量。详见 [异常时间戳](anomalies.csv) 和 [独立日档抽样](anomaly_examples.csv)。例如 2023-09-19 16:00 UTC 的 ALICEUSDT 五分钟月档、五分钟日档均记录数量 4,717.9 与成交额 34,020.5297，而同一时段的一分钟日档五根合计数量 43,549.3、成交额仍为 34,020.5297。未经核实的冲突数据不适合用于定价。原五分钟月档共发现 40 根 VWAP 超界，分布在 2023 年 9 月和 11 月，其中 17 根同时存在主动买入量异常。此处不修改任何原始记录。

本目录仅采集和核查历史档案，不查询账户、不计算信号、标签、收益或策略参数。读取脚本与原始归档清单的校验链保存在 [files.sha256](files.sha256) 和 [supplement.sha256](supplement.sha256)。

## 复核和重建

初次生成质量表时，Windows 下的并发读取使一次文件替换失败，见 `quality.log`。在写入前后增加重试，并从最后一个完整月份恢复，见 `quality_resume.log`。`audit.log` 是逐份清单对照结果。`python -B repeat_quality.py` 可在本目录的临时子目录中独立重算全部 42 个月，并比较 `quality.csv` 和 `coverage.json` 的 SHA-256，不触碰现有主表。[完整重算日志](repeat_quality.log) 最后两行确认两份文件与原表逐字节一致。

在本目录使用 Anaconda `quant` 环境。保留 `../../v2/ext/fetch.py` 的公共目录读取逻辑。已有完整缓存时使用下列命令复核。各脚本均按文件或单个月份流式处理，不把所有原始行情加载到内存。

```powershell
python -B quality.py
python -B audit.py
python -B audit_daily.py
python -B anomalies.py
python -B finalize.py
```

需要从官方数据源重建时，在新的同级隔离研究副本中先运行下列步骤。已有目录清单发生变化会中止，不默默更换档案。部分早期对象可能被交易所修订。

```powershell
python -B catalog.py
python -B download.py
python -B quality.py
python -B supplement.py
python -B absent.py
python -B daily.py
python -B official.py
python -B audit.py
python -B audit_daily.py
python -B anomalies.py
python -B finalize.py
```

批量下载按时间先后原子发布月度清单。首次采集还使用 `prefetch.py` 预读后续月份，`watch_daily.py` 监控已完成月份的缺口并提前准备日档。这两个辅助脚本对复算并无必要。