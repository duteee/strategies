# 2026 年 12 月补充档案

范围为 UTC 2026-12-01 00:00 至 2026-12-14 00:00 左闭右开。仅核查上游指定的 10 个 USDT 合约。来源为 Binance [永续日档](https://data.binance.vision/?prefix=data/futures/um/daily/klines/) 与[已结算资金费率接口](https://fapi.binance.com/fapi/v1/fundingRate)。未使用任何交易账户。

[逐日档案](daily.csv) 列出 130 个预期文件。91 个已获取并通过 S3 目录单部分 ETag 与 ZIP CRC 核对，另 39 个 404 均经目录核实不存在。[逐币覆盖](manifest.csv) 保存原始响应与输出文件 SHA-256。合计 26,208 根 K 线，20,711 根数量与成交额同时为正，507 条费率。

- MATIC、FRONT、EOS 的 13 天 K 线均无归档，CSV 仅有表头。各 39 条费率保留，不据此推测价格或成交。
- ANTHROPIC 的 3,744 根 K 线全部零成交，资金费率接口返回空数组。
- MDT 有 1,991 根正成交，SYRUP、USDC、JUP、HEI、MOVR 各有 3,744 根正成交，均有资金费率。

文件名使用完整合约代码。例如 [JUP 五分钟档](bars/JUPUSDT.csv) 与 [JUP 资金费](funding/JUPUSDT.json)。K 线时间列为 UTC 起点毫秒，字段按合并接口重新排列，原始十进制值按字符串导出。没有进行收益分析。

在 quant 环境运行 `python -B verify.py` 使用缓存 S3 列表核对全部原始文件与输出哈希。用 `python -B fetch_december.py` 可复取缺少的公开数据和重新检查合并结果。已存在的档案若不一致会报错。