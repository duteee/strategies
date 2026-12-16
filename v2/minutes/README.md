# Qlib 时段补充分钟核验

只使用原窗口已锁定的八份交易账本，读取合约、入场编号、离场编号和缺失标记。4,603 笔记录中有 76 笔缺少延迟一分钟的成交诊断。提取两端并去重，共 7 个合约、146 个五分钟窗口。没有改写原信号、交易日程、价格、判据或收益。

[coverage.csv](coverage.csv) 以 sym 和 tick 作为唯一键，tick 的第零根从 UTC 2024-07-01 00:00 开始，每根五分钟。

- base 为原根第 1 至第 5 分钟总成交额除以总数量。
- late 为原根第 2 分钟至下一根第 1 分钟总成交额除以总数量。
- ok 要求六条分钟记录完整，两个窗口均有正成交额与正数量，base 与原 test 面板的相对误差不超过 0.000002。原面板若已有 late，同时校验该值。

全部 146 个窗口通过，最大相对误差约 5.40 × 10⁻⁸。另用 Decimal 直接处理归档 CSV 的原始数值，逐个核验 292 个 VWAP，和导出结果的最大相对误差约 2.22 × 10⁻¹⁶。

数据来自 Binance 的 [USDⓈ-M 每日 K 线归档](https://data.binance.vision/?prefix=data/futures/um/daily/klines/)。38 份分钟 ZIP 的 ETag、CRC 与 SHA-256 已核查。详见 [归档清单](manifest.csv)、[订单来源](inputs.csv)、[逐窗口误差](checks.csv)、[汇总](summary.json)、[文件哈希](files.sha256)。

在本目录用 quant 环境运行 `python -B verify.py` 可离线核对。需要重建时，先运行 `python -B supplement_minute.py`，再运行核对脚本。若缺少本地原始 ZIP 或目录缓存，则会访问公开归档。