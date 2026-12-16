# USDⓈ-M 月度公开数据复核

## 范围与入口

主区间为 2024 年 7 月至 2025 年 6 月，按 UTC 月份排列。以 Binance 公开 [资金费率目录](https://data.binance.vision/?prefix=data/futures/um/monthly/fundingRate/) 与 [K 线目录](https://data.binance.vision/?prefix=data/futures/um/monthly/klines/) 的历史 ZIP 对象并集建表，保留历史消失合约，要求名称以 USDT 结束。币种是否可交易须结合当时的成交量与上架状态另行判断。原始清单包含指数等特殊标的，没有用今日仍在交易的名单反筛历史。

- [universe.csv](universe.csv) 为原始标的和月份的唯一键。覆盖 499 个标的、4,574 个币月，4,540 份五分钟档案和 4,574 份资金费档案。文件路径为 `5m/SYMBOL-YYYY-MM.zip` 和 `fundingRate/SYMBOL-YYYY-MM.zip`。
- [catalog.csv](catalog.csv) 保存每个对象的官方相对路径、字节数以及 ETag。[manifest.csv](manifest.csv) 给出本地字节数、SHA-256 和核验状态。下载时逐个比对 S3 目录长度和单部分 ETag，并校验 ZIP 成员名与 CRC。本地 SHA-256 用于复算时识别数据变化。
- [no_bars.csv](no_bars.csv) 为有资金费档案却无 K 线月档的 34 个币月。另查 [日 K 线归档](https://data.binance.vision/?prefix=data/futures/um/daily/klines/)，均无对应五分钟日档。保留费率作为证据，不补价格。
- [later.csv](later.csv) 仅为 2025 年 7 月至 2026 年 11 月的资金费月档目录，按 [旧静态近似排除清单](exclusions.py) 过滤，单独供上级程序对照。此处不下载后续区间文件。代码同名会误排币种，不能视为精确资产分类。

## 质量检查

本次共核验 9,114 个 ZIP，读取 38,772,637 根五分钟 K 线和 620,260 条费率记录。无时间戳重号、错序、K 线网格偏移或 OHLC 约束错误。489 个代码有 K 线，其中 472 个至少出现一根正成交记录。339 个币月整月无成交。共 3,105,941 根 K 线缺少正成交，不能把这些条目视为能成交的报价。

MAVIA、AERGO、CTK、CVC 在 2025 年 3 月至 5 月间有四段月内缺口，共 561 根。官方五分钟日档也没有这些时间戳。另有 229 条费率所在时段无对应 K 线，34 个整月无 K 线档案的币月另有 2,667 条费率。费率时间相对整点最多偏移 20 毫秒，24 次相邻周期不同于当次周期字段。这些记录均按原样保留并单列。

[逐币月检查](quality.csv) 记录 UTC 毫秒时间、价格约束、成交量、重复与缺口、费率结算偏移等。[按月汇总](by_month.csv)、[全期统计](coverage.json)、[整月无成交](inactive.csv)、[跨月断点](calendar_breaks.csv) 和 [清单哈希](files.sha256) 用于核对覆盖。

- `no_volume` 统计基础数量、成交额或成交次数有一项为零的 K 线。即使有标价也不能据此假设能成交。`leading_absent` 和 `trailing_absent` 是月初或月末缺记录的条数，可能与上市或终止交易有关。`holes` 仅计同月实际首末行之间的网格缺口。对应逐日时间和归档哈希见 [缺口交叉检查](gaps.csv)。
- `funding_without_bar` 统计同时有两份月档时，费率所在五分钟段缺 K 线的情况。`funding_only` 则为同时期整个月没有 K 线档案时的费率记录数。`unusual_interval` 表示相邻结算整点间隔与本次档案中的周期值不一致，可能来自费率周期切换。费率保留原毫秒时间，不能在发布时间前使用。
- 这里只校验档案，不做填充、收益计算、标签构建、信号选择或样本期优化。K 线成交额不能替代历史盘口、撮合优先级或当时可下单规模。

## 复算步骤

在本目录的 PowerShell 中执行。默认本地核验不访问网络。需要检查已记录的内部缺口时，用 `gaps.py` 复查对应日档。若 `daily` 子目录已有所需文件，会复用本地版本。

```powershell
$py = 'C:\Users\li\.conda\envs\quant\python.exe'
& $py -B validate.py
& $py -B audit_files.py
```

需要从公开目录完全重建时，建议复制脚本至新的空目录，再依次运行下列命令。联网步骤会按最新公开目录写入清单，旧档若有修订须独立追踪。

```powershell
& $py -B fetch.py
& $py -B later.py
& $py -B crosscheck.py
& $py -B download.py --workers 12
& $py -B validate.py
& $py -B gaps.py
& $py -B audit_files.py
```
