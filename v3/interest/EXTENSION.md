# 四小时端点补充

[原始说明](README.md) 对应第一版 15,728 个目标合约日。该版仅对一小时历史不足的信号强制增加前一日，导致部分 UTC 日初候选的四小时变化系统性缺失。补充工作在本轮绩效筛选前独立执行，不改动既有原始归档、对齐表或算法。

源时点为 `t−1`，四小时基准为 `t−49`，两者相隔 48 根五分钟 K 线。对每个键取 `t−49` 所在 UTC 日，与原始目标日做差集。所得 778 个币日新增到 `raw4h`，覆盖 12,139 个候选。13 至 48 为相关 `t` 在当日的零起点编号，稍晚的候选同日即可计算四小时变化。12,139 个键均不属于 FIGHT。

## 核验结果

补丁覆盖的 12,139 行已全部用原始 CSV 文本独立核算，和 Decimal 的最大绝对误差为 6.66 × 10⁻¹⁶。5,601 行 test 补丁中的四个字段均已补齐。全部阶段合并后，四小时持仓量、头部账户比、头部仓位比、全体账户比分别剩余 409、673、419、482 个缺失值。这些记录不进行均值填补或向前回填。

## 补丁接口

完整补丁为 [extra4h.parquet](extra4h.parquet)，包含 `sym,t` 与四项 `oi_4h,top_acc_4h,top_pos_4h,all_acc_4h`。合并前校验一对一主键、全部补丁键位于原表且四字段原值均缺失。对四字段按键仅填补非空端点形成的值，保留其他字段与原有顺序。开发期 [extra4h_dev.parquet](extra4h_dev.parquet) 为其中的 init、train、valid 子集，单独用于冻结前训练。主检验使用全量补丁，避免训练期和复核期口径不同。

每列公式为 `x[t−1] / x[t−49] − 1`。严格匹配两端的 UTC 源时间，任一端点缺失或分母不大于零均保留缺失。即使全量归档已获得，个别时间戳不在标准五分钟网格或原始栏位为空也不会填补。

[新增清单](manifest4h.csv) · [新增逐日核验](extra4h_quality.csv) · [分阶段补足数](coverage4h.csv) · [独立哈希](extra4h.sha256) · [补足程序](extend4h.py) · [独立复查](verify_extra.py)

```python
import pandas as pd

keys = ["sym", "t"]
cols = ["oi_4h", "top_acc_4h", "top_pos_4h", "all_acc_4h"]
base = pd.read_parquet("aligned.parquet").set_index(keys, verify_integrity=True)
patch = pd.read_parquet("extra4h.parquet").set_index(keys, verify_integrity=True)
assert patch.index.isin(base.index).all()
assert base.loc[patch.index, cols].isna().all().all()
base.loc[patch.index, cols] = patch[cols]
updated = base.reset_index()
```

在 `quant` 环境进入本目录。已有文件可直接运行 `python -B verify_extra.py`，独立核读原始 CSV，使用 Decimal 检查每个新增端点和比值。重建补丁执行 `python -B extend4h.py`。若新增日档尚未缓存，将访问 Binance [公开 USDⓈ-M 每日指标档案](https://data.binance.vision/?prefix=data/futures/um/daily/metrics/)。
