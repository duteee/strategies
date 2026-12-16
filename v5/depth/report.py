"""Produce independent public-data QA, including before/after freshness counts."""
from pathlib import Path
import json
import sys
from time import monotonic,sleep

import numpy as np
import pandas as pd

from sources import ROOT, EVENTS, safe_write, digest
from verify import verify


def seal():
    targets=[EVENTS,EVENTS.with_name("days.csv")]
    names=["final_sample.json","final_selection.csv","manifest.csv","publisher.csv","probe.csv",
           "first_dates.csv","quality.csv","clocks.parquet","features.parquet","fields.json",
           "coverage.csv","audit.json","freshness.csv","flags_by_month.csv","supply.csv",
           "flat_examples.csv","summary.md","README.md"]
    targets.extend(ROOT/name for name in names)
    targets.extend(sorted(ROOT.glob("*.py")))
    checks=[digest(p)+" "+p.relative_to(ROOT.parent).as_posix() for p in targets]
    safe_write(ROOT/"audit.sha256",("\n".join(checks)+"\n").encode("utf-8"))


def report():
    evidence=verify()
    m=pd.read_csv(ROOT/"manifest.csv",keep_default_na=False)
    q=pd.read_csv(ROOT/"quality.csv")
    c=pd.read_parquet(ROOT/"clocks.parquet")
    cover=pd.read_csv(ROOT/"coverage.csv").groupby(["year","case"])[
        ["rows","raw","stale","no_prior","now","chg5","chg15"]].sum().reset_index()
    assert (cover["raw"]-cover.stale-cover.no_prior==cover.now).all()
    assert cover["rows"].sum()==evidence["rows"]
    assert cover.now.sum()==evidence["ok"]
    assert cover.chg5.sum()==evidence["with5"]
    assert cover.chg15.sum()==evidence["with15"]
    cover.to_csv(ROOT/"freshness.csv",index=False)
    group=m.groupby(["purpose","origin","status"],as_index=False).agg(days=("sym","size"),
                                                      symbols=("sym","nunique"),bytes=("bytes","sum"))
    group.to_csv(ROOT/"supply.csv",index=False)
    examples=q.loc[q.timestamps.ge(2000)&q[["distinct_bid1","distinct_ask1","distinct_bid5","distinct_ask5"]].min(axis=1).le(10)]
    examples.to_csv(ROOT/"flat_examples.csv",index=False)
    assert len(examples)>0
    dtime=pd.to_datetime(c.decision_ms-300000,unit="ms")
    groups=[]
    for suffix,minutes in [("",0),("5",5),("15",15)]:
        flag=c["flag"+suffix]
        label=flag.fillna(0).astype("int16")
        row=pd.DataFrame(dict(month=dtime.dt.strftime("%Y-%m"),case=c.sym.eq("FIGHTUSDT"),
             minutes=minutes,raw=flag.notna(),ok=flag.eq(0).fillna(False),stale=label.between(1,15),
             no_prior=label.eq(16),flat_bid1=(label&1)>0,flat_ask1=(label&2)>0,
             flat_bid5=(label&4)>0,flat_ask5=(label&8)>0))
        g=row.groupby(["month","case","minutes"]).sum()
        g["rows"]=row.groupby(["month","case","minutes"]).size()
        groups.append(g.reset_index())
    stats=pd.concat(groups,ignore_index=True)
    stats.to_csv(ROOT/"flags_by_month.csv",index=False)
    evidence["archives_bytes"]=int(m.bytes.sum())
    evidence["raw_flat_example_days"]=len(examples)
    evidence["eligible_event_days"]=int(((m.status=="ok")&(m.purpose=="event")).sum())
    evidence["case_event_days"]=int(((m.sym=="FIGHTUSDT")&(m.purpose=="event")).sum())
    good=q.loc[q.status=="ok"]
    evidence["median_snapshot_gap_seconds"]=float(good.median_gap_s.median())
    evidence["valid_before_clock"]=int(good.valid.sum())
    evidence["structural_crosses"]=int(good.crossed.sum())
    evidence["unsupported_history"]=int(cover.loc[cover.year<2023,"rows"].sum())
    supported=cover.loc[cover.year>=2023,"rows"].sum()
    front=evidence["screen"]
    text=["# 盘口覆盖与质量核验","",
          f"最终 {evidence['rows']:,} 行中，{evidence['ok']:,} 行有合格主快照，"
          f"{evidence['complete']:,} 行有完整的 13 项特征。2021 和 2022 年共 "
          f"{evidence['unsupported_history']:,} 行没有官方盘口历史。2023 年起的 {supported:,} 行中，"
          f"主快照覆盖率为 {evidence['ok']/supported:.2%}，其中包含另列的 FIGHT 案例。","",
          "## 按开盘所属 UTC 年统计","",
          "| 年度 | 事件 | 时效检查前 | 无变化 | 历史不足 | 合格 | 五分钟变化 | 十五分钟变化 |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in cover.itertuples():
        name="FIGHT 案例" if r.case else str(r.year)
        text.append(f"| {name} | {r.rows:,} | {r.raw:,} | {r.stale:,} | {r.no_prior:,} | {r.now:,} | {r.chg5:,} | {r.chg15:,} |")
    text.extend(["","## 时效影响","",
           "所有比例均以该列结构合格且时间龄处于 60 至 120 秒内的候选为分母。无变化指至少一个档位在此前 120 秒没有不同值，历史不足指窗口内没有更早的合格观测。","",
           "| 比较点 | 检查前 | 无变化 | 历史不足 | 剔除比例 | 通过 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for suffix,name in [("","主快照"),("5","五分钟前"),("15","十五分钟前")]:
        z=evidence["screen"+suffix]
        text.append(f"| {name} | {z['available']:,} | {z['stale']:,} | {z['no_history']:,} | "
                    f"{1-z['ok']/z['available']:.3%} | {z['ok']:,} |")
    interval=evidence["age_s"]
    text.extend(["",f"合格主快照的最小、中位及最大年龄分别为 {interval[0]:g}、{interval[1]:g}、"
               f"{interval[2]:g} 秒。各成功日档快照间隔中位数的中位数为 {evidence['median_snapshot_gap_seconds']:g} 秒。","",
               f"原始数据中有 {len(examples):,} 个币日记录至少 2,000 个时点，且至少一个档位的名义量只有不超过 10 种值。"
               "这项整日统计只用于帮助检查来源质量，筛选各时点时不使用。见 [逐月台账](flags_by_month.csv) 和 [疑似静止样例](flat_examples.csv)。","",
               "## 来源与独立复核","",
               f"全部 {len(m):,} 个币日查询中，重用 V3 的 {evidence['files'].get('v3',0):,} 份，"
               f"V5 新增 {evidence['files'].get('v5',0):,} 份，其余 {evidence['files'].get('index',0):,} 份已由对象目录验证无档。"
               f"成功档案共 {int(m.bytes.sum()):,} 字节，发布方摘要抽查 {evidence['verified_publisher']:,} 份均相符。"
               "详见 [来源统计](supply.csv) 和 [主清单](manifest.csv)。","",
               f"使用独立 CSV 解析和时间逻辑抽查 {evidence['raw_checks']:,} 个事件，覆盖 {evidence['raw_files']:,} 个实际档案，"
               f"核验 {evidence['verified_clock_values']:,} 个有效时刻及相应字段，包括全部 FIGHT 案例。"
               f"与 V3 重叠 {evidence['overlap_v3']:,} 行，其中时效复查前有快照 {evidence['overlap_v3_raw']:,} 行，"
               f"时效复查后有快照 {evidence['overlap_v3_present']:,} 行。可比的时间和数值均吻合。","",
               "本核验检查盘口特征的可追溯性和时间边界，不评价策略收益或显著性。"])
    safe_write(ROOT/"summary.md",("\n".join(text)+"\n").encode("utf-8"))
    safe_write(ROOT/"audit.json",json.dumps(evidence,indent=2,allow_nan=False).encode("utf-8"))
    seal()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    if "--follow" in sys.argv:
        until=monotonic()+3600
        while not all((ROOT/k).is_file() for k in ["coverage.csv","publisher.csv","first_dates.csv"]):
            if monotonic()>until:
                raise TimeoutError("Archive or timing diagnostics still pending")
            sleep(4.)
    report()
