"""Single-leg clock study. Research runner reads only init/train and never fits thresholds."""
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import data
import ledger
from rules import Rule


# Same hot-pool gate as every other family, computed before any clock rule.
# Tuple fields are direction, holding horizons in hours, and hypothesis.
SPECS = (
    (-1, (1, 3), "大额负费结算后首根转弱，持有多头的收款者可能退出"),
    (-1, (1, 3), "负费结算时过去一小时仍相对走强，检验拥挤上涨结束后的回吐"),
    (-1, (4, 12), "普通结算后前高失守，检验高波动币在换仓后的弱势延续"),
    (-1, (4, 12), "结算后首十五分钟明显下跌，检验换仓后抛压延续"),
    (1, (1, 3), "大额负费结算后仍强势，检验空头回补带来的短时延续"),
    (1, (1, 3), "标准结算时刻前半小时，检验历史负费且已回撤币种的回补"),
    (-1, (8, 24), "UTC 换日时高位明显回撤，检验日线换仓后的退潮延续"),
    (-1, (8, 24), "UTC 16 时换仓窗口，检验日内强势币从高点脱离后的反转"),
)
OUT = Path(__file__).resolve().parent / "clock_research"


def grid():
    return [Rule("clock", i, h) for i, (_, horizons, _) in enumerate(SPECS) for h in horizons]


def select(x, rule):
    """A signal at bucket t is first known at UTC close (t+1)*5 minutes."""
    i = rule.spec
    if rule.family != "clock" or i not in range(len(SPECS)) or rule.hours not in SPECS[i][1]:
        raise ValueError(rule)
    close = x.t + 1
    # rate_age==0 uses an observed settlement at the beginning of this bar.
    # For scheduled anchors there is no assertion that a payment will occur.
    if i == 0:
        mask = (x.rate_age == 0) & (x.rate <= -.001) & (x.r1 < 0)
        score = -x.r1
    elif i == 1:
        mask = (x.rate_age == 0) & (x.rate <= -.001) & (x.rel12 > .02)
        score = x.rel12
    elif i == 2:
        mask = ((x.rate_age == 0) & (x.rate >= -.0005) & (x.draw < -.06)
                & (x.peak_age >= 12) & (x.rel48 < 0))
        score = -x.draw
    elif i == 3:
        mask = (x.rate_age == 2) & (x.r3 < -.02) & (x.rate >= -.001)
        score = -x.r3
    elif i == 4:
        mask = (x.rate_age == 0) & (x.rate <= -.001) & (x.rel12 > .02) & (x.r1 > 0)
        score = x.rel12
    elif i == 5:
        mask = (close % 96 == 90) & (x.rate <= -.001) & (x.draw < -.07)
        score = -x.rate
    elif i == 6:
        mask = ((close % data.DAY == 0) & (x.draw < -.10) & (x.peak_age >= 12)
                & (x.rate >= -.0005))
        score = -x.draw
    else:
        mask = ((close % data.DAY == 192) & (x.rate >= -.0005) & (x.rel288 > .08)
                & (x.draw < -.03) & (x.run > .25))
        score = x.rel288
    selected = x.loc[mask, ["sym", "t", "px", "depth", "amount", "vol288"]].copy()
    selected["side"] = SPECS[i][0]
    selected["priority"] = score.loc[mask].to_numpy()
    return selected.sort_values(["t", "priority", "sym"], ascending=[True, False, True]).reset_index(drop=True)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def discover():
    """Independent flat starts at the two half-year boundaries. No outcome-based grid edits."""
    OUT.mkdir(exist_ok=True)
    rules = grid()
    assert len({r.key for r in rules}) == len(rules) == 16
    specs = [dict(**r.record(), side=SPECS[r.spec][0], hypothesis=SPECS[r.spec][2]) for r in rules]
    record = dict(rules=specs, source=digest(Path(__file__)),
                  windows=["init", "train"], ledger=digest(Path(ledger.__file__)),
                  events={k:digest(data.DATA/k/"events.parquet") for k in ("init", "train")})
    manifest = json.dumps(record, ensure_ascii=False, indent=2)
    frozen = OUT / "grid.json"
    if frozen.is_file():
        if frozen.read_text(encoding="utf-8") != manifest:
            raise ValueError("Clock discovery inputs or grid changed")
    else:
        frozen.write_text(manifest, encoding="utf-8")
    rows, weekly = [], []
    cols = ("sym t px depth amount vol288 rate rate_age r1 r3 rel12 rel48 rel288 draw peak_age run "
            "span24 span4 hour_amt").split()
    for tag in ("init", "train"):
        lo, hi = data.WINDOWS[tag]
        assert hi <= data.tick("2025-07-01")
        x = pd.read_parquet(data.DATA/tag/"events.parquet", columns=cols)
        assert x.t.between(lo,hi-1).all() and not x.sym.eq(data.CASE).any()
        assert (x.span24 >= .20).all() and (x.span4 >= .05).all()
        assert (x.hour_amt >= 1e6).all() and (x.run >= .15).all()
        for rule in rules:
            cmd = select(x, rule)
            orders, skips = ledger.plan(cmd, (lo,hi), rule.h)
            for shock in (False, True):
                z, curve, missed = ledger.replay(tag, orders, rule.h, shock=shock)
                info = ledger.describe(z, curve, missed)
                meta = dict(tag=tag, **rule.record(), shock=shock)
                rows.append(dict(**meta, signals=len(cmd), planned=len(orders),
                                 skipped=sum(skips.values()), **info))
                for j, gain in enumerate(ledger.weeks(ledger.daily(curve))):
                    weekly.append(dict(**meta, week=j, first_day=str(data.date(lo+j*7*data.DAY).date()),
                                       change=float(gain)))
            print(tag, rule.key, len(orders), flush=True)
        del x
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"by_period.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weekly).to_csv(OUT/"weekly.csv", index=False, encoding="utf-8-sig")
    scores = []
    for rule in rules:
        chunk = frame[frame.key == rule.key]
        normal = chunk[~chunk.shock].set_index("tag")
        stress = chunk[chunk.shock].set_index("tag")
        positive = (normal.ret > 0).all() and (stress.ret > 0).all()
        rows_ok = (normal.n >= 40).all() and (normal.coins >= 15).all()
        scores.append(dict(key=rule.key, init=normal.at["init","ret"], train=normal.at["train","ret"],
                           init_stress=stress.at["init","ret"], train_stress=stress.at["train","ret"],
                           net=normal.ret.sum(), stress=stress.ret.sum(),
                           no_credit=normal.no_credit.sum(), btc_net=normal.btc_net.sum(),
                           trades=int(normal.n.sum()), min_week_score=normal.score.min(),
                           both_robust=bool(positive and rows_ok)))
    ranking = pd.DataFrame(scores).sort_values(["both_robust","min_week_score","key"],
                                               ascending=[False,False,True])
    ranking.to_csv(OUT/"discovery.csv",index=False,encoding="utf-8-sig")
    print(ranking.round(5).to_string(index=False))


if __name__ == "__main__":
    discover()
