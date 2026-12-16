"""Fixed strategies. Positive scores are long orders, negative scores are short orders."""
from base7 import *
LABELS={"Hot":"过热再突破空","HotClock":"过热空避费","Stall":"冲高回落空","Roll":"破位空",
        "FadeBase":"衰竭空无溢价","Fade":"衰竭空","FadeClock":"衰竭空避费","Drift":"结算前过热空",
        "CrossS":"跨结算空","WaitS":"结算后等候空","After":"结算后确认空","Start":"启动多",
        "StartClock":"启动多避费","Squeeze":"负费异动多","Recover":"降温回弹多","CrossL":"跨结算多",
        "WaitL":"结算后等候多","Both":"共用仓位双向"}
PAIR=[("HotClock","Hot"),("FadeClock","Fade"),("StartClock","Start"),("WaitS","CrossS"),
      ("CrossL","WaitL"),("Fade","FadeBase"),("Both","StartClock")]
GATED={"HotClock","StartClock","FadeClock","Both"}
DEFER={"WaitS","WaitL"}
SIX={"Stall","CrossS","WaitS","After","CrossL","WaitL"}
GROUP=[{"Hot","HotClock"},{"Fade","FadeClock","FadeBase"},{"Start","StartClock"},{"CrossS","CrossL","WaitS","WaitL"}]
FROZEN=ROOT/"model.sha256"
TESTED=ROOT/"evaluation.sha256"
SETUP=ROOT/"method.sha256"
VALID=ROOT/"validation.sha256"

def horizon(k):
    return 12*(6 if k in SIX else 48 if k=="Drift" else 24)

def assign(p,left):
    cal=(p.t<left)&p.sym.ne(CASE)
    assert not p[p.t<left].sym.eq(CASE).any()
    ignite,reject,roll,cool,pre,post=(p["stage_"+str(i)].eq(1) for i in range(6))
    large=p.run.ge(.50)
    steady=p["last"].ge(-.0005)
    eligible=reject|roll|cool|(large&ignite)
    thresholds={}
    def model(k,side,mask,rank):
        q=rank[cal&mask]
        assert len(q)>=25 and np.isfinite(q).all()
        cut=max(0.,float(q.quantile(.90)))
        thresholds[k]=dict(pool=len(q),cut=cut)
        p[k]=np.where(mask&rank.gt(cut),side*rank,0.)
    p["Hot"]=np.where(large&steady&ignite,-p.run,0.)
    p["HotClock"]=p.Hot
    model("Stall",-1,reject,p.S6)
    model("Roll",-1,roll,p.Sscore)
    model("FadeBase",-1,eligible,p.Sbase)
    model("Fade",-1,eligible,p.S24)
    p["FadeClock"]=p.Fade
    p["Drift"]=np.where(pre&large&steady,-p.run,0.)
    pay=pre&p.pred.le(-.0005)
    p["CrossS"]=np.where(pay,p.pred,0.)
    p["WaitS"]=p.CrossS
    model("After",-1,post,p.S6)
    model("Start",1,ignite,p.Lscore)
    p["StartClock"]=p.Start
    p["Squeeze"]=np.where((ignite|reject)&p["last"].le(-.001),-p["last"],0.)
    p["Recover"]=np.where(cool&p.run.ge(.35)&steady,p.run,0.)
    p["CrossL"]=-p.CrossS
    p["WaitL"]=p.CrossL
    p["Both"]=np.where(p.Start.gt(-p.Fade),p.Start,np.where(p.Start.lt(-p.Fade),p.Fade,0.))
    assert np.isfinite(p[list(LABELS)]).all().all()
    return thresholds

def scores(tag):
    ref="test" if tag in ("early","qlib","case") else tag
    x=pd.concat([pd.read_parquet(FIT/key/"scores.parquet") for key,row in FOLDS.items() if row[3]==ref],
                ignore_index=True)
    left,right=WINS[tag]
    f=x[x.sym.eq(CASE).eq(tag=="case")&x.t.between(left,right-1)].reset_index(drop=True)
    assert f.t.is_monotonic_increasing and not f.duplicated(SYMT).any()
    return f
