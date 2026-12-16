"""All additional initializations are reported. No winner selection or gate update."""
from common import *
from panels import train_frame,aligned
from learners import fit_mask,fit_rows,predict_arm
from engine import run
from run_experiment import DESIGN, DEVELOP, EVALUATION
import deep

BASELINE=SEED
FOLDER=OUT/"diagnostics"/"seeds"


def run_all():
    assert digest(ROOT/"stability.md")== (ROOT/"stability.sha256").read_text().strip().lower()
    for lock in (DESIGN,DEVELOP,EVALUATION):
        verify(lock)
    train,_=fit_rows(train_frame(),"frozen")
    z=train.loc[fit_mask(train,"N")].copy()
    del train
    for num in range(BASELINE+1,BASELINE+5):
        deep.SEED=num
        dest=FOLDER/str(num)
        dest.mkdir(exist_ok=True,parents=True)
        cut=deep.fit(z,dest)
        (dest/"cut.txt").write_text(repr(cut))
    del z
    x=aligned("test")
    results=[]
    cols="n coins ret stress dd win longs".split()
    orig=pd.read_csv(OUT/"final.csv").set_index("key").loc["N"]
    cutoff=json.loads((MODELS/"frozen/deep.json").read_text())["N"]["cut"]
    results.append(dict(seed=BASELINE,cut=cutoff,**{k:orig[k] for k in cols}))
    for num in range(BASELINE+1,BASELINE+5):
        deep.SEED=num
        dest=FOLDER/str(num)
        cut=float((dest/"cut.txt").read_text())
        scores=x[["sym","t","px","depth","amount","vol288"]].copy()
        scores["N"],_=predict_arm(x,"N",dest,"test")
        scores["N_cut"]=cut
        rec,z,c=run("N",scores,"test",dest)
        results.append(dict(seed=num,cut=cut,**{k:rec[k] for k in cols}))
    df=pd.DataFrame(results)
    df.to_csv(FOLDER/"all.csv",index=False)
    print(df.to_string(index=False),flush=True)


if __name__=="__main__":
    run_all()
