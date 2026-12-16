"""Reconcile optional retry and primary retrieval logs before final integrity checks."""
from source import *
from align import logs
def resolve():
    plan=pd.read_csv(ROOT/'plan.csv')
    df=plan.merge(logs(),on='file',how='left',validate='one_to_one')
    active=df.loc[~df.status.isin(['ok','absent'])]
    if len(active):
        with (ROOT/"retries.csv").open("a",encoding="utf8",newline="") as log:
            w=csv.writer(log)
            for item in active.itertuples():
                v=fetch(item)
                w.writerow(v)
                print(v,flush=True)
        df=plan.merge(logs(),on='file',how='left',validate='one_to_one')
    print(df.groupby("src").status.value_counts(),flush=True)
    assert df.status.isin(["ok","absent"]).all()
    assert df[df.status.eq("ok")].sha256.str.fullmatch("[0-9a-f]{64}").all()
    df.to_csv(ROOT/'manifest.csv',index=False)
if __name__=='__main__':
    resolve()