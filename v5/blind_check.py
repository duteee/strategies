"""Reload historical snapshots and score time prefixes with no labels, calibration rows or future decisions."""
from context import *
import temporal as nn5,fit_tree as ft
from dataset import META

def formula(p,k):
    v,d=p.v.values,p.d.values
    if k=="Direct":
        return None,p.q.values
    if k=="Mix":
        v,d=(v+p.nv.values)/2,(d+p.nd.values)/2
    if k=="Temporal":
        v,d=p.nv.values,p.nd.values
    if k=="Relative":
        v,d=p.rv.values,p.rd.values
    if k=="Large":
        return v,v*d*p.u.values
    if k=="Survive":
        return v,.20*v*d*p.s.values-.15*(v*d*(1-p.s.values)+(1-v*d)*p.b.values)
    if k=="Upside":
        return v,v*(d*(.20+.30*p.u.values)-(1-d)*(.20+.30*p.l.values))
    return v,v*(2*d-1)


def reload_score(folder,raw,seq,design):
    """Replay in batches which never cross a UTC date boundary, with the stored calibration cutoff."""
    x=raw[design["cols"]].to_numpy(dtype=np.float32)
    x=np.where(np.isfinite(x),x,np.load(folder/"fill.npy",allow_pickle=False))
    a,bn=[np.load(folder/(k+"_norm.npy"),allow_pickle=False) for k in ("seq","tab")]
    net=nn5.TwoHead(11,92)
    torch=nn5.torch
    net.load_state_dict(torch.load(folder/"temporal.pt",weights_only=True,map_location="cpu"))
    net.to(nn5.DEVICE).eval()
    models={k:(m["constant"] if "constant" in m else ft.lgb.Booster(model_file=str(folder/(k+".txt"))))
            for k,m in design["models"].items()}
    out=np.empty((len(raw),9),np.float64)
    netval=np.empty((len(raw),2),np.float32)
    times=raw.t.to_numpy()//DAY
    edges=np.r_[0,np.flatnonzero(np.diff(times))+1,len(times)]
    assert len(edges)>2 and raw.t.is_monotonic_increasing
    with torch.no_grad():
        for l,r in zip(edges[:-1],edges[1:]):
            for j,k in enumerate(ft.PRED[:9]):
                f=models[k]
                out[l:r,j]=f if isinstance(f,float) else f.predict(x[l:r],num_threads=1)
            logit=net(nn5.scale(seq[l:r],a),nn5.scale(x[l:r],bn))
            netval[l:r]=torch.sigmoid(logit).cpu().numpy()
    p=pd.DataFrame(out,columns=ft.PRED[:9])
    p[["nv","nd"]]=netval
    for k,c in design["thresholds"].items():
        v,rank=formula(p,k)
        use=np.isin(raw.stage,{"Early":[3,4],"Confirm":[0,1,2],"Probe":[3],"Press":[4]}.get(k,[0,1,2,3,4]))
        if v is not None:
            use&=v>=c["floor"]
        p[k]=np.where(use&(rank>c["cut"]),rank,0.)
    return p,len(edges)-1


def replay():
    check(HOME/"method.sha256")
    check(HOME/"predictions.sha256")
    nn5.fix_random()
    rows=[]
    keys=list(ft.LABELS)
    for src in ("history","recent"):
        x=pd.read_parquet(HOME/f"{src}_x.parquet")
        seq=np.load(HOME/f"{src}_seq.npy",allow_pickle=False,mmap_mode="r")
        for fold,(source_,left,right,tag) in ft.FOLDS.items():
            if source_!=src: continue
            folder=FIT/fold
            design=json.loads((folder/"design.json").read_text())
            ix=np.flatnonzero(x.t.between(tick(left),tick(right)-1))
            raw=x.iloc[ix].reset_index(drop=True)
            assert len(raw)==design["n_predict"] and len(raw.columns)==96
            p,days=reload_score(folder,raw,seq[ix],design)
            ref=pd.read_parquet(folder/"prediction.parquet")
            pd.testing.assert_frame_equal(raw[META],ref[META],check_exact=True)
            changes=((p[keys]>0)!=(ref[keys]>0)).sum()
            gaps=(p[ft.PRED]-ref[ft.PRED]).abs().max()
            rows.append(dict(fold=fold,source=src,events=len(p),active_days=days,case=int(raw.sym.eq(CASE).sum()),
              tree_max=float(gaps.iloc[:9].max()),cnn_max=float(gaps.iloc[9:].max()),decisions=len(p)*len(keys),
              selected=int((ref[keys]>0).sum().sum()),different=int(changes.sum()),**changes.to_dict()))
            print(fold,len(p),days,"max",gaps.max(),"selection changes",int(changes.sum()),flush=True)
    f=pd.DataFrame(rows)
    f.to_csv(HOME/"prefix_check.csv",index=False)
    assert f.tree_max.max()<1.e-10 and f.cnn_max.max()<1.e-5
    print(f[["events","active_days","case","decisions","selected","different"]].sum())

if __name__=="__main__":
    replay()
