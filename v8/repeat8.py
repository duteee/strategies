"""Rebuild in disposable directories and compare every training, signal, ledger and test result."""
from base8 import *
from tempfile import TemporaryDirectory
def runagain(task):
    require(SPEC,PRED)
    with TemporaryDirectory(dir=HOME,prefix="check8_") as temporary:
        f=Path(temporary)
        assert f.parent==HOME and f.name.startswith("check8_")
        if task=="models":
            from fit8 import train
            ref=MODEL
            for s in ("history","recent"): train(s,f)
        elif task=="accounts":
            require(LOCK,DONE)
            from run8 import run,decide
            ref=RESULT
            for n in TAGS: run(n,f)
            decide(f)
        else: raise ValueError(task)
        keys=sorted(p.relative_to(ref) for p in files(ref))
        assert keys and keys==sorted(p.relative_to(f) for p in files(f))
        different=[str(k) for k in keys if digest(f/k)!=digest(ref/k)]
        out=dict(task=task,count=len(keys),identical=len(keys)-len(different),different=different,method=digest(SPEC),predictions=digest(PRED))
        print(out,flush=True)
        (HOME/f"{task}.json").write_text(json.dumps(out,indent=2))
        assert not different
if __name__=="__main__":
    for task in sys.argv[1:]:
        runagain(task)
