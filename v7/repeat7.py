"""Recalculate each task in a new directory using the original frozen inputs and compare every output."""
from rules7 import *
from run7 import accounts,decide,links
from train7 import train
import tempfile

def redo(task):
    for path in links()+[SETUP]: verify(path)
    with tempfile.TemporaryDirectory(prefix="verify7_",dir=ROOT) as scratch:
        f=Path(scratch).resolve()
        assert f.parent==ROOT.resolve() and f.name.startswith("verify7_")
        if task in ("history","recent"):
            train(task,f)
            ref=FIT
            paths=[p for k,spec in FOLDS.items() if spec[0]==task for p in files(ref/k)]
        elif task=="account":
            verify(VALID)
            verify(TESTED)
            ref=OUT
            for tag in TAGS:
                accounts(tag,f,workers=3)
            decide(f)
            accounts("case",f,workers=1)
            paths=files(ref)
        else:
            raise ValueError(task)
        keys=sorted(p.relative_to(ref) for p in paths)
        assert keys and keys==sorted(p.relative_to(f) for p in files(f))
        diff=[str(n) for n in keys if digest(f/n)!=digest(ref/n)]
        stats=dict(task=task,count=len(keys),same=len(keys)-len(diff),different=diff,method=digest(SETUP))
        (ROOT/f"replica_{task}.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
        print(stats,flush=True)
        assert not diff
if __name__=="__main__":
    for task in sys.argv[1:]:
        redo(task)
