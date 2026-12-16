"""In isolated folders, refit each fold and replay frozen predictions, then compare raw files."""
from shared6 import *
import tempfile
from run6 import train,run_tag,case,decide

def compare(task):
    for path in (METHOD,PREDICT,VALID,AUDIT):
        verify(path)
    with tempfile.TemporaryDirectory(prefix="v6_replay_",dir=HERE) as scratch:
        dest=Path(scratch).resolve()
        assert dest.parent==HERE and dest.name.startswith("v6_replay_")
        if task=="fit":
            train(dest)
            ref=MODEL
        elif task=="account":
            for tag in TAGS:
                run_tag(tag,dest)
            decide(dest)
            case(dest)
            ref=STORE
        else:
            raise ValueError(task)
        names={p.relative_to(ref) for p in files(ref)}
        assert {p.relative_to(dest) for p in files(dest)}==names and names
        diff=[str(n) for n in sorted(names) if digest(dest/n)!=digest(ref/n)]
        stats={"files":len(names),"identical":len(names)-len(diff),"different":diff,
          "predictions":digest(PREDICT),"method":digest(METHOD)}
        (HERE/f"replica_{task}.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
        print(task,stats,flush=True)
        assert not diff,diff
if __name__=="__main__":
    compare(sys.argv[1])
