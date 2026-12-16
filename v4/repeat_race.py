"""Rebuild both exploratory hypotheses in isolation. Exclude the path-dependent seal."""
from base import *
import race,replicate,tempfile

def check():
    race.experiment.check()
    src=race.R
    verify(src/"locked.sha256")
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="repeat_mn_") as path:
        folder=Path(path).resolve()
        assert folder.parent==ROOT.resolve() and folder.name.startswith("repeat_mn_")
        race.R=folder/src.relative_to(ROOT)
        race.R.mkdir(parents=True)
        try:
            race.train_all()
            race.run()
            expected=[f for f in src.rglob("*") if f.is_file() and f.name!="locked.sha256"]
            result=replicate.compare(expected,folder)
            assert result["n"]==result["bytes"]
        finally:
            race.R=src
    save=dict(replay=result,lock=digest(src/"locked.sha256"))
    (ROOT/"replica_race.json").write_text(json.dumps(save,indent=2),encoding="utf-8")

if __name__=="__main__":
    check()
