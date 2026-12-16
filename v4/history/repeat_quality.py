"""Replay all 42 months from scratch in a temporary child directory, compare inputs and output hashes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import quality


def main():
    root=quality.ROOT.resolve()
    with TemporaryDirectory(prefix='repeat_',dir=root) as name:
        other=Path(name).resolve()
        assert other.parent==root and other.name.startswith('repeat_')
        for s in ['universe.csv','catalog.csv','manifest.csv']:
            (other/s).write_bytes((root/s).read_bytes())
        quality.ROOT=other
        try:
            quality.run(wait=False,resume=False)
        finally:
            quality.ROOT=root
        for s in ['quality.csv','coverage.json']:
            source=sha256((root/s).read_bytes()).hexdigest()
            computed=sha256((other/s).read_bytes()).hexdigest()
            assert computed==source,(s,source,computed)
            print('Identical full rebuild',s,source)


if __name__=='__main__':
    main()
