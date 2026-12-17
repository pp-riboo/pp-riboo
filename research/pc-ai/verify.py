"""Before importing core92, verify known distribution files against the pinned release."""
import sys,json,hashlib
from pathlib import Path
root=Path(sys.argv[1])
d=json.loads((Path(__file__).parent/'checksums.json').read_bytes())
for path,digest in d['files'].items():
    p=root/Path(path).relative_to('Core')
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError(path)
print('Core files match',len(d['files']))
