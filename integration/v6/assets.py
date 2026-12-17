"""Restore only the archived Team Core members verified by the release manifest."""
from pathlib import Path
import hashlib,json,sys,urllib.request,zipfile,tempfile,shutil
ROOT=Path(__file__).resolve().parent
URL='https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/Riboo-Team-v1.zip'
ARCHIVE='2b7c6c1c41418b49468bf0044174e6e534a59b1bedd81ebc3797899b158aff4b'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
sys.path.insert(0,str(ROOT))
from rebuild import build
def ensure(root,archive=None):
    restore(root,archive)
    build(root)
    for name,expected in json.loads((root/'models.json').read_text()).items():
        if sha(root/name)!=expected:raise ValueError('graph mismatch: '+name)
def restore(root,archive=None):
    manifest=json.loads((root/'files.json').read_text())
    need=[]
    for name,digest in manifest.items():
        path=root/name
        if root.resolve() not in path.resolve().parents:raise ValueError('Unsafe path')
        if path.exists():
            if sha(path)!=digest:raise ValueError('Changed file: '+name)
        elif name.startswith('Core/'):need.append(name)
        else:raise ValueError('Missing file: '+name)
    if not need:return
    with tempfile.TemporaryDirectory() as temp:
        if archive is None:
            archive=Path(temp)/'Core.zip'
            with urllib.request.urlopen(URL,timeout=90) as source,archive.open('xb') as target:
                shutil.copyfileobj(source,target)
        if sha(archive)!=ARCHIVE:raise ValueError('Release digest mismatch')
        with zipfile.ZipFile(archive) as z:
            for name in need:
                path=root/name
                data=z.read(name)
                if hashlib.sha256(data).hexdigest()!=manifest[name]:raise ValueError('Member mismatch: '+name)
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as f:f.write(data)
if __name__=='__main__':
    ensure(ROOT,Path(sys.argv[1]) if len(sys.argv)>1 else None)
    print('V6 verified')
