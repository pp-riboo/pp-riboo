"""Reassemble verified TorchScript graphs with the original safetensors bytes."""
import hashlib,json,zipfile,os,tempfile
from pathlib import Path

def build(root):
    with zipfile.ZipFile(root/'graphs.zip') as archive:
        models=json.loads(archive.read('graph.json'))
        if set(models)!={'camera','field','detector'}:raise ValueError('unexpected modules')
        for name,items in models.items():
            target=root/(name+'.ts')
            if target.exists():continue
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                file=Path(tmp)/'model'
                with zipfile.ZipFile(file,'w') as z:
                    for key,(digest,(src,off,size)) in items.items():
                        if src is None:data=archive.read(off)
                        else:
                            if src not in ('camera.safetensors','surface.safetensors','riboo-v81.safetensors'):
                                raise ValueError('weight')
                            with (root/'Core/weights'/src).open('rb') as f:
                                f.seek(off)
                                data=f.read(size)
                        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('inconsistent weights')
                        z.writestr(zipfile.ZipInfo(key),data)
                os.replace(file,target)
