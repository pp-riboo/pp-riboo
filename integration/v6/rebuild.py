"""Reassemble verified TorchScript graphs with the original safetensors bytes."""
import hashlib,json,zipfile,os,tempfile
from pathlib import Path

# Only upgrade the three known Linux containers produced by the previous builder.
LEGACY_LINUX = {
    "camera.ts": "b943ce8dc541a23def3ab02a8d09b50787756ad19f969f4a5d96062690e0f3e5",
    "detector.ts": "20e84061122907509c9825158f942965f0fe421771e6022c75cb02d7454ef6d4",
    "field.ts": "383d9dfd3e8ba457daaad2ccad0fa9c4a5d1a7bc2a81789e42513fa0b82afc62"
}

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def build(root):
    expected=json.loads((root/'models.json').read_text())
    with zipfile.ZipFile(root/'graphs.zip') as archive:
        models=json.loads(archive.read('graph.json'))
        if set(models)!={'camera','field','detector'}:raise ValueError('unexpected modules')
        for name,items in models.items():
            target=root/(name+'.ts')
            if target.is_symlink():raise ValueError('Unexpected symlink: '+target.name)
            if target.exists():
                current=sha256(target)
                if current==expected[target.name]:continue
                if current!=LEGACY_LINUX[target.name]:
                    raise ValueError('Unknown graph, preserved: '+target.name+' SHA256 '+current)
                print('Normalizing legacy Linux ZIP metadata:',target.name)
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
                        info=zipfile.ZipInfo(key)
                        info.create_system=0  # match the original cross-platform manifest
                        z.writestr(info,data)
                if sha256(file)!=expected[target.name]:
                    raise ValueError('Rebuilt graph did not match manifest: '+target.name)
                os.replace(file,target)
