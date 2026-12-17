"""Offline structural verification. Never deserialize external model checkpoints here."""
from pathlib import Path
import hashlib, json, sys, zipfile
ROOT=Path(__file__).resolve().parents[1]
def require(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    core=json.loads((ROOT/'research/pc-ai/checksums.json').read_bytes())['files']
    app=ROOT/'android'
    h=hashlib.sha256()
    for n in range(1,6):
        h.update((app/f'RIBOO-v101.{n:02d}.part').read_bytes())
    require(h.hexdigest()==(app/'SHA256.txt').read_text().split()[0],'APK hash')
    require('0.2.101-preview' in (ROOT/'unity/ProjectSettings/ProjectSettings.asset').read_text(),'Unity version')
    print('OK Android v101 and 5 APK parts')
    for row in (ROOT/'Demo_Materials/SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        expected,f=row.split('  ',1)
        require(digest(ROOT/f)==expected,'Submission file mismatch')
    print('OK report, slides, GitHub link and two videos')
    ai=ROOT/'kang-ai/lego-ai'
    cam=ai/'service/v5/camera-r3'
    cfg=json.loads((cam/'config.json').read_bytes())
    expected={f'{cat}-{n:02d}' for cat,count in [('truck',63),('helicopter',33)] for n in range(1,count+1)}
    require(set(cfg['stages'])==expected,'R3 stage list')
    for n,h in json.loads(Path(__file__).with_name('camera_inputs.json').read_bytes()).items():
        require(core['Core/'+n]==h,n)
    require(digest(cam/'config.json')==core['Core/config.json'],'camera config')
    for stage in sorted(expected):
        f=cam/'cad'/(stage+'.npz')
        require(digest(f)==core['Core/cad/'+f.name],stage)
        with zipfile.ZipFile(f) as data:
            require({'x.npy','t.npy','color.npy','owner.npy'}<=set(data.namelist()),stage)
    print('OK camera config, 63 truck and 33 helicopter CAD files')
    for f in [ai/'training/v5_binary/model5.py',ai/'service/v5/worker-r1/worker.py',cam/'photo.py',cam/'camera.py',ai.parent/'riboo-aws/inspections/jobs.py']:
        compile(f.read_bytes(),f.name,'exec')
    print('OK V5 service source checks')
    for name,h in json.loads(Path(__file__).with_name('weights96.json').read_bytes()).items():
        require(digest(ai/name)==h,'Weight mismatch: '+name)
    print('OK R3 and V5 hashes')
    pending=[]
    for p in [cam/'features.ts',ai/'results/v5_binary/b68a7128c2cb_m4/best.pt',ai/'training/v5_binary/split.json']:
        if not p.is_file() or not p.stat().st_size:pending.append(p.name)
    print('External files missing:',', '.join(pending) if pending else 'none detected')
    print('File check only. DINOv3 cache, checkpoint provenance, GPU services and end-to-end inference require a separate test.')
    if pending and '--require-local-files' in sys.argv:sys.exit(2)
if __name__=='__main__':run()
