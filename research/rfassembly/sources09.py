"""Input policy for normal calibrated views. No asset files executed, no official test examples used for fitting."""
import json,hashlib,zipfile,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from collections import Counter
A=Path(__file__).resolve().parent
P=A/'private'
D9=P/'v09'
R=A.parent
def read09(p):return json.loads(p.read_text(encoding='utf8'))
def save09(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,allow_nan=False,ensure_ascii=True)
def sha09(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
plan9=read09(A/'protocol09.json')
arc=D9/'mad-sim.zip'
def source_dirs():
    with zipfile.ZipFile(arc) as z:
        dirs={p.split('/')[1] for p in z.namelist() if p.endswith('/transforms.json')}
    assert {n[2:] for n in dirs}==set(plan9['train']+plan9['dev']+plan9['test'])
    return {n[2:]:'MAD-Sim/'+n+'/' for n in dirs}
def permitted(cat):
    if cat in plan9['test']:assert (D9/'sealed.json').exists()
    else:assert cat in plan9['train']+plan9['dev']
def normal_views(cat):
    permitted(cat)
    path=D9/(cat+'-intact.npz')
    with np.load(path,allow_pickle=False) as a:
        return a['rgb'],a['sil'],a['pose'],float(a['fov'])
def decode(z,p,n=256):
    a=cv2.imdecode(np.frombuffer(z.read(p),np.uint8),cv2.IMREAD_COLOR)
    assert a.shape==(800,800,3)
    b=cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    m=np.uint8(b.min(-1)<248)
    return b,m
def cache(cat,src):
    permitted(cat)
    p=D9/(cat+'-intact.npz')
    if p.exists():
        normal_views(cat)
        return
    with zipfile.ZipFile(arc) as z:
        data=read09raw(z.read(src+'transforms.json'))
        rgb=[];mask=[];pose=[]
        for i,row in enumerate(data['frames']):
            key=row['file_path'].removeprefix('./')
            assert key.startswith('train/good/') and '..' not in key
            a,m=decode(z,src+key)
            rgb.append(a);mask.append(m);pose.append(row['transform_matrix'])
        assert len(rgb)==210 and np.isfinite(pose).all()
    with p.open('xb') as f:np.savez(f,rgb=rgb,sil=mask,pose=np.float32(pose),fov=data['camera_angle_x'])
    print(cat,len(rgb),round(float(np.mean(mask)),3),flush=True)
def read09raw(b):return json.loads(b)
def prepare(names):
    cv2.setNumThreads(1)
    assert read09(D9/'acquisition.json')['sha256']==sha09(arc)
    dirs=source_dirs()
    with ThreadPoolExecutor(3) as pool:list(pool.map(lambda c:cache(c,dirs[c]),names))
if __name__=='__main__':prepare(plan9['train']+plan9['dev'])
