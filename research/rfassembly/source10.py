"""Research-only, geometry before RGB. Read public MobileBrick data inside this project, no user inputs."""
from pathlib import Path
from functools import lru_cache
import numpy as np, cv2, re, os, json, hashlib, zlib
from collections import Counter
from sources09 import A,R,P,sha09,read09,save09
T=P/'v10'
PLAN=read09(A/'protocol10.json')
IDX=R/'alignment_v19/source/mobilebrick-index.json'
assert sha09(IDX)==PLAN['index_sha']
INDEX=read09(IDX)
ROWS={r['name']:r for r in INDEX['rows']}
SEQ={f.name:f for v in ('alignment_v19','alignment_v20') for f in (R/v/'public/mobilebrick/train').glob('*') if f.is_dir()}
assert len(SEQ)==135 and all(re.fullmatch(r'\d{4}(_\d{4}){0,2}',n)for n in SEQ)
def role(n):
    x=set(n.split('_'));a=set(PLAN['audit_ids']);b=set(PLAN['dev_ids'])
    return 'audit' if x<=a else 'dev' if x<=b else 'train' if not x&(a|b) else 'unused'
def groups(split):
    return [n for n in sorted(SEQ) if role(n)==split]
def edges(split):
    for name in groups(split):
        x=name.split('_')
        for k in x:
            s='_'.join(z for z in x if z!=k)
            if s in SEQ:
                assert role(s)==split
                yield (s,name,k)
def valid(data,r):
    return len(data)==r['size'] and (zlib.crc32(data)&0xffffffff)==r['crc']
def existing(n,s):
    assert s.startswith(('image/','mesh/','pose/','mask/','intrinsic/')) and '..' not in s
    raw=(SEQ[n]/s).read_bytes()
    assert valid(raw,ROWS[f'train/{n}/{s}'])
    return raw
@lru_cache(maxsize=14)
def scan(n):
    raw=existing(n,'mesh/gt_mesh.ply')
    j=raw.index(b'end_header\n')+11;s=raw[:j].decode()
    assert 'binary_little_endian' in s and 'property double x' in s and 'property uchar red' in s
    nv=int(s.split('element vertex ')[1].splitlines()[0])
    nf=int(s.split('element face ')[1].splitlines()[0])
    v=np.frombuffer(raw,[('xyz','<f8',3),('c','u1',3)],nv,offset=j)
    f=np.frombuffer(raw,[('cnt','u1'),('index','<u4',3)],nf,offset=j+nv*27)
    assert (f['cnt']==3).all() and f['index'].max()<nv
    x=np.ascontiguousarray(v['xyz']*1000);c=v['c'].astype('f')/255
    assert np.isfinite(x).all() and np.abs(x).max()<10000
    return x,np.ascontiguousarray(f['index'],dtype='i'),c
def frozen_file(p,o):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert read09(p)==o
    else:save09(p,o)
def seq_stems(n):
    return sorted(p.stem for p in (SEQ[n]/'image').glob('*.jpg'))
def samples(lines,k):
    assert len(lines)>=k
    return [lines[i] for i in np.linspace(0,len(lines)-1,k).round().astype(int)]
def want():
    allnew={}
    for n in groups('audit'):
        rem=sorted(Path(k).stem for k in ROWS if k.startswith('train/'+n+'/image/') and Path(k).stem not in seq_stems(n))
        allnew[n]=samples(rem,8)
    assert sum(map(len,allnew.values()))==200
    return allnew
if __name__=='__main__':
    print({k:[len(groups(k)),len(list(edges(k)))] for k in ['train','dev','audit']})
    print('new frames',sum(map(len,want().values())))
