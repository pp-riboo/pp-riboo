"""Safe in-memory enumeration of small LDraw subassemblies. No downloaded file names are used as paths."""
from omrget10 import *
from source10 import frozen_file,read09,sha09,np
from bestie10 import LIB,inputs,safe_name,Importer
from functools import lru_cache
from collections import defaultdict
import zipfile
CAT=O/'segments.json'
@lru_cache(1)
def library():
    inputs()
    z=zipfile.ZipFile(LIB)
    names={n.lower():n for n in z.namelist()}
    palette={}
    for line in z.read(names['ldraw/ldconfig.ldr']).decode('utf8').splitlines():
        match=re.search(r'CODE\s+(\d+)\s+VALUE\s+#([0-9a-fA-F]{6})',line)
        if match:palette[match[1]]=[int(match[2][j:j+2],16)for j in (0,2,4)]
    return z,names,palette
def split_model(s):
    sections={};key=None
    for line in s.splitlines():
        if line.startswith('0 FILE '):
            key=safe_name(line[7:].strip())
            if key in sections:return {}
            sections[key]=[]
        elif key:sections[key].append(line)
    return sections
def parse_row(line):
    f=line.split(maxsplit=14)
    if len(f)!=15 or f[0]!='1':raise ValueError('section syntax')
    vec=np.float64(f[2:14])
    if not np.isfinite(vec).all()or abs(vec).max()>50000:raise ValueError('outside')
    return safe_name(f[14]),f[1],vec[:3],vec[3:].reshape(3,3)
def transform_ok(m):
    return np.abs(m@m.T-np.eye(3)).max()<.002 and abs(abs(np.linalg.det(m))-1)<.002
def key_part(p):
    return (p['design'],p['color'],*p['center'],*p['rot'])
def signature(rows):
    # Translation and ordering invariant fingerprint. Coordinates are LDraw units.
    z=np.stack([p['center']for p in rows]);z-=z.min(0)
    geom=sorted((p['design'],*np.round(pos,3).tolist(),*p['rot'])for p,pos in zip(rows,z))
    return hashlib.sha256(repr(geom).encode()).hexdigest()
def eligible(ix,row):
    code=row['set_num']
    if not re.fullmatch('[0-9]{3,7}-[0-9]{1,3}',code):return
    s=row['mpd_content']
    if not ('0 !LICENSE Redistributable under CCAL version 2.0'in s or '0 !LICENSE Licensed under CC BY 4.0'in s):return
    # Exclude submodel references, sticker geometry, texturing and articulated primitives from the simple path.
    _,names,palette=library()
    blocks=split_model(s)
    for n,(key,items)in enumerate(blocks.items()):
        if not key.endswith('.ldr'):continue
        stage=1;part=[];incoming=[];valid=True
        for line in [*items,'0 STEP']:
            line=line.strip()
            if not line:continue
            t=line.split()
            if t[:2]in (['0','STEP'],['0','ROTSTEP']):
                if valid and 4<=len(part)<=36 and 1<=len(incoming)<=4 and len(part)>len(incoming):
                    yield dict(id=f'c{ix:04}-{n:03}-{stage:03}',set=code,source=ix,block=n,stage=stage,part=part.copy(),
                        add=incoming.copy(),hash=signature(part))
                stage+=1;incoming=[]
                if len(part)>=36:break
                continue
            if t[0]=='0':
                if len(t)>1 and t[1]in ('!DATA','!TEXMAP','!LDCAD','!LPUB','BUFEXCHG'):break
                continue
            if t[0]!='1':break
            try:
                ref,col,v,m=parse_row(line)
                if not re.fullmatch(r'[0-9]{2,6}[abcde]?(?:p[0-9a-z]+)?[.]dat',ref)or ref in blocks:break
                if ('ldraw/parts/'+ref)not in names or col in ('16','24')or col not in palette:break
                if not transform_ok(m):break
                item=dict(design=ref,color=int(col),center=v.round(5).tolist(),rot=m.reshape(-1).round(6).tolist())
                if any(key_part(p)==key_part(item)for p in part):break
                part.append(item);incoming.append(len(part))
            except (ValueError,TypeError,KeyError,OverflowError):break
def make_inventory():
    data=[];c=Counter();allsets=0;names=[]
    for ix,r in every():
        allsets+=1
        try:
            subset=list(eligible(ix,r));data.extend(subset)
            if subset:names.append(r['set_num'])
        except ValueError:c['invalid']+=1
    print('all_rows',allsets,'eligible',len(data),len(names),'unique geometry',len(set(r['hash']for r in data)),
          'min sizes',Counter(len(r['add'])for r in data),c,flush=True)
    frozen_file(CAT,dict(source=EXPECTED,library=sha09(LIB),records=data,code=sha09(A/'omrscan10.py'),
        meaning='OMR FILE/STEP or ROTSTEP fragments. These are not automatically official booklet numbers. Exclude unresolved references and malformed, embedded or unsupported features.'))
if __name__=='__main__':make_inventory()
