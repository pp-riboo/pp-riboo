"""Convert one bounded MPD section or one historical manifest record to pose CAD."""
import argparse,json,sys,zipfile,re
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace as NS
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from surface import Importer,safe_name

class Library(Importer):
    def __init__(self,path):
        self.z=zipfile.ZipFile(path)
        self.files={s.lower():s for s in self.z.namelist()}
        self.palette={}
        for c,v in re.findall(r'CODE\s+(\d+)\s+VALUE\s+#([0-9a-fA-F]{6})',self.z.read(self.files['ldraw/ldconfig.ldr']).decode('utf8')):
            self.palette[int(c)]=list(bytes.fromhex(v))
        self.palette[47]=[214,226,236]
    def lines(self,name):
        for root in ('ldraw/parts/','ldraw/p/'):
            k=self.files.get(root+safe_name(name))
            if k:return self.z.read(k).decode('utf8',errors='replace').splitlines()
        raise ValueError('missing library dependency: '+name)
    @lru_cache(160)
    def raw(self,name):
        self.parts=[]
        self.walk(name,np.eye(4),'16','ref',[])
        part,=self.parts
        return (np.float32(part['vertices']).reshape(-1,3)*np.float32([2500,-2500,2500]),
                np.int32(part['triangles']).reshape(-1,3)[::2].copy())

def parse(text,block=0,stage=1):
    sections={}
    if not any(s.startswith('0 FILE ') for s in text.splitlines()):text='0 FILE root.ldr\n'+text
    current=None
    for s in text.splitlines():
        if s.startswith('0 FILE '):
            current=safe_name(s[7:].strip())
            if current in sections:raise ValueError('duplicate section')
            sections[current]=[]
        elif current is not None:sections[current].append(s)
    rows=[];added=[]
    def visit(k,T,M,col,chain,st=None):
        if k in chain or len(chain)>12:raise ValueError('recursive MPD')
        step=1
        for line in sections[k]:
            a=line.split(maxsplit=14)
            if not a:continue
            if a[:2] in (['0','STEP'],['0','ROTSTEP']):
                step+=1
                if st is None and step>stage:break
                continue
            if a[0]=='0':
                if len(a)>1 and a[1] in ('!TEXMAP','!DATA','BUFEXCHG','!COLOUR','!LDCAD','!LPUB'):raise ValueError('unsupported MPD feature')
                continue
            if a[0]!='1' or len(a)!=15:raise ValueError('requires placed parts')
            key=safe_name(a[-1]);v=np.float64(a[2:14])
            m=M@v[3:].reshape(3,3);t=M@v[:3]+T;c=col if a[1]=='16' else int(a[1])
            if not np.isfinite(t).all() or not np.allclose(m@m.T,np.eye(3),atol=.003):raise ValueError('non-rigid')
            top=step if st is None else st
            if key in sections and key.endswith(('.ldr','.mpd')):visit(key,t,m,c,chain+[k],top)
            elif key.endswith('.dat') and key not in sections and c not in (16,24):
                rows.append(dict(design=key,color=c,rot=m.reshape(-1).round(6).tolist(),center=t.round(4).tolist()))
                if len(rows)>254:raise ValueError('too many parts')
                if top==stage:added.append(len(rows))
            else:raise ValueError('unresolved part or color')
    visit(list(sections)[block],np.zeros(3),np.eye(3),16,[])
    if not added:raise ValueError('empty stage')
    return dict(parts=rows,added=added)

def build(lib,row):
    pts=[];tri=[];owners=[];palette=[[0,0,0]];n=0
    for i,p in enumerate(row['parts'],1):
        x,t=lib.raw(p['design'])
        if len(t)==0:raise ValueError('empty part')
        pts.append(x@np.float32(p['rot']).reshape(3,3).T+np.float32(p['center']))
        tri.append(t+n);owners.extend([i]*len(t));n+=len(x)
        palette.append(lib.palette[p['color']])
        if len(owners)>=500000:raise ValueError('mesh exceeds limit')
    x=np.vstack(pts).astype('d');t=np.vstack(tri)
    center=(x.max(0)+x.min(0))*.5
    diameter=np.linalg.norm(np.ptp(x,axis=0))
    if not np.isfinite(diameter) or diameter<=0:raise ValueError('degenerate')
    x=((x-center)/diameter).astype('f')
    a,b,c=x[t].transpose(1,0,2)
    normals=np.cross(b-a,c-a)
    normals/=np.linalg.norm(normals,axis=1,keepdims=True).clip(min=1e-8)
    palette=np.float32(palette);owner=np.int32(owners)
    return NS(x=x,t=t,origin=center,diameter=diameter,owner=owner,color=palette[owner],norm=normals,palette=palette,added=np.int32(row['added']))

def selected(key):
    return next(r for r in json.loads((Path(__file__).parent/'.local/products.json').read_bytes()) if r['id']==key)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('library');p.add_argument('output',type=Path)
    s=p.add_mutually_exclusive_group(required=True)
    s.add_argument('--mpd',type=Path);s.add_argument('--id')
    p.add_argument('--stage',type=int,default=1);p.add_argument('--block',type=int,default=0)

    a=p.parse_args()
    row=selected(a.id) if a.id else parse(a.mpd.read_text(encoding='utf-8-sig'),a.block,a.stage)
    g=build(Library(a.library),row)
    with a.output.open('xb') as f:np.savez_compressed(f,**vars(g))
    a.output.with_suffix('.parts.json').write_text(json.dumps(row,indent=1))
    print('parts',len(row['parts']),'faces',len(g.t))
