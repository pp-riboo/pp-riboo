"""Convert the existing 17 Workshop geometry packages to the same mobile format.
No picture or photograph labels are accepted. An added subassembly is evaluated
as its component placements. All numbering for these kits is internal to the guide.
"""
from atlas84 import *
from build87 import RES
import json,hashlib,os
from collections import Counter
STOCK=RES/'Workshop'
F=P/'v88'
FILES=F/'atlas'
GUIDES=rd(STOCK/'kits.json')['items']
KITS={k['product_number']:k for k in GUIDES}
ROWS={s['id']:s for k in GUIDES for s in k['stages']}
def chunk(b):
    f=io.BytesIO(gzip.decompress(b))
    def n():return struct.unpack('<i',f.read(4))[0]
    def key():return f.read(n()).decode('ascii')
    assert f.read(4)==b'RBP1'
    parts=[];table={}
    for j in range(n()):
        size=n();end=size+f.tell()
        name=key();assert name.endswith('.dat')and len(name)<=32
        color=np.array(struct.unpack('<fff',f.read(12)))
        v,t=n(),n()
        xyz=np.frombuffer(f.read(4*v),'<f4').reshape(-1,3)*np.float32([1,-1,1])
        tri=np.frombuffer(f.read(t*4),'<i4').reshape(-1,3)
        assert v>0 and t>0 and f.tell()==end and tri.max()<len(xyz)and tri.min()>=0
        parts.append((name[:-4],color*255,xyz,tri))
    for j in range(n()):
        name=key();table[name]=[n()for _ in range(n())]
    assert not f.read(1)
    return parts,table
@lru_cache(2)
def library88(number):
    f=STOCK/(number+'.bytes')
    assert number in KITS and f.resolve()==f
    p,t=chunk(f.read_bytes())
    assert list(t)==[s['id']for s in KITS[number]['stages']]
    return p,t
@lru_cache(2)
def geometry88(key):
    assert key in ROWS
    parts,table=library88(key.split('-')[1])
    tags=table[key]
    names=[''];xyz=[];tris=[];own=[];colors=[[0,0,0]];off=0
    for j,t in enumerate(tags):
        name,c,v,idx=parts[abs(t)-1]
        names.append(name);colors.append(c);xyz.append(v);tris.append(idx+off);off+=len(v);own.append(np.full(len(idx),j+1,'i'))
    palette=np.clip(np.float32(colors),0,255);owner=np.concatenate(own)
    g=normalized29(np.concatenate(xyz),np.concatenate(tris),owner,palette[owner])
    g.palette=palette;g.count=len(tags);g.added=np.where(np.int32(tags)>0)[0]+1;g.design=names;g.name=key
    g.skip=np.zeros(len(g.added),bool)
    assert 0<g.count<=512 and len(g.added)>0 and len(g.t)<=600000 and g.x.size<=1060000
    return g
def map88(number):
    p,t=library88(number);initial={}
    book=[];origin=[]
    for key,tags in t.items():
        g=geometry88(key);s=ROWS[key]
        assert len(tags)==s['total'] and len(tags)==len(set(map(abs,tags)))
        assert len(g.added)==s['count'] or s['joined'],key
        ids=[]
        pos=0
        for j,ref in enumerate(tags):
            assert ref!=0 and 0<abs(ref)<=len(p)
            if ref>0:
                initial.setdefault(ref,(key,pos))
                ids.append(number+'-'+str(ref))
                pos+=1
        metadata=[initial.get(abs(ref),('',-1))for ref in tags]
        assert all(o==''or t[o][np.where(np.int32(t[o])>0)[0][i]]==abs(r)for (o,i),r in zip(metadata,tags))
        book.append(dict(stage=key,total=g.count,manual=0,slots=g.added.tolist(),ids=ids,parts=[g.design[j]for j in g.added],uncertain=g.skip.tolist()))
        origin.append(dict(key=key,source=[o[0]for o in metadata],offset=[o[1]for o in metadata],known=[True]*g.count))
    return book,origin
def catalog88():
    assert len(KITS)==17 and len(ROWS)==543
    allrows=[];origins=[];stats=Counter();digests={}
    for number in KITS:
        b,r=map88(number)
        allrows+=b;origins+=r;digests[number]=filehash(STOCK/(number+'.bytes'))
        print(number,len(b),sum(x['total']for x in b),sum(len(x['slots'])for x in b),sum(j==''for o in r for j in o['source']),flush=True)
    stats=dict(steps=len(ROWS),joined=sum(s['joined']for s in ROWS.values()),places=sum(row['total']for row in allrows),
       added=sum(len(row['slots'])for row in allrows),no_source=sum(step==''for row in origins for step in row['source']))
    json84(F/'products.json',dict(code=src('kit88','atlas84','geometry29'),digests=digests,steps=filehash(STOCK/'kits.json'),counts=stats,items=allrows))
    json84(F/'history.json',dict(records=origins))
    print(stats,flush=True)
def make88(key):
    assert key in ROWS
    g=geometry88(key);dest=FILES/(key+'.bytes')
    if not dest.exists():
        frames=[view84(g,ang)for ang in DIRECTIONS]
        assert len(frames)==146 and g.count==len(g.palette)-1
        data=b'RBA4'+struct.pack('<iii',len(frames),g.count,SIZE)+g.palette.astype('<f4').tobytes()
        for m,ix,z in frames:data+=m.astype('<f4').tobytes()+ix.tobytes()+z.tobytes()
        new84(dest,gzip.compress(data,5,mtime=0))
    raw=gzip.decompress(dest.read_bytes())
    assert len(raw)==16+(g.count+1)*12+(52+SIZE*SIZE*3)*len(DIRECTIONS)
    return dict(key=key,n=g.count,added=g.added.tolist(),vertices=len(g.x),triangles=len(g.t),views=len(DIRECTIONS),size=dest.stat().st_size,sha=filehash(dest))
def generate88(workers):
    init82();catalog88()
    start=time.perf_counter();summary=[]
    with ProcessPoolExecutor(workers,initializer=init82)as pool:
        for row in pool.map(make88,ROWS):
            summary.append(row)
            if len(summary)%30==0 or len(summary)==1:print('atlas',len(summary),row['key'],'elapsed',round(time.perf_counter()-start),flush=True)
    json84(F/'ready.json',dict(parts=filehash(F/'products.json'),history=filehash(F/'history.json'),rows=summary))
    print('atlas',len(summary),'bytes',sum(v['size']for v in summary),'views',sum(v['views']for v in summary))
if __name__=='__main__':
    if sys.argv[1]=='map':catalog88()
    else:generate88(int(sys.argv[1]))
