"""Build stripped training and development plates. No test annotations are made here."""
from views24 import *
from pathlib import Path
import sys
CARD24=A/'protocol24.json'
RECIPE24=read09(CARD24)
CUT24=RECIPE24['min_visible']
SHORT24=RECIPE24['min_box_side']
EDGE24=RECIPE24['width']
MAP24=S24/'atlas'
SEED24=RECIPE24['seed']
INPUT24=S24/'inputs.json'
def codes24(stems):
    return {f:sha09(A/(f+'.py'))for f in stems.split()}
def anchors24():
    target=want()
    available={n:sorted(Path(k).stem for k in ROWS if k.startswith('train/'+n+'/image/') and Path(k).stem not in set(seq_stems(n)+target[n]))for n in groups('audit')if paths24(n)}
    selected={n:samples(s,min(len(s),7)if '_'in n else 12)for n,s in available.items()}
    rows={z:{n:seq_stems(n)for n in groups(z)if paths24(n)}for z in ('train','dev')}
    rows['audit']=selected
    families={z:sorted({k for n in a for k in n.split('_')})for z,a in rows.items()}
    for z,a in rows.items():
        for n,items in a.items():
            assert role(n)==z and len(set(items))==len(items)>0
            for k in items:assert re.fullmatch('[0-9]+',k)
        for j in rows:
            if j!=z:assert set(families[z]).isdisjoint(families[j])
    return dict(recipe=sha09(CARD24),index=sha09(IDX),paths={k:sha09(T/(k+'-matches.json'))for k in rows},names=rows,atomic=families,
        source=codes24('source10 camera10 grid24 annotate24 more24 develop24 views24 faces24 surface24 atlas24'),
        counts={k:sum(map(len,x.values()))for k,x in rows.items()})
@lru_cache(1)
def manifest24():
    d=read09(INPUT24)
    assert d==anchors24()
    return d
def write24(path,raw):
    assert path.resolve()==path and path.is_relative_to(S24)and not path.is_symlink()
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with path.open('xb')as f:f.write(raw)
    h=hashlib.sha256(raw).hexdigest()
    assert sha09(path)==h
    return h
def image24(path,im):
    ok,data=cv2.imencode('.png',im,[cv2.IMWRITE_PNG_COMPRESSION,1])
    assert ok
    return write24(path,data.tobytes())
def eligible24(r):
    return r['confidence']=='geometry'and r['usable']in ('geometry','mask_only')
def ids24(y,rows,level='strong',visible=CUT24,side=SHORT24):
    cnt=np.bincount(y.ravel(),minlength=1+len(rows))
    assert len(cnt)==1+len(rows)
    good=[]
    for q in rows:
        i=q['index']
        if cnt[i]<visible:continue
        if level=='strong'and q['usable']!='geometry' or level=='supervise'and not eligible24(q):continue
        x0,y0,w,h=cv2.boundingRect((y==i).astype('u1'))
        if min(w,h)<side:continue
        good.append(dict(i=i,box=[x0,y0,x0+w,y0+h],area=int(cnt[i]),shape=q['design']if q['usable']=='geometry'else None))
    return good
def record24(g,k,z,view=None):
    name=g.n
    if view is None:
        assert z in ('train','dev')
        view=frame24(g,k,EDGE24)
    f=MAP24/z/name
    images={}
    if z!='audit':
        images['rgb']=image24(f/(k+'-rgb.png'),view.im[:,:,::-1])
    images['id']=image24(f/(k+'-id.png'),view.mask)
    images['fg']=image24(f/(k+'-fg.png'),view.full.astype('u1')*255)
    annotation=ids24(view.mask,g.rows,'supervise')
    return dict(key=k,frame=hashlib.sha256(view.im.tobytes()).hexdigest(),files=images,labels=annotation,calibration_iou=round(float(view.agreement),6),
           assigned_fraction=round(float((view.mask>0).sum()/max(1,view.full.sum())),5),parts_visible=sum(i['shape']is not None for i in annotation))
def store_group24(z,n,items,make_geo=linked24,newview=None):
    path=MAP24/z/n/'case.json'
    if not path.is_file():
        g=make_geo(n)
        assert g.matched and len(g.rows)>=1
        records=[]
        for k in items:
            im=None if newview is None else newview(g,k)
            records.append(record24(g,k,z,im))
        frozen_file(path,dict(inputs=sha09(INPUT24),section=z,group=n,matched=g.matched,rows=g.rows,views=records,ref=sha09(SEQ[n]/'mesh/gt_mesh.ply')))
    data=read09(path)
    assert data['inputs']==sha09(INPUT24) and data['section']==z and data['group']==n and [x['key']for x in data['views']]==items
    for x in data['views']:
        for field,digest in x['files'].items():assert sha09(path.parent/(x['key']+'-'+field+'.png'))==digest
    return data
def build_set24(split,make_geo=linked24,newview=None):
    start=perf_counter()
    names=manifest24()['names'][split]
    info={};details=Counter();features=Counter()
    allviews=[];raw=set()
    for i,(n,items)in enumerate(names.items(),1):
        group=store_group24(split,n,items,make_geo,newview)
        if '_'not in n:details.update(q['usable']for q in group['rows'])
        info[n]=sha09(MAP24/split/n/'case.json')
        for q in group['views']:
            allviews.append(q)
            assert q['frame']not in raw
            raw.add(q['frame']);features.update(a['shape']for a in q['labels']if a['shape']is not None)
        if i%5==0 or i==len(names):
            print(split,i,len(allviews),sum(features.values()),'shape views,',round(perf_counter()-start,1),'s',flush=True)
    assert len(raw)==manifest24()['counts'][split]
    for k in ['train','dev']:
        if k!=split and (MAP24/(k+'.json')).exists():assert raw.isdisjoint(read09(MAP24/(k+'.json'))['hashes'])
    def interval(key):return np.quantile([x[key]for x in allviews],[0,.1,.5,.9,1]).round(5).tolist()
    shapes=[a for q in allviews for a in q['labels']if a['shape']]
    report=dict(inputs=sha09(INPUT24),groups=info,hashes=sorted(raw),components=dict(details),instances=sum(len(q['labels'])for q in allviews),
                shape_count=sum(features.values()),observed_shapes=dict(features),empty=sum(not q['labels']for q in allviews),
                small=sum(a['area']<RECIPE24['small_pixels']for a in shapes),calibration=interval('calibration_iou'),coverage=interval('assigned_fraction'))
    frozen_file(MAP24/(split+'.json'),report)
    print(split,details,report['instances'],report['shape_count'],len(features),'families',report['small'],'small',report['calibration'],report['coverage'])
@lru_cache(3)
def full24(z):
    q=read09(MAP24/(z+'.json'))
    assert q['inputs']==sha09(INPUT24)
    out={}
    for name,h in q['groups'].items():
        p=MAP24/z/name/'case.json'
        assert sha09(p)==h
        out[name]=read09(p)
    return out
def read24(z,n,q,field):
    path=MAP24/z/n/(q['key']+'-'+field+'.png')
    assert sha09(path)==q['files'][field]
    a=cv2.imdecode(np.frombuffer(path.read_bytes(),'u1'),cv2.IMREAD_UNCHANGED)
    assert a.shape[:2]==(EDGE24*3//4,EDGE24)
    if field=='rgb':a=a[:,:,::-1].copy()
    return a
if __name__=='__main__':
    cv2.setNumThreads(1)
    if 'plan'in sys.argv:
        frozen_file(INPUT24,anchors24());print(manifest24()['counts'])
    if 'make'in sys.argv:
        for z in ('train','dev'):build_set24(z)
