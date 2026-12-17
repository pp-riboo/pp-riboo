"""Run the frozen observation and pose model against larger, uncolored surfaces.
Actual new photos, legacy photos, and derived occlusions have separate manifests.
"""
from grade30 import *
from reserve31 import FOLD31,RGB31,S31,SEAL31,PHONE31,reserve31,storage31,subset18,field18,lookup16,IM18
from library15 import readmesh15
from trial16 import COND16,make16
from pilot29 import guess29,sceneobs29,rules29,FROZEN29,checklock29
from observe28 import many28,latest28
STUDY31=S31/'plan.json'
SMALL31=S31/'geometry'
GUESS31=S31/'cameras'
RECORD31=dict(new=True,old=True,derived=['stripe','fork'],max_triangles=73000,
    old_focal=FOCAL29*1920./1440.,new_focal=FOCAL29,decision='Reuse saved v30 calibration and v29 full-image pose search, without changes. Supplied public surface, no color or calibration answers for prediction. This tests model match and alignment only, not physical assembly status.',
    validate='Seal all poses before downloading the numerical camera and silhouette files on 113 unseen photos. Compare v18 on the same 80 older photos plus its two derived occlusions. Distinct subject counts. Correct if <15 degrees and >=.75 silhouette IoU. Strict adds mean pixel error <8 at 384 square. No arrow or automatic approval.')
def design31():
    checklock29('audit')
    assert read09(FOLD31)==reserve31()and read09(RGB31)['input']==sha09(FOLD31)
    return dict(pipeline=sha09(FROZEN29),method=sha09(FIXED30),choice=read09(FIXED30)['selected'],
        prior=sha09(IM18/'test.json'),sources=sha09(RGB31),study=RECORD31,
        scripts=codes24('target31 reserve31 plan18 library15 trial16 pilot29 coarse29 optimize29 geometry29 dense28 observe28 grade30 predict30 ribbon30 fitline30'))
def memberships31(cohort):
    if cohort=='new':return read09(FOLD31)['shots']
    assert cohort=='old'
    return subset18()
def voxel31(v,t,cell):
    lo=v.min(0)
    indices=np.floor((v-lo)/cell).astype('i')
    assert 0<=indices.min()and indices.max()<1024
    packed=indices@np.int32([1,1024,1024*1024])
    code,groups=np.unique(packed,return_inverse=True)
    groups=groups.astype('i')
    assignment=groups[t]
    a,b,c=assignment.T
    keep=(a!=b)&(a!=c)&(b!=c)
    valid=assignment[keep]
    cnt=np.bincount(groups)
    coords=np.stack([np.bincount(groups,weights=v[:,j])/cnt for j in range(3)],1)
    return coords.astype('f'),valid
def mesh31(n):
    assert n in subset18()
    record=SMALL31/(n+'.json');data=record.with_suffix('.npz')
    if not record.exists():
        v,t=readmesh15(n)
        limits=np.float64([v.min(0),v.max(0)])
        center=limits.mean(0);diam=float(np.linalg.norm(limits[1]-limits[0]))
        hi=RECORD31['max_triangles']
        pts,faces=v,t;size=0.
        if len(t)>hi:
            size=diam/115.
            for _ in range(6):
                pts,faces=voxel31(v,t,size)
                if len(faces)<=hi:break
                size*=max(1.10,np.sqrt(len(faces)/hi)*1.04)
            assert 2500<len(faces)<=hi
            f=np.sort(faces.astype('int64'),axis=1)
            stride=len(pts)+1
            encoded=f@np.int64([1,stride,stride*stride])
            distinct=np.unique(encoded,return_index=True)[1]
            faces=faces[np.sort(distinct)]
        assert len(faces)>2000
        sig=save30(data,dict(vertices=pts,faces=faces,center=center,size=np.float64(diam)),S31)
        frozen_file(record,dict(input=sha09(STUDY31),signature=sig,original_faces=len(t),faces=len(faces),voxel_side=float(size),mm=diam))
    q=read09(record);assert q['input']==sha09(STUDY31)
    inline=load30(data,q['signature'])
    g=normalized29(inline['vertices'],inline['faces'])
    # Use original AABB and scale exactly; no test calibration or color is read.
    g.origin=inline['center'];g.diameter=float(inline['size'])
    g.x=np.ascontiguousarray((inline['vertices']-g.origin)/g.diameter,dtype='f')
    assert np.linalg.norm(g.x,axis=1).max()<.501
    return g
def picture31(n,k):
    x=lookup16('test',n,k,'image');f=storage31(x)
    assert sha09(f)==read09(RGB31)['hashes'][x['name']]
    rgb=cv2.imread(str(f),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert rgb.shape==(576,768,3)
    return rgb[:,:,::-1].copy()
def historical31():
    order=list(subset18())
    src=np.stack([field18(n,k,'image')for n in order for k in subset18()[n]])
    assert src.shape==(80,384,384,3)and len(COND16)==3
    batch=make16(src).reshape(3,16,5,384,384,3)
    assert np.array_equal(batch[0].reshape(src.shape),src)
    return {n:batch[:,j].reshape(15,384,384,3)for j,n in enumerate(order)}
def standalone31(g,pics,obs,focal=FOCAL29):
    initial=guess29(g,obs,focal)
    fine=partial30(g,pics,obs,initial,settings=dict(FINE30,focus=focal))
    for k,v in combine30(initial,fine).items():fine['score_'+k]=v
    route=read09(FIXED30)['selected']
    result={}
    for name,how in (('local','local'),('final',route)):
        a=choices30(initial,fine,how)
        for key in ['rot','t','score','display']:result[name+'_'+key]=getattr(a,key)
        assert np.allclose(np.linalg.det(a.rot),1.,atol=1.e-5)and np.isfinite(a.t).all()
    result.update(signals=fine['signals'],reference=initial['score'],box=obs['box'],focus=obs['focus'],stable=obs['stable'])
    return result
def solve31(groups):
    cv2.setNumThreads(1);torch.set_num_threads(2);seed25(SEED29)
    frozen_file(STUDY31,design31())
    start=perf_counter();model=None
    for cohort in groups:
        members=memberships31(cohort)
        if cohort=='old':historical=historical31()
        focal=RECORD31[cohort+'_focal']
        rec={}
        for i,(n,keys) in enumerate(members.items()):
            g=mesh31(n)
            raw=GUESS31/cohort/(n+'.npz');flag=raw.with_suffix('.json')
            if not flag.is_file():
                if model is None:model=latest28()
                pics=[picture31(n,k)for k in keys]if cohort=='new'else list(historical[n])
                obs=many28(model,pics)
                outcome=standalone31(g,pics,obs,focal)
                h=save30(raw,outcome,S31)
                frozen_file(flag,dict(origin=sha09(STUDY31),result=h,mesh=sha09(SMALL31/(n+'.json')),
                      frames=len(pics),hashes=[hashlib.sha256(p.tobytes()).hexdigest()for p in pics]))
            a=read09(flag)
            assert a['origin']==sha09(STUDY31)and a['result']==sha09(raw)and a['mesh']==sha09(SMALL31/(n+'.json'))
            assert a['frames']==len(keys)*(3 if cohort=='old'else 1)
            rec[n]=sha09(flag)
            print('estimated',cohort,i+1,'/',len(members),a['frames'],'frames,',len(g.t),'faces',int(perf_counter()-start),'s',flush=True)
        frozen_file(GUESS31/(cohort+'.json'),dict(origin=sha09(STUDY31),rows=rec))
    if all((GUESS31/(c+'.json')).exists()for c in ('new','old')):
        frozen_file(SEAL31,dict(original=sha09(STUDY31),results={c:sha09(GUESS31/(c+'.json'))for c in ('new','old')},trained_on_queries=False))
        print('sealed both image cohorts',flush=True)
def reading31(cohort,n):
    seal=read09(SEAL31);cfg=GUESS31/(cohort+'.json')
    assert seal['original']==sha09(STUDY31)and sha09(cfg)==seal['results'][cohort]
    flag=GUESS31/cohort/(n+'.json')
    assert sha09(flag)==read09(cfg)['rows'][n]
    return load30(flag.with_suffix('.npz'),read09(flag)['result'])
if __name__=='__main__':
    solve31(sys.argv[1:])
