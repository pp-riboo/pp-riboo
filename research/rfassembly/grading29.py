"""A second process with access to camera truth. Only evaluate saved poses, never return a camera to the predictor."""
from pilot29 import *
from auditview27 import true_pose27
from score27 import data27
def coordinate29(g,e,K):
    v=e[:3,:3];t=(g.origin-e[:3,3])@v/g.diameter
    p=g.x@v+t
    assert p[:,2].min()>.01
    f=p@K[:3,:3].T
    uv=(f[:,:2]/f[:,2:3])*(2./1920.)-np.float64([1.,.75])
    assert np.isfinite(uv).all()
    return NS(uv=uv,rot=v,t=t,points=p)
def camera_metrics29(q,g,R,T,target,fg,focal=FOCAL29):
    raw=g.x@R+T
    assert raw[:,2].min()>.0
    uv=raw[:,:2]*focal/raw[:,2:3]
    angle=float(np.rad2deg(np.arccos(np.clip((np.sum(q.rot*R)-1.)*.5,-1.,1.))))
    # Per-vertex error and centered, normalized scene units for 3D error.
    px=float(np.mean(np.linalg.norm(uv-q.uv,axis=1))*192.)
    dist=float(np.mean(np.linalg.norm(raw-q.points,axis=1)))
    shift=float(np.linalg.norm(q.t-T))
    area=int(target.sum())
    iou=float((fg&target).sum()/max(1,(target|fg).sum()))
    return dict(angle=round(angle,5),px=round(px,5),add=round(dist,6),delta=round(shift,5),area=area,iou=round(iou,6),
              tight=bool(px<4. and angle<10. and iou>=.85),
              valid=bool(angle<15. and iou>=.75),strict=bool(angle<15. and iou>=.75 and px<8.),
              flip=bool(iou>=.75 and angle>=90.))
def fresh_grade29(z,n,g):
    if z=='audit':
        assert (S29/'camera-forecasts.json').exists()
    info=full24(z)[n]
    for j,r in enumerate(info['views']):
        get=poses24 if z=='dev'else true_pose27
        e,K=get(n,r['key'])
        q=coordinate29(g,e,K)
        src=read24(z,n,r,'fg')>0
        fg=np.zeros((384,384),bool)
        fg[48:336]=(cv2.resize(src.astype('f'),(384,288),interpolation=cv2.INTER_AREA)>.5)
        yield q,fg
def angles29(g,matrix,trans,q,sil,cap=6):
    rr=matrix[:cap]
    dot=(rr*q.rot).sum((1,2))
    angle=np.rad2deg(np.arccos(((dot-1)*.5).clip(-1.,1.)))
    ok=0;hold=0
    for r,t in zip(rr[angle<15.],trans[:cap][angle<15.],strict=True):
        fg=raster29(g,r,t,384)>=0
        d=camera_metrics29(q,g,r,t,sil,fg)
        ok=max(ok,int(d['valid']));hold=max(hold,int(d['strict']))
        if hold:break
    return dict(at_least_one=ok,strict_top=hold,best_angle=round(float(angle.min()),5),pointed=int(angle[0]<15.))
def read_angles29(z,n,fn=initial_read29):
    g=world29(n)
    rec=fn(z,n)
    payload=defaultdict(list)
    for i,(q,sil)in enumerate(fresh_grade29(z,n,g)):
        for k,stem in [('wide','wide_'),('refined','')]:
            m=rec[stem+'rot'][i];t=rec[stem+'t'][i]
            a=raster29(g,m[0],t[0],384)>=0
            grade=camera_metrics29(q,g,m[0],t[0],sil,a)
            grade.update(angles29(g,m,t,q,sil,cap=len(m)))
            grade.update(group=n,view=i,indicator=round(float(rec[stem+'score'][i,0]),6))
            payload[k].append(grade)
    return payload
def stats29(arr):
    assert arr
    results=dict(n=len(arr))
    for k in ('valid','strict','tight','flip','pointed','at_least_one','strict_top'):
        if k in arr[0]:results[k]=sum(int(x[k])for x in arr)
    for k in ('iou','angle','px','delta','add','best_angle'):
        if k in arr[0]:
            vals=[a[k]for a in arr]
            results[k]=np.quantile(vals,[.1,.5,.9]).round(5).tolist()
    return results
def series29(col):
    rows=defaultdict(list)
    for k,v in col.items():
        for j,r in v.items():rows[j].extend(r)
    return {k:stats29(v)for k,v in rows.items()}
def report29(z):
    if z=='audit':
        s=read09(S29/'camera-forecasts.json')
        assert s['initial']==sha09(COARSE29/'audit.json')
    cfg=read09(COARSE29/(z+'.json'))
    records={};start=perf_counter()
    for n in roots29(z):
        case=read_angles29(z,n)
        records[n]=dict(case)
        print(z,n,len(case['wide']),'tight, valid, possible',[[sum(x[k]for x in case[how])for k in ('tight','valid','at_least_one')]for how in ('wide','refined')],int(perf_counter()-start),'s',flush=True)
    results=series29(records)
    print(results,flush=True)
    frozen_file(S29/(z+'-pose.json'),dict(input=sha09(COARSE29/(z+'.json')),records=records,metrics=results,script=codes24('grading29'),z=z,
        labels=sha09(MAP24/(z+'.json')),notice='Supplied 3D model. Rotation <15 degrees AND silhouette IoU>=.75; strict adds mean reprojection error below 8 pixels at 384. Not installation status. Best among hypotheses uses answers only as a diagnostic.'))
if __name__=='__main__':
    for z in sys.argv[1:]:
        assert z in ('dev','audit')
        report29(z)
