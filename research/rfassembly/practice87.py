"""Choose clear instructional illustrations. These are not benchmark or calibration data."""
from release86 import *
from bench84 import build84 as generate,raster_scene84,zone84
from render39 import jpg37,lighting37,optics32
from concurrent.futures import ProcessPoolExecutor
import math
PR=P/'v87/practice'
PHOTOS=['truck-14','truck-11','truck-40','helicopter-10','car-08','comet-04','car-15','truck-10']
def image87(q):
    ok,data=cv2.imencode('.png',q[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,6])
    assert ok
    return data.tobytes()
def repair87(g,p,slot,rng,seed):
    angle=rng.uniform(1.8,5.8)*(-1 if seed%2 else 1)
    r=p[:9].reshape(3,3)@camera84(angle,rng.uniform(-3.,3.))
    f=2*p[11]/p[12];t=np.float32([*(p[9:11]/p[11]),1/p[12]])
    t[:2]+=np.float32(rng.uniform(-.017,.017,2))
    frame=raster_scene84(g,r,t,f)
    y=optics32(g,frame,seed) if seed%2 else lighting37(g,r,t,None,frame.face,seed)
    return jpg37(y,94),frame.ids==slot
def example87(key):
    if (PR/key/'doc.json').exists():return rd(PR/key/'doc.json')
    assert zone84(key)!='hold'
    g=shape84(key)
    rng=np.random.default_rng(871671+stages84().index(key))
    v=model86()
    best=-1.;target=None;tested=0
    for j in range(150):
        q=generate(g,rng,1 if j%4==1 else 4)
        if q is None:continue
        a,b=q['images'];n=int(q['occurrence']);slot=int(q['slot']);area=(q['ids']==slot).sum()
        if j<60 and area<450:continue
        if j<42 and q['degrees'][1]<6:continue
        if j<80 and abs(q['degrees'][2])>17:continue
        tested+=1
        alarm=v.look(key,b)
        if alarm.status!='REVIEW' or alarm.focus!=n or iou84(alarm.id==slot,q['ids']==slot)<.78:continue
        err=float(alarm.q[n,28])
        if err<.932:continue
        original=v.look(key,a)
        if original.status!='QUIET' or iou84(original.id==slot,q['ids']==slot)<.68:continue
        if np.max(original.q[:,28])>.224:continue
        for h in range(5):
            seed=int(rng.integers(11,2**29))
            y,mask=repair87(g,q['p'],slot,rng,seed)
            solved=v.look(key,y,prior=n)
            if solved.status!='CLEARED' or iou84(solved.id==slot,mask)<.71:continue
            center=np.linalg.norm(alarm.q[n,1:3]-192)
            score=.8*err-.3*np.max(solved.q[:,28])-.2*np.max(original.q[:,28])+.24*min(1,area/1700)-.0009*center
            if score>best:
                best=score
                target=(j,n,slot,a,b,y,alarm,original,solved,err,int(area))
            break
        if best>.77:break
    if target is None:return dict(key=key,count=tested,illustration=False)
    j,n,slot,a,b,y,alarm,original,solved,err,area=target
    for k,p in enumerate((a,b,y)):new84(PR/key/(str(k)+'.bytes'),image87(p))
    doc=dict(key=key,illustration=True,candidate=j,examined=tested,index=n,slot=slot,part=g.design[slot],removed_pixels=area,score=err,
        roles=['intact','removed','restored with a new camera'],local=[original.status,alarm.status,solved.status],
        logical=['synthetic illustrated example','outcome computed, not assumed','excluded from evaluation'],
        frames=[filehash(PR/key/(str(j)+'.bytes'))for j in range(3)])
    json84(PR/key/'doc.json',doc)
    return doc
def examples():
    init82();check86();model86()
    json84(PR/'plan.json',dict(code=src('practice87'),keys=PHOTOS,lock=filehash(LOCK),
      rule='Use only new renders after final lock. Deliberately choose legible positive and intact controls with successful camera alignment. Exclude from all accuracy estimates. Do not distribute original photos, names or labels to the detector.'))
    with ProcessPoolExecutor(3,initializer=init82)as pool:
        summary=[]
        for item in pool.map(example87,PHOTOS):
            print(item['key'],item['illustration'],item.get('part'),item.get('removed_pixels'),item.get('examined',item.get('count')))
            summary.append(item)
    json84(PR/'examples.json',dict(samples=summary))
if __name__=='__main__':examples()
