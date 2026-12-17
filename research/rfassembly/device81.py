"""Inference shared by the Android preview and the offline self-check. No disk writes."""
from decision81 import *
from copy import copy,deepcopy
from target41 import render41
from view40 import VIEWS40
from focus81 import filtered,cap25,camera25,canvas28,many28,associate25,B as FOCUS
from metrics25 import sparse_iou25
from guide41 import Bad41
from map55 import expected55
from PIL import Image
import base64
BIND=V/'assembly'/'Bindings.json'
@lru_cache(1)
def catalog():
    b=rd(BIND)
    assert b['binding']==filehash(BIND.parent/'Reference.bytes')
    return {r['stage']:r for r in b['items']}
def boot():
    e=start();verified();lock81()
    which=rd(FOCUS/'lock.json')['choice']
    assert which==dict(score=which['score'],mode='screen',model='new')
    e.detect=copy(e.vision)
    # Only the localisation stream is updated. The camera path retains the frozen encoder.
    e.detect.net=deepcopy(e.vision.net)
    update(e.detect.net,rd(RF81/'choice.json')['choice'])
    e.detect.net.eval().requires_grad_(False)
    catalog()
    from advisory81 import ready
    e.bank=ready(e)
    return e
def pack_image(a):
    ok,b=cv2.imencode('.png',a,[cv2.IMWRITE_PNG_COMPRESSION,3]);assert ok
    return base64.b64encode(b).decode('ascii')
@lru_cache(22)
def guide_image(stage,slots,j):
    rgb,area=render41(stage,slots,j,size=328)
    return pack_image(rgb[:,:,::-1])if area>0 else ''
def outline(ids,n):
    m=np.uint8(ids==n)
    if m.sum()<24:return ''
    ring=cv2.dilate(m,np.ones((5,5),'u1'))>cv2.erode(m,np.ones((3,3),'u1'))
    c=np.zeros((*m.shape,4),'u1')
    c[m>0]=[40,145,255,84]
    c[ring]=[22,95,254,255]
    c[(cv2.dilate(ring.astype('u1'),None)>0)&~ring&(m==0)]=[255,255,255,245]
    return pack_image(c)
@torch.inference_mode()
def matches(model,rgb,meta,ids):
    original=canvas28(rgb)[0]
    field=many28(model,original[None])['combined'][0]
    proposals=filtered(camera25(model.net,[rgb],.35)[0],field,meta)
    labels=[];numbers=[]
    x,y=meta['offset'];a,b=meta['scale']
    for n in np.flatnonzero(np.bincount(ids.ravel())>=60):
        if not n:continue
        u,v,w,h=cv2.boundingRect(np.uint8(ids==n))
        if min(w,h)<3:continue
        labels.append(dict(box=[(u-x)/a,(v-y)/b,(u+w-x)/a,(v+h-y)/b]))
        numbers.append(int(n))
    iou=sparse_iou25(labels,proposals)
    idx,_=associate25(iou)
    return len(proposals),[numbers[j]for j in idx]
def pixels(body):
    if type(body)!=bytes or not 0<len(body)<=6_000_000:raise ValueError('length')
    with Image.open(io.BytesIO(body),formats=['PNG'])as x:
        w,h=x.size
        if min(w,h)<64 or max(w,h)>2048 or max(w,h)>6*min(w,h)or getattr(x,'n_frames',1)!=1:raise ValueError('dimensions')
        if x.getexif():raise ValueError('exif')
        value=np.asarray(x.convert('RGB')).copy()
    if value.astype('f').std((0,1)).max()<2.:raise ValueError('empty')
    return value
def classify(row,last,previous):
    if previous:
        tracked=row['tracked']
        if not tracked or tracked['uid']!=previous or not row['alignment']:return 'UNCERTAIN'
        if tracked['status']=='NOT_VISIBLE':return 'UNCERTAIN'
        if row['suggested']and row['suggested']!=previous:return 'CONFLICT'
        if tracked['status']=='SIGNAL':return 'PERSISTS'
        if row['alert']or row['status']!='NO_ALERT':return 'UNCERTAIN'
        return 'CLEARED'
    if row['suggested']:return 'REVIEW'
    if row['status']=='RETAKE'or row['estimated_support']<row['expected']:return 'LIMIT'if last else'ANGLE'
    return 'QUIET'
def analyze(e,raw,stage,mode='first',previous='',require_reference=False):
    if stage not in catalog()or mode not in ('first','angle','again'):raise ValueError('stage')
    entry=catalog()[stage];slots=entry['slots'];ids=entry['ids']
    if (mode=='again')!=(previous!='')or previous and previous not in ids:raise ValueError('position')
    rgb=pixels(raw);s0=time.monotonic()
    from advisory81 import process
    y=runone(e,rgb,stage,previous or None);s=y.s
    row=process(e,y,rgb,previous,require_reference)
    state=classify(row,mode=='angle',previous)
    # A surrogate shape cannot support a location-specific correction. This is a normal
    # capability limit, not corrupt image data. No unsupported identifier is emitted.
    if any(entry['uncertain']):
        if previous and entry['uncertain'][ids.index(previous)]:raise ValueError('unsupported prior')
        hit=row.get('suggested')
        if (hit and entry['uncertain'][ids.index(hit)]) or (not previous and state=='QUIET'):
            row=dict(row,suggested=None,basis='approximate',point=None,alert=True,
                     estimated_support=min(row['estimated_support'],len(ids)-sum(entry['uncertain'])))
            state='UNCERTAIN' if previous else 'LIMIT'
    # A conflicting result must never silently replace the original repair target.
    uid=previous or row['suggested']or''
    code=ids.index(uid)if uid else -1
    slot=slots[code]if code>=0 else 0
    overlay='';design='';matched=[];candidates=0
    if uid:
        if entry['uncertain'][code]:raise ValueError('proxy')
        design=entry['parts'][code]
    main=y.final['all'];loc=y.final['instances']
    reliable=bool(row['alignment'])
    if reliable:
        geom=expected55(model37(stage),s.pose)
        candidates,matched=matches(e.detect,rgb,s.meta,geom)
        if slot and state in ('REVIEW','PERSISTS','CLEARED'):
            u,v=s.meta['offset'];w,h=s.meta['dimensions']
            overlay=outline(geom[v:v+h,u:u+w],slot)
    # Avoid presenting unregistered regions or an object-free scene as evidence that an assembly is intact.
    if state in ('REVIEW','PERSISTS','CLEARED')and not overlay:state='UNCERTAIN'
    # For a second view center the suggested shot on the as-yet-unseen positions.
    needed=[n for n in slots if loc['area'][0,n]<24 or not 0<=loc['obstruction'][0,n]<=.45 or not 0<=loc['wrong'][0,n]<=.45]
    highlight=[slot]if slot else (needed or slots)
    if reliable:
        past=tuple(s.pose[x][0,0]for x in ('rot','t','focal'))
        angle=int(orient41(stage,highlight,past))
    else:angle=int(orient41(stage,highlight))
    guide=guide_image(stage,tuple(highlight),angle)
    if not guide:
        angle=int(orient41(stage,slots))
        guide=guide_image(stage,tuple(slots),angle)
    where=row['point']if state in ('REVIEW','PERSISTS')and row['point']else[-1.,-1.]
    if state=='QUIET'and (not matched or not reliable):state='LIMIT'if mode=='angle'else'ANGLE'
    if state=='CLEARED'and not matched:state='UNCERTAIN'
    # Do not keep any pixels, per-photo embeddings or telemetry between requests.
    return dict(version=81,stage=stage,mode=mode,state=state,part=uid,design=design,slot=slot,index=code,
         basis=row['basis'],support=int(row['estimated_support']),expected=len(ids),page=entry['manual'],
         proposals=candidates,matched=len(matched),near=sum(n in matched for n in slots),confidence=bool(reliable),
         which=[i for i,n in enumerate(slots)if n in matched and not entry['uncertain'][i]],
         x=float(where[0]),y=float(where[1]),guide=guide,overlay=overlay,yaw=int(VIEWS40[angle][0]),tilt=int(VIEWS40[angle][1]),
         automatic=False,bindings=rd(BIND)['binding'],ms=int(1000*(time.monotonic()-s0)))
def brief(q):
    return {k:q[k]for k in ['mode','stage','state','part','index','design','basis','matched','support','expected','ms']}|dict(guide=bool(q['guide']),overlay=bool(q['overlay']))
def next_angle81(y,stage):
    # Same unobserved-subset camera rule used in the handheld guide.
    g=model37(stage);s=y.s;loc=y.final['instances']
    slots=catalog()[stage]['slots']
    needed=[n for n in slots if loc['area'][0,n]<24 or not 0<=loc['obstruction'][0,n]<=.45 or not 0<=loc['wrong'][0,n]<=.45]
    prior=tuple(s.pose[x][0,0]for x in ('rot','t','focal'))if y.response['alignment']else None
    j=int(orient41(stage,needed or slots,prior))
    if not guide_image(stage,tuple(needed or slots),j):j=int(orient41(stage,slots))
    return j
def demo():
    e=boot();q=None
    for i,mode in enumerate(('first','angle','again')):
        b=(BIND.parent/('Demo%d.bytes'%i)).read_bytes()
        key=(q['part']if i==2 else '')
        if i==2 and not key:break
        q=analyze(e,b,'truck-14',mode,key)
        print(brief(q),flush=True)
if __name__=='__main__':demo()
