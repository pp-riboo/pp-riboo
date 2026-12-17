"""Keep whole foreground components and compare each plausible assembly against the manual by 3D projection."""
from fast69 import *
from signals69 import saved,maps
from find54 import frame54
from focus67 import roi67,open_data,canvas28,crop67
from types import SimpleNamespace as NS
PATH=D/'boxes'
CHOICES=dict(geometry=[1.,0.,0.],shared=[.72,.18,.10],balanced=[.54,.35,.11],detector=[.30,.57,.13])
def rules():
    return dict(code=src('signals69','fast69','candidates69','target67'),atlas=filehash(K/'locked.json'),
       weights=CHOICES,target=filehash(S/'target/check.json'),split='Every fourth block of eight mixed development photos. All seven positive modes. Independent of public review images.',
       decision='Whole connected foreground for object extent. A split frame cannot be made a negative for the cropping stage. Prefer full input when there is one large isolated subject. Do not use erased or synthetic pixels as evidence of an absent part.',
       selection='Choose highest count of box IoU >= 0.5 against subject, then highest mean IoU, earlier order in a tie. Pixel-only fallback is original frame. Competitor and weak alignment always require review.',automatic=False)
def eligible69(m,meta):
    a,b=meta['offset'];w,h=meta['dimensions']
    y,x=np.indices(m.shape[:2]);valid=(2*x+1>=a)&(2*x+1<a+w)&(2*y+1>=b)&(2*y+1<b+h)
    base=np.clip(.64*m[:,:,0]+.36*m[:,:,6],0,1)
    f=base*valid
    binary=np.uint8(f>=.54)
    n,ids,st,ct=cv2.connectedComponentsWithStats(binary,8)
    area=st[1:,4]
    if not len(area):return []
    slots=[i+1 for i in np.argsort(-area)if area[i]>=max(21,.023*area.max())]
    chosen=[];omitted=set()
    for i in slots[:7]:
        if i in omitted:continue
        x0,y0,u,v,_=st[i];dim=max(u,v)
        keep=(ids==i)
        for j in range(1,n):
            if i==j or j in slots or st[j,4]>area[i-1]*.22:continue
            px,py=ct[j]
            if x0-dim*.09<=px<=x0+u+dim*.09 and y0-dim*.09<=py<=y0+v+dim*.09:
                keep|=ids==j;omitted.add(j)
        x0,y0,ww,hh=cv2.boundingRect(keep.astype('u1'))
        x1=x0+ww;y1=y0+hh
        uv=(np.float64([x0,y0,x1,y1])*2-[a,b,a,b])/[w,h,w,h]
        uv=uv.clip(0,1)
        size=max((uv[2]-uv[0])*meta['width'],(uv[3]-uv[1])*meta['height'])
        if size<36:continue
        # A fixed margin keeps wheels, exhausts and other boundary details in the original RGB.
        pad=np.array([size/meta['width'],size/meta['height']]*2)*.105
        roi=(uv+pad*[-1,-1,1,1]).clip(0,1)
        p=m[:,:,5][keep]
        support=float(p.mean())
        near_edge=float(x0*2<=a+3 or y0*2<=b+3 or x1*2>=a+w-3 or y1*2>=b+h-3)
        overlap=ids[y0:y1,x0:x1]
        occ=float(np.count_nonzero((overlap!=0)&(overlap!=i))/max(1,ww*hh))
        chosen.append(NS(box=uv.tolist(),roi=roi.tolist(),mask=keep,other=(ids!=0)&~keep,signal=support,area=int(keep.sum()),
                     border=near_edge,fill=float(keep.sum()/(ww*hh)),clutter=occ,extent=size/max(meta['width'],meta['height'])))
    return chosen
def supported_crop(rgb,meta,r):
    a,b=meta['offset'];w,h=meta['dimensions'];H,W=rgb.shape[:2]
    other=cv2.resize(r.other.astype('u1'),(384,384),interpolation=cv2.INTER_NEAREST)[b:b+h,a:a+w]
    keep=cv2.resize(r.mask.astype('u1'),(384,384),interpolation=cv2.INTER_NEAREST)[b:b+h,a:a+w]
    keep=cv2.dilate(keep,np.ones((7,7),'u1'))
    drop=cv2.dilate(other,np.ones((9,9),'u1'))&(1-keep)
    base,roi=crop67(rgb,r.roi)
    if not drop.any():return base,base,roi
    mask,_=crop67(cv2.resize(drop,(W,H),interpolation=cv2.INTER_NEAREST),r.roi)
    # Isolate for ranking only. Pixel comparison always uses the original unpainted photograph.
    if not mask.any():return base,base,roi
    free=(keep|drop)==0
    if free.any():
        tone=np.median(cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)[free],axis=0)
    else:tone=np.median(base.reshape(-1,3),axis=0)
    cleaned=base.copy();cleaned[mask>0]=tone
    return base,cleaned,roi
def cases69(rgb,meta,m):
    candidates=eligible69(m.astype('f'),meta)
    group=[]
    for q in candidates[:5]:
        try:base,iso,roi=supported_crop(rgb,meta,q)
        except ValueError:continue
        crop=canvas28(iso)[0]
        props=dict(box=q.box,roi=roi,signal=q.signal,area=q.area,border=q.border,extent=q.extent,clutter=q.clutter)
        group.append(NS(crop=crop,record=props))
    return group
def compute69(e,groups):
    # Score competing objects on exactly the same scale, without a known construction stage.
    pairs=[v for group in groups for v in group if len(group)>1 or v.record['extent']<.55]
    for j in range(0,len(pairs),10):
        portion=pairs[j:j+10];rgb=np.stack([q.crop for q in portion]);obs=see37(rgb,e.vision)
        scores=query_coarse(rgb,obs,False)
        for q,s in zip(portion,scores,strict=True):
            q.record.update(geometry=float(s.max()),nearest=book37('build')[s.argmax()])
    return [[q.record for q in group]for group in groups]
def choose69(options,policy):
    if not options:return dict(status='NO_TARGET',roi=[0.,0.,1.,1.],box=None,idx=-1)
    weights=CHOICES[policy]
    scores=[]
    for a in options:
        value=a.get('geometry',.7)
        scores.append(weights[0]*value+weights[1]*a['signal']+weights[2]*(1.-a['border'])-.18*a['clutter'])
    inds=np.argsort(-np.asarray(scores),kind='stable');i=int(inds[0]);v=options[i]
    margin=float(scores[i]-scores[inds[1]]) if len(inds)>1 else 1.
    if len(options)==1 and v['extent']>=.55:state='KEEP'
    elif v.get('geometry',.0)<.43 or v['signal']<.14:state='UNCERTAIN'
    elif len(options)>1 and margin<.05:state='MULTIPLE'
    else:state='FOCUS'
    return dict(status=state,roi=v['roi']if state=='FOCUS'else[0.,0.,1.,1.],proposal=v['roi'],box=v['box'],idx=i,margin=margin)
def iou69(p,q):
    if p is None:return 0.
    x,y,r,t=p;u,v,w,h=q
    area=max(0,min(r,w)-max(x,u))*max(0,min(t,h)-max(y,v))
    return area/max(1e-8,(r-x)*(t-y)+(w-u)*(h-v)-area)
def dev():
    initialize37();save(PATH/'plan.json',rules());e=chosen47();t=time.perf_counter()
    samples=open_data('dev');layers=saved('dev')
    plans=[];refs=[];groups=[]
    for j,r in enumerate(samples):
        if (j//8)%4:continue
        canon,meta=canvas28(r[:,:,:3])
        groups.append(cases69(canon,meta,layers[f'd{j:04}']))
        x,y,w,h=cv2.boundingRect(np.uint8(r[:,:,3]==255));refs.append(np.float32([x,y,x+w,y+h])/384)
    outputs=compute69(e,groups);save(PATH/'dev-forecast.json',outputs)
    result={}
    for name in CHOICES:
        ious=[];confident=0;false=0
        for j,(options,target)in enumerate(zip(outputs,refs)):
            sel=choose69(options,name)
            if j%8==7:
                false+=int(sel['status']=='FOCUS');continue
            ious.append(iou69(sel['box'],target));confident+=int(sel['status']=='FOCUS')
        result[name]=dict(n=len(ious),count=int((np.array(ious)>=.5).sum()),mean=float(np.mean(ious)),focus=confident,absent_focus=false)
    winner=max(result,key=lambda k:(result[k]['count'],result[k]['mean']))
    save(PATH/'selection.json',dict(scores=result,winner=winner,plan=filehash(PATH/'plan.json')))
    print('dev',winner,result,round(time.perf_counter()-t),'s',flush=True)
def sample():
    initialize37();e=chosen47();policy=rd(PATH/'selection.json')['winner']
    sig=saved('public');keys=review_keys()
    groups=[cases69(frame54(rawpic(k)),read47(rawpic(k))[1],sig[k])for k in keys]
    choices=compute69(e,groups);jobs=[]
    results={};base=rd(S/'proposal/rank.json')
    for k,group,options in zip(keys,groups,choices):
        sel=choose69(options,policy)
        results[k]=dict(selection=sel,all=options)
        if sel['status']=='FOCUS':
            jobs.append((k,group[sel['idx']].crop))
    save(PATH/'review.json',results)
    print('auto',[(k,v['selection']['status'],v['selection']['idx']) for k,v in results.items()],flush=True)
    from score67 import batch67
    ranks={}
    for j in range(0,len(jobs),4):
        rows=jobs[j:j+4]
        out=batch67(e,[v for k,v in rows])
        for (k,_),p in zip(rows,out):
            ranks[k]=p
            print(k,base[k+'-orig']['rank'][0],p['rank'][0],p['accept'],flush=True)
    save(PATH/'search.json',ranks)
if __name__=='__main__':
    if 'dev'in sys.argv:dev()
    if 'replay'in sys.argv:sample()
