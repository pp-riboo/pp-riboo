"""Sensor qualification on development subjects. All views are selected from RGB dimensions alone."""
from sampling25 import *
from scipy.optimize import linear_sum_assignment
THRESH25=[.20,.30,.35,.45,.55,.65,.75]
EXTRA_VIEWS25=[.57,.34]
IDENTIFY25=48
EVAL25=dict(confidence=THRESH25,views=VIEW21,extra=EXTRA_VIEWS25,budget=IDENTIFY25,small=350,
 controls='Only boxes entirely off a dilated assembly silhouette count as certain background errors on MobileBrick. Never count unknown surfaces as mistakes. RF mask F1 uses independent dense scenes.',
 decision='Development utility = 0.31 full assembly recall + 0.20 small recall + 0.18 OMR mask F1 + 0.10 real annotated MAD + 0.10 spread controls + 0.05 car + 0.06 geometry - 0.1 * min(1,off-subject proposals per image / 3). Max 48 proposals per image. No test optimization.')
def image_views25(rgb,center=True):
    h,w=rgb.shape[:2]
    frames,maps=view21(rgb)
    if center:
        for r in EXTRA_VIEWS25:
            s=min(h,w,int(round(w*r)))
            x=(w-s)//2;y=(h-s)//2
            p,org,scale=letter21(rgb[y:y+s,x:x+s])
            frames.append(p);maps.append(((x,y,x+s,y+s),org,scale))
    return frames,maps
@torch.inference_mode()
def camera25(net,images,threshold=.20,center=True):
    # Stable batched inference. Never feed foreground masks, labels or source IDs into the detector.
    views=[image_views25(im,center)for im in images]
    pred=iter(rf21.predictions(net,[v for f,m in views for v in f],threshold))
    results=[]
    for (frames,poses),rgb in zip(views,images,strict=True):
        picks=[next(pred)for _ in frames]
        p=deproject21(picks,poses,(rgb.shape[1],rgb.shape[0]))
        results.append(p)
    return results
def cap25(proposals,cut,which='center',budget=IDENTIFY25):
    lim={'base':5,'whole':1,'center':7}[which]
    return combine21(proposals[(proposals[:,4]>=cut)&(proposals[:,5]<lim)])[:budget]
def sparse_iou25(gold,boxes):
    a=np.float32([r['box']for r in gold]).reshape(-1,4)
    if not len(boxes)or not len(a):return np.empty((len(a),len(boxes)),dtype='f')
    return pair_iou(a,boxes[:,:4])
def associate25(iou):
    if not iou.size:return np.zeros(0,'i'),np.zeros(0,'i')
    assert np.isfinite(iou).all()
    left,right=linear_sum_assignment(-(min(iou.shape)+1.)*(iou>=.5)-iou)
    ok=iou[left,right]>=.5
    return left[ok],right[ok]
def empty25(sat,boxes):
    if not len(boxes):return 0
    h,w=sat.shape
    xy=boxes[:,:4]
    a,b,c,d=np.column_stack((np.floor(xy[:,:2]),np.ceil(xy[:,2:]))).clip(0,[w-1,h-1,w-1,h-1]).astype('i').T
    counts=sat[d,c]+sat[b,a]-sat[d,a]-sat[b,c]
    assert np.min(counts)>=0
    return int((counts==0).sum())
def sparse25(labels,picks,sat):
    pts=[q for q in labels if q['shape']is not None]
    area=np.int32([q['area'] for q in pts])
    iou=sparse_iou25(pts,picks)
    ix,iy=associate25(iou)
    little=area<EVAL25['small']
    return Counter(n=1,all=len(pts),hit=len(ix),small=int(little.sum()),tiny=int(little[ix].sum()),off=empty25(sat,picks),
                choices=len(picks),duplicate=int((iou>=.50).any(axis=0).sum()-len(iy)))
def exposures25(count):
    return dict(values=dict(count),recall=round(count['hit']/max(1,count['all']),6),
                 small=round(count['tiny']/max(1,count['small']),6),extras=round(count['off']/max(1,count['n']),6),
                 proposals=round(count['choices']/max(1,count['n']),4))
def mobile_dev25():
    entries=[]
    for name,section in full24('dev').items():
        for q in section['views']:
            full=read24('dev',name,q,'fg')
            sat=cv2.integral(cv2.dilate((full>0).astype('u1'),np.ones((7,7),'u1')))
            entries.append((read24('dev',name,q,'rgb'),q['labels'],sat))
    return entries
def check_camera25(net,data,which=('center','base','whole')):
    grid={(mode,cut):Counter()for mode in which for cut in THRESH25}
    t=perf_counter()
    for j in range(0,len(data),2):
        group=data[j:j+2];out=camera25(net,[row[0]for row in group],min(THRESH25))
        for (_,gold,sat),p in zip(group,out,strict=True):
            # Each group has a dense foreground, but per-part coverage is sparse.
            for mode in which:
                selected=cap25(p,min(THRESH25),mode)
                for cut in THRESH25:
                    items=selected[selected[:,4]>=cut]
                    grid[mode,cut].update(sparse25(gold,items,sat))
        if j==10:print('development RGB started',round(perf_counter()-t,1),'s',flush=True)
    return {kind:[exposures25(grid[kind,cut])for cut in THRESH25]for kind in which}
def dense25():
    cases=cases21(False)
    ctx=[cad_example25(i,None,'dev',False)for i in range(len(cad25('dev')))]
    return [ctx,cases[1],cases[0],cases[2],cases[3]]
def objective25(f):
    p=f['sparse']
    return round(.31*p['recall']+.20*p['small']+
       sum(s['f1']*w for s,w in zip(f['dense'],[.18,.10,.10,.05,.06],strict=True))-.1*min(1.,p['extras']/3.),7)
def validate25(net,data,dense,full=False):
    prior=check_camera25(net,data,('center','base','whole')if full else('center',))
    scores=[rf21.validate(net,rows,THRESH25)for rows in dense]
    report=[]
    for j,t in enumerate(THRESH25):
        r=dict(cut=t,sparse=prior['center'][j],dense=[scores[i][t]for i in range(5)])
        r['objective']=objective25(r)
        r['eligible']=r['dense'][2]['f1']>=.955 and r['sparse']['extras']<=1.25
        report.append(r)
    champion=max(report,key=lambda x:(x['eligible'],x['objective'],-abs(.35-x['cut'])))
    return dict(table=report,original=prior,best=champion)
def say25(rec):
    b=rec['best']
    return [b['cut'],b['objective'],b['sparse']['recall'],b['sparse']['small'],b['sparse']['extras'],[z['f1']for z in b['dense']],b['eligible']]
if __name__=='__main__':
    seed25()
    net,_=shared21()
    dev=mobile_dev25()
    print('existing v21 MobileBrick',len(dev))
    control=dense25()
    print([len(z)for z in control])
    r=validate25(net.net,dev,control,True)
    print(say25(r))
    j=THRESH25.index(.35)
    print('at .35',[r['original'][mode][j]['recall']for mode in ['whole','base','center']])
    frozen_file(S25/'prior.json',dict(score=r,weights=record21()['chosen']['sha'],code=codes24('metrics25 sampling25'),checks=sha09(MAP24/'dev.json'),scenes=sha09(CAD25/'dev.json')))
