"""Real 31146 development and frozen decisions. Orientation probes never claim a part is absent."""
from fit81 import load81
from detail81 import *
from geometry81 import actions
from inspect47 import registry47,picture47,validate47,read47
from guide41 import track41,norm41
from target41 import orient41
from map55 import expected55
from copy import deepcopy
from functools import lru_cache
from source67 import src,filehash
L=V/'comparison'
CONFIG=dict(mode='Frozen 39 versus high-resolution trained verifier and differential CAD probes. 576px global pose correction from stationary surroundings. No input point or selected part before ranking.',
    restriction='Only suggest an additional direction or position review. Never infer absence from open space. Opaque, unregistered, tiny and proxy surfaces ineligible. Never override an earlier visible warning. No manual stage-specific rules or thresholds.',
    rule='Candidate gain must exceed every intact training example by 0.01 or .24, whichever is greater. Require a positive edge change of .085 and a .035 gain lead among alternatives for the exact same slot, with prior surface support and pose >=.8. A collective correction is not proof of one component. Only a single slot may be newly flagged.',
    development='Promote only with higher guarded ROI count, no increase in wrong marks or normal marks on dev. Preserve base fallback on low-quality inputs. No assessment labels in inference.',
    independent='Report 23 held 31146 photos and all previously reserved v24 cameras once. Prior experiment material is not a new external test. Retrospective manual group metrics only. No whole-assembly approval.',
    automatic=False)
def start():
    initialize37();return load81(chosen47())
def front(e,rgb,stage,cam=None):
    x,meta=canvas28(rgb);g=model37(stage)
    o=see37(x[None],e.vision)
    if cam is None:cam=fit38(g,x[None],o)
    s=capture(g,NS(x=x,hi=rgb,meta=meta,truth=None),o['combined'][0],cam)
    base,oldctx=single(s,e.model,False)
    q,c=single(s,e.extra if e.extra is not None else e.model,True)
    merged=fuse(base,q,e.mix)
    old=verdict(s,base,oldctx,e.gate)
    current=verdict(s,merged,c if e.mix else oldctx,e.gate)
    return s,old,current
def candidates(s,q,raw,gate):
    if q['all']['pose'][0]<.80 or q['all']['marked'][0]:return []
    g=model37(s.stage);scope=set(map(int,g.added))
    result=[]
    for i,x in enumerate(raw):
        if len(x['slots'])!=1 or x['hyp']=='missing':continue
        n=x['slots'][0]
        if n not in scope or not x['edge']>.085 or x['gain']<.24:continue
        competitors=[b['gain']for j,b in enumerate(raw)if j!=i and b['slots']==x['slots']]
        lead=x['gain']-max(competitors,default=-1)
        if lead<.035:continue
        p=track41(q,s.meta,gate['ordinary'],s.stage,0,n)
        if p['status']=='NOT_VISIBLE' or p['reason']:continue
        a,b=x['point']
        if not norm41(s.meta,a,b):continue
        result.append(dict(gain=round(x['gain'],7),lead=round(lead,7),slot=n,kind='orientation'if x['hyp'].startswith('turn')else'placement',point=x['point']))
    return sorted(result,key=lambda r:-r['gain'])
def project_hint(s,rgb,q,e):
    if q['all']['marked'][0]or q['all']['pose'][0]<.80 or len(s.added)>5:return []
    return candidates(s,q,actions(s.stage,rgb,s.pose,False),e.gate)
def apply_hint(s,q,hints,cut):
    if not hints or hints[0]['gain']<=cut:return q,None
    # Never promote an ambiguous tie between two independent positions.
    chosen=hints[0]
    n=chosen['slot']
    if any(x['slot']!=n and chosen['gain']-x['gain']<.035 for x in hints[1:]):return q,None
    g=model37(s.stage);a,b=chosen['point']
    ids=expected55(g,s.pose)
    if ids[b,a]!=n:
        yy,xx=np.where(ids==n)
        if not len(xx):return q,None
        r=(xx-a)**2+(yy-b)**2
        j=int(np.argmin(r))
        if r[j]>9:return q,None
        a,b=int(xx[j]),int(yy[j])
    if norm41(s.meta,a,b)is None:return q,None
    # Keep the calibrated neural scores untouched. This is a separate, named review route.
    out=deepcopy(q)
    out['all']['number'][0,0]=n
    out['all']['marked'][0]=True;out['all']['alert'][0]=True
    for k,t in [('x',a),('y',b)]:
        out['all'][k][0,0]=t;out['instances'][k][0,n]=t
    return out,chosen['kind']
def camera_notice(s,q,activation,part,e):
    info=validate47(s.stage,'last',False,part);g=model37(s.stage)
    response=picture47(e,g,info,s.meta,q,s.pose,0,part)
    if activation:
        k=int(q['all']['number'][0,0]);uid=info['slots'][k-1]
        point=norm41(s.meta,q['all']['x'][0,0],q['all']['y'][0,0])
        assert point is not None
        view=orient41(s.stage,[k],tuple(s.pose[x][0,0]for x in ('rot','t','focal')))
        response.update(suggested=uid,point=point,status='REVIEW_PART',view=int(view),alert=True)
        if part==uid:response['tracked'].update(status='SIGNAL',point=point)
    response.update(basis=activation or ('neural'if response.get('suggested')else'none'))
    return response
@lru_cache(1)
def lock81():
    d=rd(L/'lock.json')
    assert d['code']==src('compare81','geometry81','detail81','fit81')and d['training']==filehash(V/'change/training.json')
    return d
def runtime(e,stage,rgb,part=None):
    validate47(stage,'last',False,part)
    d=lock81();initialize37()
    s,base,q=front(e,rgb,stage)
    if d['method']=='frozen':q=base
    raw=project_hint(s,rgb,q,e)if d['method']=='combined'else[]
    q,activation=apply_hint(s,q,raw,d['cut'])
    return camera_notice(s,q,activation,part,e),s,q
def series(z,e):
    out=[];t=time.monotonic()
    for j,row in enumerate(fetch(z)):
        # Fully independent single-photo pass. No cached camera is used here.
        initialize37()
        s,old,q=front(e,row.hi,row.stage)
        hints=project_hint(s,row.hi,q,e)
        s.truth=row.truth
        out.append((s,old,q,hints))
        if (j+1)%8==0:print(z,j+1,round(time.monotonic()-t),'s',flush=True)
    return out
def sequence(z,e):
    data=series(z,e)
    if z=='train':
        threshold=max(.24,max([a['gain']for s,base,q,hints in data if s.truth.kind=='normal'for a in hints],default=.0)+.01)
    else:threshold=rd(L/'train.json')['cut']
    reports=defaultdict(list);adjusted=Counter()
    for s,base,q,hints in data:
        works,signal=apply_hint(s,q,hints,threshold)
        if signal:adjusted[signal]+=1
        for label,v in [('frozen',base),('trained',q),('combined',works)]:
            response=camera_notice(s,v,signal if label=='combined'else None,None,e)
            m=measure(s,v)
            # A signal withheld by the public interface is not credited.
            if not response['suggested']:
                m['good']=0;m['mark']=False
            reports[label].append(m)
    stats={key:summarize(values)for key,values in reports.items()}
    details={key:{str(step):summarize([v for v in values if v['step']==step])for step in SPLIT[z]}for key,values in reports.items()}
    result=dict(cut=threshold,stats=stats,types=dict(adjusted),stages=details)
    print(z,threshold,stats,flush=True)
    return result
def main(z):
    e=start()
    if z=='prepare':
        freeze(L/'setup.json',dict(design=CONFIG,code=src('compare81','geometry81','detail81','fit81'),training=filehash(V/'change/training.json')))
        for subset in ('train','dev'):
            p=L/(subset+'.json')
            if not p.exists():freeze(p,sequence(subset,e))
        a=rd(L/'dev.json')['stats'];method='trained'
        if a[method]['marked_roi']<a['frozen']['marked_roi']or a[method]['false_mark']>a['frozen']['false_mark']or a[method]['wrong_mark']>a['frozen']['wrong_mark']:method='frozen'
        if method=='trained'and a['combined']['marked_roi']>a[method]['marked_roi']and all(a['combined'][k]<=a[method][k]for k in ['false_mark','wrong_mark']):method='combined'
        freeze(L/'lock.json',dict(**rd(L/'setup.json'),method=method,cut=rd(L/'train.json')['cut'],
               dev=filehash(L/'dev.json'),train=filehash(L/'train.json')))
        print('deployment decision',method,flush=True)
    elif z=='hold':
        lock81();p=L/'hold.json'
        if not p.exists():freeze(p,dict(**sequence('hold',e),lock=filehash(L/'lock.json')))
    else:raise ValueError(z)
if __name__=='__main__':main(sys.argv[1])
