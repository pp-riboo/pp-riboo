"""Local research model for a known 3D reference. The output is a suspected discrepancy, never a pass."""
from surface38 import *
from fit35 import trained35
from choose35 import setting35,CHOICE35,SEAL35,verify_selected35,unite35
from aligned35 import CTRL35
from policy34 import SELECT34
from query37 import layout37
COMPARE38=dict(variants=['refocused','neighbor-warm-upper','neighbor-warm-behind','neighbor-course-upper','neighbor-course-behind'],
    placement=['whole','last'],definition='Repeat the 35 comparison on the supplied manual state, optionally restricting the first prediction to newly installed parts. Always use the corresponding fixed 35 color development threshold, never the earlier personal cases or synthetic comparison.',
    report='The primary system is the 35 grouped-dev winner across all slots. Compare the other modes for diagnosis. Another predeclared request-only condition requires high pose support, sufficient area, low predicted obstruction and location stability. It is never used to assert a correct assembly.',
    min_area=24,max_occlusion=.45,max_outlier=.45,minimum_pose=.70,min_margin=.03,automatic=False)
def guard38(g,selected,vector,risk,support,x,y,cut,last=False):
    n=len(vector);mask=np.zeros(vector.shape,bool)
    mask[:,g.added if last else np.arange(1,g.count+1)]=True
    score=np.where(mask,vector,-1.)
    ranked=nominate35(score,x,y)
    ix=np.arange(n);j=ranked['number'][:,0]
    best=ranked['confidence'][:,0];other=ranked['confidence'][:,1]
    area=risk['area'][ix,j]
    occ=risk['obstruction'][ix,j]
    off=risk['wrong'][ix,j]
    material=risk['agreement'][ix,j]
    assert (j<=g.count).all()and np.all(np.isfinite(best))
    cfg=COMPARE38
    hit=best>=cut['ordinary']
    allowed=(area>=cfg['min_area'])&(occ>=0.)&(occ<=cfg['max_occlusion'])&(off>=0.)&(off<=cfg['max_outlier'])&(support>=cfg['minimum_pose'])&(best-other>=cfg['min_margin'])
    actual=hit&allowed
    return dict(**{k:ranked[k]for k in ('confidence','x','y','number')},
          expected=mask.sum(1),visible=((risk['area']>=cfg['min_area'])&mask).sum(1),
          supported=((risk['area']>=cfg['min_area'])&(risk['obstruction']<=cfg['max_occlusion'])&(risk['wrong']<=cfg['max_outlier'])&mask).sum(1),
          pose=support,area=area,cover=occ,reject=off,color=material,alert=hit,tight=(best>=cut['cautious']),marked=actual,
          slot_valid=allowed)
def engines38(choice=None,test=False):
    init38()
    if test:
        keys=list(choice or ['neighbor-warm-behind'])
        primary=keys[-1]
        assert all(k.startswith('neighbor-warm-')for k in keys)
        from source10 import P
        # Warm development scores for smoke tests only.
        table=read09(P/'v35/warm-palette.json')['development']['color']
        cuts={k:table[k.replace('warm-','')]['cuts']for k in keys}
    else:
        verify_selected35()
        primary,_=setting35('color')
        keys=list(dict.fromkeys(COMPARE38['variants']+[primary]))if choice is None else list(choice)
        assert primary in keys
        cuts={k:{level:setting35('color',level,k)[1]for level in ['ordinary','cautious']}for k in keys}
    global_name=read09(CTRL35)['results']['color']['winner']
    global_needed=any(k in ('previous','refocused')or k.startswith('combined-')for k in keys)
    if global_needed:net,head=load33()
    else:net,head=latest28(),None
    local={}
    for k in keys+['neighbor-warm-behind']:
        if k in ('previous','refocused'):continue
        phase,arm=k.split('-')[-2:]
        if (phase,arm)not in local:local[phase,arm]=trained35(phase,arm).requires_grad_(False).eval()
    return NS(parts=local,primary=primary,keys=keys,full=global_needed,net=net,head=head,rule=global_name,cuts=cuts)
def original38(pose):
    q=pose.copy()
    for k in ['rot','t','focal']:
        q[k]=pose[k].copy()
        q[k][:,0]=pose['first_'+k]
    return q
def results38(g,rgb,fields,pose,device):
    width=max(256,g.count+1)
    local=details38(g,rgb,fields,pose)
    context=colors35(local,width)
    if device.full:
        total=global38(g,rgb,pose,device.net,device.head)
        raw=branch34(total,device.rule)
    weight=confidence34(pose)
    records={k:direct38(m,k[1]=='behind',context,local,width)for k,m in device.parts.items()}
    traces={}
    for key in device.keys:
        agreement=context['agreement']
        if key=='previous':
            original=original38(pose)
            before=global38(g,rgb,original,device.net,device.head)
            vector=branch34(before,read09(SELECT34)['chosen']['color'])['score_vector']
            x,y=before['x'],before['y']
            sample=details38(g,rgb,fields,original)
            neighbor=colors35(sample,width)
            base=direct38(device.parts['warm','behind'],True,neighbor,sample,width)['neighbor']
            agreement=neighbor['agreement']
        elif key=='refocused':
            vector=raw['score_vector']
            x,y=total['x'],total['y']
            base=records['warm','behind']['neighbor']
        else:
            phase,arm=key.split('-')[-2:]
            source=records[phase,arm]
            if key.startswith('combined-'):
                base=source['neighbor']
                vector,hit=unite35(raw,base)
                x,y=[np.where(hit,base[field],total[field])for field in ['x','y']]
            else:
                style='neighbor'if key.startswith('neighbor-')else'neutral'if key.startswith('bare-')else'color'
                base=source[style]
                vector,x,y=[base[k]for k in ['confidence','x','y']]
        risk=dict(**{k:base[k]for k in ['area','obstruction','wrong']},agreement=agreement)
        criteria=device.cuts[key]
        for mode in COMPARE38['placement']:
            report=guard38(g,key,vector,risk,weight,x,y,criteria,mode=='last')
            traces[key+'+'+mode]=report
        if key==device.primary:
            traces['instances']=dict(**risk,score=vector,x=x,y=y)
    return traces
def plain38(out):
    return {k+'__'+field:v for k,table in out.items()for field,v in table.items()}
def smoke38():
    dev=engines38(test=True)
    z='control'
    src,rgb,obs=inputs38(z)
    for stage in ['robot-01','robot-07','robot-18']:
        g=model37(stage)
        p=recovered38(z,stage)
        ids=p.pop('indices')
        q=plain38(results38(g,rgb[ids],obs['combined'][ids],p,dev))
        assert all(np.isfinite(a).all()for a in q.values())
        for field,d in q.items():
            if field.endswith('number'):assert (d<=g.count).all()
        print('pose and affected part',stage,len(ids),len(q),'fields',flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['check']:smoke38()
