"""Keep RF mask candidates on the assembly using its RGB-predicted matte. No CAD/labels in proposal generation."""
from vision81 import *
from observe28 import canvas28,many28
from proposals21 import combine21
from source67 import filehash
B=V/'focus'
SPEC=dict(method='RGB only. Project the combined full image + zoom RF foreground field to photo coordinates. Reject proposals outside predicted support before merging. The same confidence and box budget apply to both. Fall back to the raw proposals when no reliable foreground map exists.',
 criteria='Candidate must not exceed the original dev count of boxes off the assembly, must retain public and local recall within 1pp. Score local, small, public and off-subject. Compare whole photo, 7 RGB views and 7 RGB views with estimated foreground separately.',
 variants=['whole','detail','screen'],holdout='All prior v24 audit subjects, independent of this update. Other prior publications of this project have measured these subjects. Local test is 15 distinct reserved normal views with estimated CAD masks.',cut=.35,automatic=False)
def filtered(p,field,meta):
    prob=.68*field[0].astype('f')+.32*field[1].astype('f')
    if (prob>.5).sum()<70 or not len(p):return cap25(p,CONF['threshold'])
    fg=(prob>.40).astype('u1')
    sat=cv2.integral(cv2.dilate(fg,np.ones((3,3),'u1')))
    uv=(p[:,:4]*np.float32(meta['scale']*2)+np.float32(meta['offset']*2))*.5
    xx=np.column_stack((np.floor(uv[:,:2]),np.ceil(uv[:,2:]))).clip(0,len(prob)).astype('i')
    a,b,c,d=xx.T
    ratio=(sat[d,c]+sat[b,a]-sat[b,c]-sat[d,a])/np.maximum((d-b)*(c-a),1)
    return cap25(p[ratio>=.33],CONF['threshold'])
@torch.inference_mode()
def score(m,items):
    cnt={k:Counter()for k in SPEC['variants']}
    for j in range(0,len(items),2):
        data=items[j:j+2]
        pics=[r[0]for r in data];pairs=[canvas28(im)for im in pics]
        obs=many28(m,np.stack([q[0]for q in pairs]))['combined']
        boxes=camera25(m.net,pics,CONF['threshold'])
        for (_,gold,sat),p,q,(_,meta)in zip(data,boxes,obs,pairs,strict=True):
            sets=dict(whole=cap25(p,.35,'whole'),detail=cap25(p,.35),screen=filtered(p,q,meta))
            for k,t in sets.items():cnt[k].update(sparse25(gold,t,sat))
    return {name:exposures25(q)for name,q in cnt.items()}
def evaluate(z):
    seed25(810611);assert z in ('dev','hold')
    if z=='hold':assert rd(B/'lock.json')['plan']==filehash(B/'plan.json')
    assert not set(full24('train'))&set(full24('audit'))and not set(full24('dev'))&set(full24('audit'))
    epoch=rd(OUT/'choice.json')['choice']
    if z=='dev':freeze(B/'plan.json',dict(pipeline=SPEC,model=filehash(OUT/'choice.json'),code=src('focus81','vision81')))
    local=real(z);pub=public('dev'if z=='dev'else'audit',96 if z=='dev'else 10000)
    print(z,len(local),'31146',len(pub),'MobileBrick',flush=True)
    v=latest28();rows={}
    for name,ep in [('old',0),('new',epoch)]:
        update(v.net,ep)
        rows[name]=d=dict(local=score(v,[proxy(s)for s in local]),public=score(v,pub),masks=masks(v.net,local))
        for k in ['local','public']:
            print(name,k,[(a,q['values']['hit'],q['values']['tiny'],q['values']['off'])for a,q in d[k].items()],flush=True)
    if z=='dev':
        def merit(u,v):
            a=rows[u]['local'][v];b=rows[u]['public'][v]
            for k,c in [('local',a),('public',b)]:
                ref=rows['old'][k]['detail']
                if c['values']['off']>ref['values']['off']or c['recall']<ref['recall']-.01:return -1.
            return round(.33*a['recall']+.22*a['small']+.30*b['recall']+.15*b['small']-.04*(a['extras']+b['extras']),6)
        modes=[(u,v)for u in rows for v in ('detail','screen')]
        scores=[dict(model=u,mode=v,score=merit(u,v))for u,v in modes]
        best=max(scores,key=lambda x:x['score'])
        print('development lock',best)
        freeze(B/'lock.json',dict(plan=filehash(B/'plan.json'),rows=rows,merits=scores,choice=best))
    else:
        lock=rd(B/'lock.json')
        freeze(B/'hold.json',dict(reference=filehash(B/'lock.json'),rows=rows,choice=lock['choice']))
if __name__=='__main__':evaluate(sys.argv[1])
