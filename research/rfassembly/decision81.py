"""Two independent rankings must agree before a geometry-only lead can trigger a review."""
from compare81 import *
D=V/'agreement'
PLAN=dict(method='For additional orientation/placement hints only, require at least two visible candidates, the exact same first slot by the local neural comparator and geometric probes, and the original quality and rank-separation gate. No new score cut, and never infer absence from a pose change alone.',
   selection='Qualify before reserved evaluation. Require higher guarded group + point-in-reviewed-region on development and no additional off-group or normal mark. If not, use the trained visual comparator without extra geometry.',
   history='The original development experiment below independently rejected geometry-only because a real intact assembly triggered a warning. No held rows inspected.',
   test='All 23 stage-held-out local photos with separately fitted cameras, OMR 75 reserved synthetic, actual v24 audit scenes for RF localisation. No retuning or automatic promotion to main.',automatic=False)
def agree(q,hints):
    d=q['all']
    if int(d['visible'][0])<2 or not bool(d['slot_valid'][0]):return []
    if not hints or int(d['number'][0,0])!=hints[0]['slot']:return []
    return hints
def selection(s,rgb,q,e):
    d=q['all']
    if int(d['visible'][0])<2 or not bool(d['slot_valid'][0])or d['marked'][0]:return []
    return agree(q,project_hint(s,rgb,q,e))
def runone(e,rgb,stage,part=None,probe=False):
    validate47(stage,'last',False,part)
    initialize37();s,old,q=front(e,rgb,stage)
    use=probe or verified()['use']
    hints=selection(s,rgb,q,e)if use else []
    check,act=apply_hint(s,q,hints,lock81()['cut'])
    return NS(s=s,before=old,trained=q,final=check,act=act,response=camera_notice(s,check,act,part,e))
@lru_cache(1)
def verified():
    d=rd(D/'frozen.json')
    assert d['config']==filehash(D/'method.json')and d['base']==filehash(L/'lock.json')
    assert rd(D/'method.json')['algorithm']==src('decision81','compare81','geometry81','detail81','fit81','lab81')
    return d
def run(z):
    if z=='dev':
        freeze(D/'method.json',dict(settings=PLAN,algorithm=src('decision81','compare81','geometry81','detail81','fit81','lab81'),source=filehash(L/'lock.json')))
    else:
        assert z=='hold'
        verified()
    engine=start()
    t=time.monotonic()
    gather=defaultdict(list);by_kind=Counter();warnings=Counter()
    for j,item in enumerate(fetch(z)):
        # Inference API accepts RGB, a stage and a previously flagged slot only.
        r=runone(engine,item.hi,item.stage,probe=z=='dev')
        s=r.s
        before=camera_notice(s,r.before,None,None,engine)
        trained=camera_notice(s,r.trained,None,None,engine)
        s.truth=item.truth
        for key,o,y in [('old',r.before,before),('trained',r.trained,trained),('vote',r.final,r.response)]:
            m=measure(s,o)
            if y['suggested'] is None:m.update(mark=False,good=0)
            m['status']=y['status']
            gather[key].append(m)
        if r.act:by_kind[r.act]+=1
        warnings[r.response['status']]+=1
        if (j+1)%6==0:print(z,j+1,'cases',int(time.monotonic()-t),'s',flush=True)
    stage_stats={k:{str(i):summarize([v for v in data if v['step']==i])for i in SPLIT[z]}for k,data in gather.items()}
    stats={key:summarize(data)for key,data in gather.items()}
    record=dict(stats=stats,stages=stage_stats,signals=dict(by_kind),outcome=dict(warnings),automatic=False)
    print(z,stats,'hints',dict(by_kind),flush=True)
    if z=='dev':
        a,b=stats['trained'],stats['vote']
        assert a==rd(L/'dev.json')['stats']['trained']
        use=(b['marked_roi']>a['marked_roi']and b['false_mark']<=a['false_mark']and b['wrong_mark']<=a['wrong_mark'])
        freeze(D/'frozen.json',dict(**record,use=use,config=filehash(D/'method.json'),base=filehash(L/'lock.json')))
        print('agreement allowed',use)
    else:freeze(D/'hold.json',dict(**record,prior=filehash(D/'frozen.json')))
if __name__=='__main__':run(sys.argv[1])
