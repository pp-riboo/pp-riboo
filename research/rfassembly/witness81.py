"""Manual-only photo corroboration for a locally installed intact-reference bank.

Not part of the frozen detector comparison. The bank is derived in memory from training poses,
never reserved or developer photos. No query image, reference or identifier goes into the APK.
"""
from surface81 import local,index_bank
from decision81 import *
from lab81 import *
WIT=V/'witness'
PROCEDURE=dict(eligibility='Manual advisory only. A signal requires two comparable added positions and a reliable registration. No change without a comparable reference. Normal bank limited to intact training photos and independently reviewed unchanged surfaces in the immediately following assembly. No test bank or image lookup.',
    method='Check local contrast relative to fixed parts, fine edge appearance and colour after 3D visibility transfer. Require a joint change in neighbouring surfaces, or newly exposed structure. For a new hint the neural first choice and reference must agree. Existing single-location review with conflicting reference becomes a request for another angle.',
    selection='Internal safety review. No change causing a new wrong position on training or development, no new normal marks, no alerts on perturbed intact training controls. Camera re-estimated. No held-out score claimed or tuned. Do not change the global score or promote to main.',
    caveat='Three-dimensional correspondence and labels are approximate. This additional route is a visible difference for a human to inspect, never a decision that any part is missing.',automatic=False)
def witness(rows):
    if len(rows)<2:return set()
    # The score is not directly comparable between two scenes. Use stable neighbouring surfaces
    # for the baseline, and refuse a one-off colour spike from an occluded reference edge.
    structural=set();group=set()
    for row in rows:
        if row['cost']>.11 or row['fraction']<.52 or row['n']<144:continue
        slot=row['slot']
        if row['ratio']>=2. and row['color']>=.10:group.add(slot)
        if (row['ratio']>=1.2 and row['color']>=.07 and row['rise']>=.22 and
            row['texture']>=max(row['intact']*1.7,row['intact']+3.)):structural.add(slot)
    return structural|(group if len(group)>1 else set())
def advise(engine,sample,rgb,index,previous=''):
    """A single request. Do not retain query RGB in the reference index."""
    row=dict(sample.response)
    if row['tracked']:row['tracked']=dict(row['tracked'])
    s=sample.s;q=sample.final;d=q['all']
    k=int(d['number'][0,0])
    if not row['alignment']or not k or int(d['visible'][0])<2 or s.stage not in index:return row,[]
    rows=local(s,rgb,index)
    visible=witness(rows)
    if not visible:return row,rows
    if row['suggested']:
        if k not in visible and any(a['slot']==k for a in rows):
            row.update(status='RETAKE',basis='disagree',suggested=None,alert=True,point=None)
            if row['tracked']:row['tracked'].update(status='NOT_VISIBLE',point=None)
        return row,rows
    if k not in visible:
        if previous and row.get('tracked'):row['tracked'].update(status='NOT_VISIBLE',point=None)
        return row,rows
    p=track41(q,s.meta,engine.gate['ordinary'],s.stage,0,k)
    if p['reason']or p['status']=='NOT_VISIBLE':return row,rows
    uid=p['uid']
    ids=expected55(model37(s.stage),s.pose)
    mask=np.uint8(ids==k)
    if int(mask.sum())<60:return row,rows
    # A reference is not a diagnosis. Indicate the centre of the visible surface, not an inferred missing pixel.
    x,y=cv2.minMaxLoc(cv2.distanceTransform(mask,cv2.DIST_L2,3))[3]
    point=norm41(s.meta,x,y)
    if point is None:return row,rows
    row.update(suggested=uid,status='REVIEW_PART',basis='reference',point=point,alert=True)
    if previous and previous==uid and row['tracked']:
        row['tracked'].update(status='SIGNAL',point=point)
    return row,rows
def accuracy(f,model,notice,score):
    code=notice.get('suggested')
    if f.truth.kind=='normal':
        score['normal']+=1
        score['normal_mark']+=int(bool(code))
        return
    score['wrong']+=1
    if not code:return
    uids=[q['uid']for q in model.rows]
    num=uids.index(code)+1
    x,y=notice['point']
    u,v=f.meta['offset'];w,h=f.meta['dimensions']
    a,b,c,d=f.truth.box
    near=a<=(x*w+u)<c and b<=(y*h+v)<d
    group=num in assigned(f)
    score['outside']+=int(not group)
    score['group']+=int(group)
    score['roi']+=int(group and near)
def check():
    cfg=dict(protocol=PROCEDURE,source=src('surface81','normal81','witness81'),base=filehash(V/'agreement/frozen.json'))
    freeze(WIT/'method.json',cfg)
    e=start()
    bank=index_bank(e)
    total={}
    for z in ('train','dev'):
        before=Counter();after=Counter();conditions=Counter()
        by_step=defaultdict(Counter)
        for i,f in enumerate(fetch(z)):
            result=runone(e,f.hi,f.stage)
            row,rows=advise(e,result,f.hi,bank)
            m=model37(f.stage)
            accuracy(f,m,result.response,before);accuracy(f,m,row,after);accuracy(f,m,row,by_step[f.truth.step])
            conditions['matched']+=int(len(rows)>=2)
            conditions['add']+=int(row['basis']=='reference')
            conditions['disagree']+=int(row['basis']=='disagree')
            if row['basis']in ('reference','disagree'):
                print('human',f.truth.step,row['basis'],result.response['suggested'],row['suggested'],flush=True)
            if (i+1)%10==0:print(z,i+1,'frames',flush=True)
        total[z]=dict(original=dict(before),advisory=dict(after),support=dict(conditions),step={k:dict(v)for k,v in by_step.items()})
        print(z,dict(before),dict(after),dict(conditions),flush=True)
    freeze(WIT/'internal.json',dict(design=filehash(WIT/'method.json'),results=total,automatic=False))
if __name__=='__main__':check()
