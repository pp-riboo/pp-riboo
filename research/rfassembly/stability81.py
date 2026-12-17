"""Single-visible-part stability. A check may request a retake but never force clearance."""
from witness81 import *
from controls81 import aug
from rephoto80 import inputs
from books37 import book37
ST=WIT/'stability'
SCHEME=dict(rule='If only one new surface is visible and the model proposes a correction, repeat the same model at a small opposite pair of in-plane rotations, opposite exposure changes and lightly inset framing. Require the same registered target for both and stable camera viewing axes. If any disagree request a second view. Do not bypass the original location checks.',
 assessments='27 normal training controls jittered per controls81, 44 training and 18 development photographs, fresh seeded synthetic intact and removed pairs for single-addition assemblies. Frozen independent protocol remains unchanged. All stages share one rule, no additional tuned cut per stage.',
 target='No new wrong position, no false marker on the 27 perturbed intact views, preserve or improve covered training and dev changes. Report any synthetic losses separately. Detections remain manual guidance only.',seed=8112026,automatic=False)
def jitter(rgb,side):
    h,w=rgb.shape[:2]
    a=cv2.getRotationMatrix2D((w/2,h/2),side*4.,.965)
    values=cv2.warpAffine(rgb,a,(w,h),borderMode=cv2.BORDER_REFLECT101)
    return np.uint8((values.astype('f')*(1.+side*.095)).clip(0,255))
def block(row):
    row.update(status='RETAKE',basis='unstable',suggested=None,alert=True,point=None)
    if row['tracked']:row['tracked'].update(status='NOT_VISIBLE',point=None)
    return row
def stable(e,y,rgb,idx,previous=''):
    row,details=advise(e,y,rgb,idx,previous)
    if not row['suggested']or int(y.final['all']['visible'][0])>1:return row,None
    old=y.s.pose['rot'][0,0][:,2]
    seen=[]
    for side in (-1,1):
        crop=jitter(rgb,side)
        repeat=runone(e,crop,y.s.stage,previous or None)
        same=repeat.response['suggested']==row['suggested']
        angle=float(old@repeat.s.pose['rot'][0,0][:,2])
        seen.append((bool(same),round(angle,3)))
        if not same or angle<.95:return block(row),seen
    return row,seen
def record(e,bank,f,img,counter):
    y=runone(e,img,f.stage)
    r,reps=stable(e,y,img,bank)
    if reps:print('repeat',f.stage,y.response['suggested'],reps,r['basis'],flush=True)
    m=model37(f.stage)
    accuracy(f,m,y.response,counter[0]);accuracy(f,m,r,counter[1])
    if reps and r['basis']=='unstable':counter[1]['deferred']+=1
def controls():
    d=dict(settings=SCHEME,verified=filehash(WIT/'internal.json'),perturb=filehash(WIT/'perturbed.json'),code=src('stability81','witness81','normal81','surface81','controls81'))
    freeze(ST/'plan.json',d)
    e=start();bank=index_bank(e)
    results={}
    for z in ('perturbed','train','dev'):
        counts=[Counter(),Counter()]
        k=0
        for f in fetch('train'if z=='perturbed'else z):
            if z=='perturbed'and f.truth.kind!='normal':continue
            rgb=aug(f.hi,k)if z=='perturbed'else f.hi
            record(e,bank,f,rgb,counts);k+=1
            if k%15==0:print(z,k,'images',flush=True)
        results[z]=dict(base=dict(counts[0]),stable=dict(counts[1]))
        print(z,results[z],flush=True)
    freeze(ST/'internal.json',dict(plan=filehash(ST/'plan.json'),comparison=results,automatic=False))
def synthetic():
    assert rd(ST/'plan.json')['code']==src('stability81','witness81','normal81','surface81','controls81')
    e=start();idx=index_bank(e)
    count=Counter()
    for i,key in enumerate(book37('build')):
        g=model37(key)
        if len(g.added)!=1 or g.count<2:continue
        n=int(g.added[0])
        if g.rows[n-1]['source']=='proxy':continue
        view=orient41(key,[n])
        seed=SCHEME['seed']+i*53
        img,mask=inputs(g,seed,view,n)
        if mask.sum()<60:continue
        intact,_=inputs(g,seed,view,0)
        count['pair']+=1
        for kind,rgb in [('change',img),('intact',intact)]:
            z=runone(e,rgb,key)
            q,rep=stable(e,z,rgb,idx)
            count[kind+'_before']+=int(bool(z.response['suggested']))
            count[kind+'_after']+=int(bool(q['suggested']))
            count[kind+'_deferred']+=int(q['basis']=='unstable')
        if count['pair']%4==0:print('pairs',dict(count),flush=True)
    freeze(ST/'simulation.json',dict(plan=filehash(ST/'plan.json'),stats=dict(count),automatic=False))
    print('single-surface render controls',dict(count))
if __name__=='__main__':
    if sys.argv[1]=='internal':controls()
    elif sys.argv[1]=='sim':synthetic()
