"""A sealed end-to-end run of the actual PNG -> 31146 phone response without any stored private image records."""
from device81 import *
from advisory81 import checked,ST
from lab81 import *
from books37 import book37
from rephoto80 import inputs
from package81 import APK,DIG
from bench81 import B80
ORIGINAL=V/'release'
F=V/'response'
def plan():
    checked()
    assert filehash(APK)==DIG
    prev=rd(ORIGINAL/'frozen.json')
    assert filehash(V/'archive/sealed-final81.txt')==prev['code']['final81']
    assert prev['apk']==DIG and prev['input']==filehash(B80/'sealed.json')
    return dict(apk=DIG,activation=filehash(ST/'transport.json'),input=filehash(B80/'sealed.json'),
        previous=filehash(ORIGINAL/'frozen.json'),revision='Transport error observed with substitute geometry. Repeat all affected stages and all 23 real inputs. Previously completed stages without substitute geometry take the identical calculation. Preserve their signed rows. No threshold changes.',
        code=src('final81','advisory81','device81','serve81','decision81','focus81'),
        scope='All historical continuation-held 23 real photos, one shot. Existing 91 visible synthetic removals and the matching clean controls. No eligibility sorting on predictions. One extra photo only for ANGLE, fixed seed. A warning that vanishes is not a proof of completeness.',
        real='Measured at the marked group level and inside the annotated evidence box only. All camera views of any physical case are grouped. Real photographs are from the same historical truck, not independent products. No material can be used to retune this run.',
        synthetic='All first shots fixed to v80. Additional views derived solely from the requested 3D viewpoint, using the original occurrence only to render the removed object and score the result. If first or second triggers REVIEW, the corresponding clean control can be rechecked separately. Count exact position and whether the suggested point is inside the removed pixel support.',
        automatic=False)
def send(e,stage,im,mode='first',previous='',needs=False):
    b=cv2.imencode('.png',im[:,:,::-1])[1].tobytes()
    a=analyze(e,b,stage,mode,previous,needs)
    assert a['automatic']is False and a['guide'] and a['expected']==len(catalog()[stage]['slots'])
    assert len(a['which'])<=len(catalog()[stage]['slots']) and 0<=a['matched']<=a['proposals']<=48
    if a['state']in ('REVIEW','PERSISTS','CLEARED'):
        assert a['confidence']and a['overlay']and a['part']and a['slot']>0
    if a['state']=='QUIET':assert a['confidence']and a['support']==a['expected']and a['matched']>0
    return a
def real():
    freeze(F/'frozen.json',plan())
    e=boot();counts=Counter();cases=defaultdict(Counter);kinds=defaultdict(Counter);timing=[]
    for i,f in enumerate(fetch('hold')):
        a=send(e,f.stage,f.hi)
        t=f.truth
        timing.append(a['ms'])
        kinds[t.kind][a['state']]+=1
        if t.kind=='normal':
            counts['normal']+=1;counts['alert']+=int(a['state']=='REVIEW')
        else:
            counts['change']+=1
            cases[t.step,t.case]['n']+=1
            if a['state']=='REVIEW':
                group=a['slot']in assigned(f)
                x,y=f.meta['offset'];u,v=f.meta['dimensions']
                left,top,right,bottom=t.box
                inside=left<=x+u*a['x']<right and top<=y+v*a['y']<bottom
                counts['displayed']+=1;counts['correct_group']+=int(group)
                counts['correct_region']+=int(group and inside)
                cases[t.step,t.case]['region']+=int(group and inside)
        if (i+1)%8==0:print('real',i+1,flush=True)
    counts['cases']=len(cases)
    counts['cases_detected']=sum(c['region']>0 for c in cases.values())
    assert counts['change']==8 and counts['normal']==15
    summary=dict(plan=filehash(F/'frozen.json'),counts=dict(counts),outcomes={k:dict(v)for k,v in kinds.items()},
        by_group=[dict(stage=key[0],n=c['n'],located=c['region'])for key,c in cases.items()],
        request_ms=dict(median=int(np.median(timing)),p90=int(np.percentile(timing,90))),automatic=False)
    freeze(F/'real.json',summary)
    print('real held',summary,flush=True)
def suite(k=None):
    assert plan()==rd(F/'frozen.json')
    e=boot()
    count=Counter();focus=Counter();small=Counter()
    names=book37('build')
    for i,stage in enumerate(names):
        src=B80/'output'/(stage+'.json')
        assert rd(B80/'sealed.json')['results'][stage]==filehash(src)
        if not rd(src)['evaluated']:continue
        output=F/'rows'/(stage+'.json')
        parent=ORIGINAL/'rows'/(stage+'.json')
        if not output.exists() and (k is None or i%2==k) and not any(catalog()[stage]['uncertain']) and parent.is_file():
            same=rd(parent);assert same['plan']==filehash(ORIGINAL/'frozen.json')
            freeze(output,dict(plan=filehash(F/'frozen.json'),summary=same['summary'],small=same['small'],record=filehash(parent),automatic=False))
        if not output.exists() and (k is None or i%2==k):
            with np.load(B80/'target'/(stage+'.npz'),allow_pickle=False)as bank:
                change,clean=bank['images']
                a=send(e,stage,change)
                b=send(e,stage,clean)
                slot=int(bank['slot']);mask=bank['removed']
            row=Counter()
            row['n']=1
            def stats(label,r,mask):
                point=False
                if r['state']=='REVIEW':
                    u,v=r['x'],r['y']
                    point=bool(0<=u<1 and 0<=v<1 and mask[int(v*mask.shape[0]),int(u*mask.shape[1])])
                correct=(r['slot']==slot and r['state']=='REVIEW')
                row[label+'_exact']=int(correct)
                row[label+'_located']=int(correct and point)
                row[label+'_wrong']=int(r['state']=='REVIEW'and not correct)
            stats('first',a,mask)
            row['false']=int(b['state']=='REVIEW')
            aa,bb=a,b;mask2=mask
            for m,shot in enumerate([a,b]):
                if shot['state']!='ANGLE':continue
                view=[v for v,(yaw,tilt)in enumerate(VIEWS40)if (int(yaw),int(tilt))==(shot['yaw'],shot['tilt'])]
                assert len(view)==1
                img,truth=inputs(model37(stage),8078009+i*67,view[0],slot if not m else 0)
                trial=send(e,stage,img,'angle')
                row['extra']+=1
                if m:bb=trial
                else:aa=trial;mask2=truth
            stats('after',aa,mask2)
            row['after_false']=int(bb['state']=='REVIEW')
            if aa['state']=='REVIEW':
                # A new user request, not the originally scored negative.
                follow=send(e,stage,clean,'again',aa['part'],aa['basis']=='reference')
                row['clear']=int(follow['state']=='CLEARED' and aa['slot']==slot)
            freeze(output,dict(plan=filehash(F/'frozen.json'),summary=dict(row),small=int(mask.sum())<160,automatic=False))
        if not output.exists():continue
        record=rd(output)
        assert record['plan']==filehash(F/'frozen.json')
        count.update(record['summary'])
        if record['small']:small.update(record['summary'])
        if count['n']%12==0:print('historical renders',count['n'],'pairs processed',flush=True)
    if k is None:
        assert count['n']==91
        freeze(F/'synthetic.json',dict(plan=filehash(F/'frozen.json'),counts=dict(count),small=dict(small),automatic=False))
        print('paired renders',dict(count),'small',dict(small),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='real':real()
    elif sys.argv[1]=='sim':suite(None if len(sys.argv)==2 else int(sys.argv[2]))
