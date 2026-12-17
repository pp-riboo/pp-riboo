"""Unconditioned normal controls. Fix the legacy proposal index before measurement, retaining prior sealed outputs."""
from bench81 import *
from target41 import orient41
BENCH=V/'regression/unconditional'
def predict(e,key,pair):
    first=runone(e,pair[0],key)
    chosen=first.response['suggested']
    healthy=runone(e,pair[1],key,chosen)
    return first,healthy
def outcome(y,uid,mask=None):
    p=y.get('point')
    pixel=bool(p and mask is not None and mask[min(383,int(p[1]*384)),min(383,int(p[0]*384))])
    exact=bool(y['suggested']and y['suggested']==uid)
    return dict(exact=int(exact),pixel=int(pixel),both=int(pixel and exact),review=int(bool(y['suggested'])),
            estimate=y['estimated_support'],target=y['expected'],status=y['status'])
def report(e,stage,i):
    path=B80/'target'/(stage+'.npz')
    file=B80/'output'/(stage+'.json')
    assert rd(B80/'sealed.json')['results'][stage]==filehash(file)
    ref=rd(file)
    if not ref['evaluated']:return dict(evaluated=False)
    with np.load(path,allow_pickle=False)as t:pair=t['images']
    first,healthy=predict(e,stage,pair)
    primary=first.response
    after=healthy.response
    st=after41(primary,after)
    if st=='SIGNAL_CLEARED_ONLY' and after['status']!='NO_ALERT':st='POSITION_UNVERIFIED'
    # The slot is used only to construct the follow-up test photograph and score predictions.
    with np.load(path,allow_pickle=False)as t:
        slot=int(t['slot']);mask=t['removed']
    uid=registry47()[stage]['slots'][slot-1]
    data=dict(evaluated=True,small=int(mask.sum())<160)
    # A recheck is allowed to remember a slot. A standalone clean-negative control may not.
    baseline=camera_notice(healthy.s,healthy.before,None,None,e)
    clean=camera_notice(healthy.s,healthy.final,healthy.act,None,e)
    assert baseline['suggested']==ref['again']['suggested'] and clean['suggested']==after['suggested']
    for name,y,photos in [('previous',ref['first'],baseline),('current',primary,clean)]:
        check=ref['recheck']if name=='previous'else st
        at=outcome(y,uid,mask)
        data[name]=dict(exact=at['exact'],both=at['both'],pixel=at['pixel'],clear=int(at['exact']and check=='SIGNAL_CLEARED_ONLY'),alerts=at['review'],false=int(bool(photos['suggested'])))
        count=0
        for k,frame in enumerate((y,photos)):
            m=mask if not k else None
            if need(frame):
                count+=1
                if name=='current':
                    from device81 import next_angle81
                    angle=next_angle81(healthy if k else first,stage)
                    x,m=inputs(model37(stage),8078009+i*67,angle,slot if not k else 0)
                    frame=runone(e,x,stage).response
                else:
                    part='again'if k else'first'
                    archive=B80/'rephoto/claims'/(stage+'.json')
                    assert filehash(archive)==rd(B80/'rephoto/sealed.json')['claims'][stage]
                    answer=rd(archive)[part]
                    assert answer['used']
                    if k==0:assert answer['proposal']==frame['view']
                    frame=answer['out']
                    with np.load(B80/'rephoto/targets'/(stage+'-'+part+'.npz'),allow_pickle=False)as f:m=f['mask']
            if k:data[name]['follow_false']=int(bool(frame['suggested']))
            else:
                changed=outcome(frame,uid,m)
                for key in ['both','exact','pixel','review']:data[name]['follow_'+key]=changed[key]
        data[name]['extra']=count
    return data
def run():
    e=start();names=book37('build');assert len(names)==96
    rows={}
    t=time.monotonic()
    for i,k in enumerate(names):
        p=BENCH/'per-stage'/(k+'.json')
        if not p.exists():freeze(p,report(e,k,i))
        q=rd(p)
        if q['evaluated']:rows[k]=q
        if i%8==0:print('manual',i+1,'of',len(names),'elapsed',round(time.monotonic()-t),'s',flush=True)
    stats={}
    for key,values in [('all',list(rows.values())),('small',[x for x in rows.values()if x['small']])]:
        stats[key]=dict(n=len(values))
        for label in ['previous','current']:
            a=Counter()
            for x in values:a.update(x[label])
            stats[key][label]=dict(a)
    assert stats['all']['n']==91 and stats['all']['previous']['exact']==68
    freeze(BENCH/'paired.json',dict(plan=filehash(BENCH/'design.json'),summary=stats))
    print('paired',stats,flush=True)

if __name__=='__main__':
    verified()
    freeze(BENCH/'design.json',dict(settings=DESIGN,revision='For both models use the unconditioned normal proposal for an independent normal photo. Use the device missing-coverage angle for the 81 requests. Same generation seeds. Do not update any model or threshold.',code=src('bench81','paired81','decision81')))
    run()
