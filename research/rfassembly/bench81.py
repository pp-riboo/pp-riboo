"""Regression on synthetic paired controls. Reference views are always predictions, never oracle cameras."""
from decision81 import *
from fit81 import eval_sim
from metric39 import truth39,choices39,fetch39
from guide41 import after41
from books37 import book37
from rephoto80 import inputs
from map55 import expected55
BENCH=V/'regression'
B80=P/'v80/31146'
DESIGN=dict(rule='Frozen v39 vs v81 on the complete pre-existing v80 31146 visible-removal bank, plus 75 reserved OMR assemblies for the local verifier only. No test selection. Reuse an additional synthetic view only if no warning and the status requests another view or estimated support is partial. A second photo does not transform a warning into an approval.',
 metrics='Report an exact added occurrence separately from an actual pixel in the projected missing region. Compare clean false reviews, triggered captures, and same-site signal clearance in corrected renders. OMR groups have an independent decoder benchmark. No personal imagery. No evaluation-driven parameter choice.',
 control=filehash(B80/'sealed.json'),source=filehash(D/'frozen.json')if (D/'frozen.json').exists()else None,
 automatic=False)
def need(y):return not y['suggested']and(y['status']=='RETAKE'or y['estimated_support']<y['expected'])
def omr():
    e=start()
    counts=[]
    for i in range(len(choices39()['test'])):
        r=fetch39('test',i)
        s=NS(lo=r,hi=r,context=colors35(r),i=i)
        old=forward39(e.model,r,s.context)
        new=forward39(e.extra if e.extra is not None else e.model,r,s.context)
        from metric39 import measure39,basic35
        v=fuse(old,new,e.mix)
        first=basic35(old);second=basic35(v)
        labs=truth39('test',i)
        counts.append((measure39('test',i,first,labs),measure39('test',i,second,labs)))
    from fit81 import sim_summary
    score={k:sim_summary([s for q in counts for s in q[j]],e.gate['ordinary'])for j,k in enumerate(('frozen','trained'))}
    freeze(BENCH/'omr.json',dict(design=filehash(BENCH/'design.json'),assemblies=len(counts),stats=score))
    print('OMR',len(counts),score,flush=True)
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
    for name,y,photos in [('previous',ref['first'],ref['again']),('current',primary,after)]:
        check=ref['recheck']if name=='previous'else st
        at=outcome(y,uid,mask)
        data[name]=dict(exact=at['exact'],both=at['both'],pixel=at['pixel'],clear=int(at['exact']and check=='SIGNAL_CLEARED_ONLY'),alerts=at['review'],false=int(bool(photos['suggested'])))
        count=0
        for k,frame in enumerate((y,photos)):
            m=mask if not k else None
            if need(frame):
                count+=1
                if name=='current':
                    x,m=inputs(model37(stage),8078009+i*67,int(frame['view']),slot if not k else 0)
                    frame=runone(e,x,stage).response
                else:
                    part='again'if k else'first'
                    archive=B80/'rephoto/claims'/(stage+'.json')
                    assert filehash(archive)==rd(B80/'rephoto/sealed.json')['claims'][stage]
                    answer=rd(archive)[part]
                    assert answer['used'] and answer['proposal']==frame['view']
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
    freeze(BENCH/'design.json',dict(settings=DESIGN,code=src('bench81','decision81')))
    for test in sys.argv[1:]:{'omr':omr,'paired':run}[test]()
