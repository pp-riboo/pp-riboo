"""Will the 45 protocol generalize to the already evaluated 31146 audit?
Record decisions for every photo before computing any change counts. No tuning.
"""
from expected38 import (inputs38,offered38,NS,book37,model37,recovered38,subset38,perf_counter,
    P,np,codes24,sha09,read09,frozen_file,save30,load30,sys)
from vote39 import (confirm39,transfer39,END38,combine_records38,plain38,COMPARE38,VOTE39)
from merge45 import decision45b,network45,identifier45,SAFE45,init38

V48=P/'v48'
PLAN48=V48/'protocol.json'
LOCK48=V48/'sealed.json'
MEASURE48=V48/'report.json'
TESTS48=('past','build')
def protocol48():
    confirm39()
    spec=decision45b()
    return dict(code=codes24('return48 merge45 tally45 vote39 expected38 surface38 verify38 grade38'),
        source=sha09(SAFE45),old=sha09(VOTE39),context=sha09(END38),
        primary=spec['pick'],engines={k:identifier45(v)for k,v in spec['representatives'].items()},
        checks=COMPARE38,automatic=False,scope='Re-use the 31146 simulation and anonymous historical audit for a transfer regression only. Compare all frozen endpoints and the interpolation without selection. Reuse identical inferred cameras and crops in every arm. Release and operating points do not change.',
        privacy='Only numeric rankings, no photo, EXIF, filename or device information. The previous build and past exams are already reported.')
def checker48():
    init38();spec=decision45b()
    return NS(nets={k:network45(q)for k,q in spec['representatives'].items()},
        cuts={k:dict(ordinary=q['metrics']['cad']['cut'],cautious=q['metrics']['cad']['cautious'])
               for k,q in spec['representatives'].items()},primary=spec['pick'])
def apply48(z,machine):
    assert z in TESTS48 and read09(PLAN48)==protocol48()
    src,pics,obs=inputs38(z)
    images=len(pics);keys=np.asarray(src.target)
    tic=perf_counter();memory={};done=np.zeros(images,bool)
    for key in book37(src.book):
        ids=np.flatnonzero(keys==key)
        if not len(ids):continue
        g=model37(key);q=recovered38(z,key)
        assert np.array_equal(q.pop('indices'),ids)
        for j in range(0,len(ids),8):
            s=slice(j,j+8);ix=ids[s]
            r=plain38(transfer39(g,pics[ix],obs['combined'][ix],subset38(q,s),machine))
            for h,v in r.items():
                if h not in memory:memory[h]=np.empty((images,*v.shape[1:]),dtype=v.dtype)
                memory[h][ix]=v
            assert not done[ix].any()
            done[ix]=True
        if done.sum()==len(ids)or done.sum()//100>(done.sum()-len(ids))//100:
            print('responses',z,int(done.sum()),images,round(perf_counter()-tic,1),'s',flush=True)
    assert done.all()
    filename=V48/(z+'.npz')
    data=save30(filename,memory,V48)
    frozen_file(filename.with_suffix('.json'),dict(checksum=data,n=images,plan=sha09(PLAN48)))
def closed48():
    assert read09(PLAN48)==protocol48()
    table={}
    for z in TESTS48:
        meta=V48/(z+'.json')
        m=read09(meta)
        assert m['plan']==sha09(PLAN48)and m['checksum']==sha09(meta.with_suffix('.npz'))
        assert len(offered38(z).target)==m['n']
        table[z]=sha09(meta)
    return table
def records48(z):
    a=V48/(z+'.json')
    forecasts=load30(a.with_suffix('.npz'),read09(a)['checksum'])
    spec=read09(PLAN48)
    return dict(primary=spec['primary'],all=list(spec['engines'])),forecasts,list(offered38(z).target)
def describe48():
    from grade38 import sims38,past38
    from outcome39 import observed39
    assert read09(LOCK48)==closed48()
    results={};reproduced={}
    for z in TESTS48:
        args=records48(z)
        before=observed39(z)
        assert before[2]==args[2]
        # Compare output decisions against the original frozen 39, not its aggregate report alone.
        matched=0
        for key,a in before[1].items():
            if not key.startswith('ordinary+'):continue
            b=args[1][key.replace('ordinary+','v39+',1)]
            if a.dtype.kind=='f':assert np.allclose(a,b,atol=1e-4,equal_nan=True),key
            else:assert np.array_equal(a,b),key
            matched+=1
        assert matched>=10
        reproduced[z]=matched
        results[z]=past38(args)if z=='past'else sims38(z,args)
    frozen_file(MEASURE48,dict(locked=sha09(LOCK48),selection=read09(PLAN48)['primary'],checks=reproduced,**results))
    print('previous exact fields',reproduced,flush=True)
if __name__=='__main__':
    engine=None
    for cmd in sys.argv[1:]:
        if cmd=='prepare':
            assert not LOCK48.exists()
            frozen_file(PLAN48,protocol48())
        elif cmd in TESTS48:
            if engine is None:engine=checker48()
            apply48(cmd,engine)
        elif cmd=='seal':frozen_file(LOCK48,closed48())
        elif cmd=='score':describe48()
        else:raise ValueError(cmd)
