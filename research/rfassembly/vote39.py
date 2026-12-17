"""Record all placement-verifier predictions before reading any new product labels."""
from fit39 import *
from grade38 import (rows38,MEASURES38,END38,guard38,layout37,confidence34,book37,model37,
    inputs38,recovered38,COHORT38,plain38,combine_records38,branch34)
from surface38 import global38
from verify38 import engines38
from choose35 import setting35,unite35
from aligned35 import CTRL35
from policy34 import SELECT34
from trial38 import COMPARE38
from prelabels38 import ready38
VOTES39=S39/'responses'
LOCK_POLICY39=dict(test='Only the 75 new products are a first product evaluation here. Development uses 40 older omission and 37 new changed products. Compare all arms on the same cameras. Report two-sided paired differences and product bootstrap with 4000 samples and fixed seed.',
    channels='Include the original 35 setting with its original color threshold. For the controlled comparison use the same old behind network with threshold re-estimated from both development sets. Only the locked qualification rule chooses a candidate. Existing detectors remain intact.',
    secondary='Use previously seen real 31146 crops and 31146 simulations only as transfer diagnostics. Keep their typed groups and the same coarsely audited regions as 38. Never estimate thresholds there. Individual photos, keys and metadata are never written.',
    approval=False)
def rules39():
    selected=read09(RELOAD39)
    assert selected['history']==sha09(LOG39)
    decisions=readlog39()['chosen']
    assert selected['roles']=={k:stamp39(v)for k,v in options39().items()}
    return dict(training=sha09(RELOAD39),model=stamp39(decisions['promising']),candidate=stamp39(decisions['challenger']),
         earlier=sha09(SEAL35),camera=sha09(RULE39),partition=sha09(RANK39),protocol=LOCK_POLICY39,
         methods=codes24('vote39 outcome39 fit39 regions39 render39 metric39 surface38 verify38 grade38 expected38'))
def freeze39():
    assert not (FRAME39/'test.json').exists()
    frozen_file(EXAM39,rules39())
    print('decision and study frozen',flush=True)
def confirm39():
    assert read09(EXAM39)==rules39()
def machine39():
    confirm39();init38()
    specs=options39()
    weights={v:recover39(data)for v,data in specs.items()}
    cuts={v:{k:spec['metrics'][k]for k in ['cut','cautious']}for v,spec in specs.items()}
    cuts={k:dict(ordinary=x['cut'],cautious=x['cautious'])for k,x in cuts.items()}
    leader=next(k for k,v in specs.items()if stamp39(v)==read09(EXAM39)['model'])
    opponent=next(k for k,v in specs.items()if stamp39(v)==read09(EXAM39)['candidate'])
    return NS(nets=weights,info=specs,cuts=cuts,primary=leader,opponent=opponent)
def faces39(item):
    return {k:item[k]for k in ['confidence','x','y','number']}
def original39(g,photos,pose,region,context,dev):
    tag=dev.primary
    if dev.full:
        coarse=global38(g,photos,pose,dev.net,dev.head)
        global_score=branch34(coarse,dev.rule)
        if tag=='refocused':return faces39(global_score)
    phase,what=tag.split('-')[-2:]
    net=dev.parts[phase,what]
    if what=='behind':
        fine=forward39(net,region,context,'neighbor'if tag.startswith(('combined','neighbor'))else 'aware')
    else:
        from surface38 import direct38
        which='neighbor'if tag.startswith(('combined','neighbor'))else 'color'
        fine=direct38(net,False,context,region,256)[which]
    if tag.startswith('combined-'):
        from localize35 import nominate35
        score,on=unite35(global_score,fine)
        xy=[np.where(on,fine[k],coarse[k])for k in ('x','y')]
        return faces39(nominate35(score,*xy))
    return faces39(basic35(fine))
def baseline39(g,photos,pose,region,context,dev):
    if dev.primary=='previous':
        from verify38 import original38
        coarse=global38(g,photos,original38(pose),dev.net,dev.head)
        return faces39(branch34(coarse,read09(SELECT34)['chosen']['color']))
    return original39(g,photos,pose,region,context,dev)
def reserve_vote39(machine):
    old=setting35('color')[0]
    spec=engines38([old])
    started=perf_counter();record={};signature=sha09(BASE39/'test.json')
    for i,row in enumerate(choices39()['test']):
        path=VOTES39/'test'/('%04d.npz'%i)
        meta=path.with_suffix('.json')
        if not meta.exists():
            g=assembly32(row)
            local=fetch39('test',i);support=colors35(local)
            after={}
            for key,net in machine.nets.items():
                unit=forward39(net,local,support)
                after[key]=faces39(basic35(unit))
            after['as35']=baseline39(g,pictures39('test',i),cameras39('test',i),local,support,spec)
            if old=='neighbor-'+parent39()+'-behind':
                assert all(np.array_equal(after['as35'][k],v)for k,v in after['initial'].items())
            digest=save30(path,plain38(after),S39)
            frozen_file(meta,dict(protocol=sha09(EXAM39),cameras=signature,n=len(local['lengths']),hash=digest))
        d=read09(meta)
        assert d['protocol']==sha09(EXAM39)and d['cameras']==signature and sha09(path)==d['hash']
        record[str(i)]=sha09(meta)
        if i==0 or (i+1)%15==0:print('75 unseen products',i+1,int(perf_counter()-started),'s',flush=True)
    other={k:setting35('color',k)[1]for k in ['ordinary','cautious']}
    frozen_file(VOTES39/'test.json',dict(protocol=sha09(EXAM39),choices=record,operating={**machine.cuts,'as35':other},
             reference=old,selected=machine.primary,challenger=machine.opponent))
def transfer39(g,rgb,obs,q,checker):
    from surface38 import details38,direct38
    width=max(256,g.count+1)
    patch=details38(g,rgb,obs,q)
    support=colors35(patch,width)
    reliability=confidence34(q)
    decisions={}
    for name,net in checker.nets.items():
        detail=direct38(net,True,support,patch,width)['neighbor']
        risk=dict(**detail,agreement=support['agreement'])
        for h in COMPARE38['placement']:
            decisions[name+'+'+h]=guard38(g,name,detail['confidence'],risk,reliability,detail['x'],detail['y'],checker.cuts[name],h=='last')
    return decisions
def transfer_vote39(z,checker):
    assert z in ['build','past']and END38.exists()
    task,photos,obs=inputs38(z)
    responses={};elapsed=perf_counter()
    for num,key in enumerate(book37(task.book)):
        ids=np.flatnonzero(np.asarray(task.target)==key)
        if not len(ids):continue
        out=VOTES39/z/(key+'.npz');mark=out.with_suffix('.json')
        if not mark.is_file():
            g=model37(key)
            pose=recovered38(z,key);assert np.array_equal(ids,pose.pop('indices'))
            tables=[]
            for bound in range(0,len(ids),8):
                s=slice(bound,bound+8);j=ids[s]
                tables.append(transfer39(g,photos[j],obs['combined'][j],subset38(pose,s),checker))
            payload=plain38(combine_records38(tables))
            h=save30(out,dict(rows=ids,**payload),S39)
            frozen_file(mark,dict(source=sha09(END38),method=sha09(EXAM39),hash=h))
        confirm=read09(mark)
        assert confirm['source']==sha09(END38)and confirm['method']==sha09(EXAM39)and sha09(out)==confirm['hash']
        responses[key]=sha09(mark)
        if len(responses)==1 or len(responses)%24==0:print('transfer check',z,len(responses),int(perf_counter()-elapsed),'s',flush=True)
    frozen_file(VOTES39/(z+'.json'),dict(protocol=sha09(EXAM39),n=len(photos),choices=responses,operating=checker.cuts,
           selected=checker.primary,challenger=checker.opponent))
def fingerprints39():
    confirm39()
    packet={}
    for z in ('test','build','past'):
        file=VOTES39/(z+'.json');doc=read09(file)
        assert doc['protocol']==sha09(EXAM39)
        assert len(doc['choices'])=={'test':75,'build':96,'past':26}[z]
        for key,signature in doc['choices'].items():
            leaf=('%04d'%int(key))if z=='test'else key
            meta=VOTES39/z/(leaf+'.json')
            assert sha09(meta)==signature and read09(meta)['hash']==sha09(meta.with_suffix('.npz'))
        packet[z]=sha09(file)
    return dict(algorithm=sha09(EXAM39),files=packet)
def seal39():
    frozen_file(VOTE39,fingerprints39())
    print('all numerical predictions certified',flush=True)
if __name__=='__main__':
    machine=None
    for x in sys.argv[1:]:
        if x=='freeze':freeze39()
        elif x=='certify':seal39()
        elif x in ['test','build','past']:
            if machine is None:machine=machine39()
            if x=='test':reserve_vote39(machine)
            else:transfer_vote39(x,machine)
        else:raise ValueError('unknown phase')
