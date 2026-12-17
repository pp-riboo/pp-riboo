"""Count visible changes, unsupported alerts, actual linked part groups, and situations the input cannot decide."""
from trial38 import *
from prelabels38 import historical37
from collections import Counter,defaultdict
MEASURES38=S38/'measures.json'
# This table is solely for evaluation. Labels from the earlier text audit describe regions or modules.
# Some are symmetric, and a description of a visible feature cannot determine the physical cause.
MATCH38={(9,1):[21],(10,1):[23],(11,1):[24],(11,2):[25,26],(12,1):[27,28],
         (14,1):[31,32],(16,1):[39,40,41],(16,2):[39,40,41],(17,1):[42,43],
         (19,2):[52,53],(27,1):list(range(54,70)),(40,1):[113,114]}
def rows38(z):
    d=read09(PRED38/(z+'.json'))
    assert d['plan']==sha09(LOCK38)
    memory={};stage=[None]*d['n']
    for target in d['records']:
        record=fetch38(z,target)
        ix=record.pop('rows')
        for j in ix:
            assert stage[j]is None
            stage[j]=target
        for name,values in record.items():
            if name.startswith('instances__'):continue
            if name not in memory:memory[name]=np.zeros((d['n'],*values.shape[1:]),values.dtype)
            memory[name][ix]=values
    assert all(stage)
    return d,memory,stage
def rate38(x,y):
    if not len(x)or not len(y):return None
    a=np.float64(x)[:,None];b=np.float64(y)[None,:]
    return round(float(np.mean((a>b)+.5*(a==b))),5)
def setcounts38(data,ids):
    i=np.asarray(ids,'i')
    return dict(n=len(i),alert=int(data['alert'][i].sum()),tight=int(data['tight'][i].sum()),marked=int(data['marked'][i].sum()),
       visible=int((data['visible'][i]>0).sum()),all_targets_have_support=int((data['supported'][i]==data['expected'][i]).sum()),
       median=None if not len(i)else round(float(np.median(data['confidence'][i,0])),5))
def sims38(z,supplied=None):
    d,outputs,stage=rows38(z)if supplied is None else supplied
    truth=bank37(z,True)
    assert len(stage)==len(truth)
    clean={};errors=[]
    for j,(row,mask)in enumerate(truth):
        assert row['stage']==stage[j]
        if not row['changed']:clean[stage[j],row['photo']]=j
        else:errors.append((j,row,mask))
    ids=list(clean.values())
    assert len(ids)==sum(not q[0]['changed']for q in truth)
    control={}
    for name in d['all']:
        for mode in COMPARE38['placement']:
            variant=name+'+'+mode
            q=branch34(outputs,variant);stats=defaultdict(Counter)
            for j,row,mask in errors:
                i=clean[stage[j],row['photo']]
                evidence=np.unpackbits(mask,axis=1)
                assert evidence.shape==(384,384)and evidence.sum()==row['visible']
                number=q['number'][j];slot=number==row['slot']
                pixel=evidence[q['y'][j],q['x'][j]].astype(bool)&(number>0)
                hit=bool(q['alert'][j]);correct=bool(slot[0]and pixel[0]);pair=not q['alert'][i]
                valid=bool(row['detectable'])
                r=dict(n=1,alert=hit,slot=hit and slot[0],point=hit and pixel[0],both=hit and correct,
                        both_pair=hit and correct and pair,rank_only=correct,pair_order=q['confidence'][j,0]>q['confidence'][i,0],
                        rank_two=bool((slot&pixel).any()),tight=q['tight'][j],tight_correct=q['tight'][j]and correct,
                        marked=q['marked'][j],marked_correct=q['marked'][j]and correct,
                        near_invisible=row['visible']<24)
                def add(key):stats[key].update({k:int(v)for k,v in r.items()})
                what=row['category']
                add(what+'_all')
                if valid:
                    add(what);add('visible')
                    if what=='missing':
                        if row['partial']:add('partial')
                        if row['visible']<350:add('small')
                        if row['proxy']:add('proxy')
                        add('missing_'+stage[j].split('-')[0])
                else:
                    add('excluded')
                    if row['identical']:add('no_signal')
            summary=dict(normal=setcounts38(q,ids),**{k:dict(v)for k,v in stats.items()})
            control[variant]=summary
            if mode=='whole'or name==d['primary']:
                print(z,variant,'clean',summary['normal']['alert'],'/',len(ids),
                   [(k,tuple(summary[k][v]for v in ['n','alert','both','both_pair','marked','marked_correct']))for k in ['missing','color_change']if k in summary],flush=True)
    return control
def past38(supplied=None):
    d,pred,stage=rows38('past')if supplied is None else supplied
    _,history=historical37()
    rows=[r for r in history if r['goal']is not None]
    assert len(rows)==len(stage)==106
    for j,row in enumerate(rows):assert stage[j]=='truck-%02d'%row['goal']
    by_status=defaultdict(list)
    for j,row in enumerate(rows):by_status[row['status']].append(j)
    clean=by_status['single_visible_step'];good=by_status['visible_difference']
    assert len(clean)==56 and len(good)==29
    for j in good:
        r=rows[j];allowed=MATCH38[r['goal'],r['case']]
        item=layout37(stage[j]);ids=[item['rows'][k-1]['uid']for k in allowed]
        assert ids==['T%03d'%v for v in allowed] and set(allowed).issubset(item['added'])
    assert len(by_status['label_scope_mismatch'])==1
    sets={};normal_stages={stage[i]for i in clean}
    for k in d['all']:
        for mode in COMPARE38['placement']:
            key=k+'+'+mode
            q=branch34(pred,key)
            t={name:setcounts38(q,ids)for name,ids in by_status.items()}
            score=q['confidence'][:,0]
            def group38(ids):
                c=Counter()
                for i in ids:
                    row=rows[i]
                    acceptable=MATCH38[row['goal'],row['case']]
                    candidate=q['number'][i]
                    found=candidate[0]in acceptable
                    count=1 if found else 0
                    c.update(dict(n=1,alert=int(q['alert'][i]),hit_if_ranked=count,rank_two=int(any(a in acceptable for a in candidate)),
                        linked=int(q['alert'][i]and found),marked=int(q['marked'][i]),marked_linked=int(q['marked'][i]and found)))
                return dict(c)
            t['text_compatible']=group38(good)
            t['exact_one_reference_in_text']=group38([j for j in good if len(MATCH38[rows[j]['goal'],rows[j]['case']])==1])
            t['at_most_two_references']=group38([j for j in good if len(MATCH38[rows[j]['goal'],rows[j]['case']])<=2])
            t['modules_excluded']=group38([j for j in good if rows[j]['goal']!=27])
            t['visible_vs_normal_auc']=rate38(score[good],score[clean])
            # Compare all eligible photographs from the same stage. No identity can leak into the predictor.
            per_stage={};auc=[];bindings=[]
            for step in sorted({stage[j]for j in good}):
                a=[j for j in good if stage[j]==step];b=[j for j in clean if stage[j]==step]
                per_stage[step]=dict(visible=group38(a),normal=setcounts38(q,b),auc=rate38(score[a],score[b]))
                if step in normal_stages:
                    auc.append(per_stage[step]['auc'])
                    bindings.extend((x,y)for x in a for y in b)
            t['within_stage']=dict(stages=len(auc),macro_auc=round(float(np.mean(auc)),5),
                 pairs=len(bindings),positive_clean=int(sum(bool(q['alert'][a]and not q['alert'][b])for a,b in bindings)),
                 paired_and_related=int(sum(bool(q['alert'][a]and not q['alert'][b]and q['number'][a,0]in MATCH38[rows[a]['goal'],rows[a]['case']])for a,b in bindings)))
            t['by_stage']=per_stage
            if mode=='whole'or k==d['primary']:
                print('past',key,'clean',t['single_visible_step']['alert'],'visible',t['text_compatible'],
                      'within',t['within_stage'],'auc',t['visible_vs_normal_auc'],flush=True)
            sets[key]=t
    return sets
def grade38():
    assert read09(END38)==verifyforecast38()
    main=read09(LOCK38)['primary']
    answers=dict(phase=sha09(END38),main=main,reference=SCORE38,conditions=COMPARE38,control=sims38('control'),build=sims38('build'),past=past38(),
        scope='Known intended stage experiment, no auto-approval. Whole-image search, staged targeting and repeated historical photographs separated. Related region is a text proxy, never exact real pixel accuracy or confirmation of a physically missing part.')
    frozen_file(MEASURES38,answers);print('recorded',main,flush=True)
if __name__=='__main__':grade38()
