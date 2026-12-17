"""Offline scoring of sealed part proposals only. Corporate product codes, camera inputs and image metadata are not used as shortcuts."""
from predict27 import *
ANALYSIS27=S27/'comparisons.json'
LOCK27=S27/'forecasts.json'
def data27(z):
    ref=full24(z)
    if z=='dev':
        root=PAIRS26/z/'mobile'
        signs={n:{(r['photo'],r['slot']):r for r in read09((root/n).with_suffix('.json'))['labels']}for n in ref}
    else:
        assert z=='audit'
        signs={n:{(r['photo'],r['slot']):r for r in read09(S27/'labels'/(n+'.json'))['labels']}for n in ref}
    out=[]
    for n,g in ref.items():
        for j,q in enumerate(g['views']):
            full=read24(z,n,q,'fg')
            maps=read24(z,n,q,'id')
            sat=cv2.integral(cv2.dilate((full>0).astype('u1'),np.ones((7,7),'u1')))
            samples=[]
            for item in q['labels']:
                if item['shape']is None:continue
                r=signs[n][j,item['i']]
                assert r['symbol']==norm26(item['shape'])and r['visible']==item['area']and r['box']==item['box']
                samples.append(dict(**item,part=r['symbol'],fraction=r['observed_fraction'],fit=r['proportional_fit'],
                                    parent=g['rows'][item['i']-1]['origin'],slot=g['rows'][item['i']-1]['canonical']))
            out.append(NS(identity=(n,q['key']),parts=samples,ids=maps,sat=sat,digest=q['frame']))
    assert [r.identity for r in out]==indices27(z)
    return out
def accuracy27(rows):
    if not rows:return dict(n=0)
    keys=['located','located75','iou_mask','mask50','catalog','top1','top3','top6','mask_and_id']
    tally=Counter({k:0 for k in keys})
    for r in rows:tally.update({k:r[k]for k in keys})
    tally['iou_mask']=round(tally['iou_mask'],6)
    result=dict(n=len(rows),**tally)
    for key in keys:result[key+'_rate']=round(result[key]/len(rows),6)
    result['conditional']=round(tally['top1']/max(1,tally['located']),6)
    byclass=defaultdict(list)
    for r in rows:byclass[r['shape']].append(int(r['top1']))
    result['designs']=len(byclass)
    result['macro']=round(float(np.mean([np.mean(x)for x in byclass.values()])),6)
    return result
def group27(rows,key):
    parts=defaultdict(list)
    for r in rows:parts[r[key]].append(r)
    return {k:accuracy27(x)for k,x in sorted(parts.items())}
def summarize27(rows,counts):
    slices=dict(all=rows,small=[r for r in rows if r['area']<350],
        large=[r for r in rows if r['area']>=350],low=[r for r in rows if r['fraction']<.4],
        medium=[r for r in rows if .4<=r['fraction']<.7],high=[r for r in rows if r['fraction']>=.7],
        seen=[r for r in rows if r['seen']],unseen=[r for r in rows if not r['seen']],
        stable=[r for r in rows if r['fit']>=.8 and .10<=r['fraction']<=1.35])
    ans={k:accuracy27(r)for k,r in slices.items()}
    count=sum(counts,Counter())
    return dict(**ans,totals=dict(count),by_origin=group27(rows,'origin'),by_scene=group27(rows,'scene'),by_design=group27(rows,'shape'),
        off_per_frame=round(count['off']/len(counts),5),proposals_per_frame=round(count['choices']/len(counts),5))
def match27(frame,tab,region,index,manual=None):
    parts=frame.parts
    proposals=tab['boxes'][region]
    labels=tab['keys']if manual is None else manual
    a=sparse_iou25(parts,proposals)
    ii,jj=associate25(a);matched={k:l for k,l in zip(ii,jj,strict=True)}
    rows=[]
    for j,q in enumerate(parts):
        y=q['part']
        rec=dict(id=[index,q['i']],scene=frame.identity[0],origin=q['parent'],slot=q['slot'],area=q['area'],fraction=q['fraction'],fit=q['fit'],shape=y,
           seen=y in list26('train'),catalog=y in labels,located=False,located75=False,iou_mask=0.,mask50=False,proposal=-1)
        if j in matched:
            b=int(matched[j]);k=region.start+b
            box=proposals[b]
            m=unmask27(tab,k)
            true=frame.ids[slices27(box)]==q['i']
            overlap=int((m&true).sum())
            iou=overlap/max(1,int(m.sum())+q['area']-overlap)
            rec.update(located=True,located75=bool(a[j,b]>=.75),iou_mask=round(iou,7),mask50=bool(iou>=.50),proposal=k)
        rows.append(rec)
    support=Counter(n=1,all=len(parts),hit=len(ii),choices=len(proposals),
       small=sum(r['area']<350 for r in rows),tiny=sum(r['area']<350 and r['located']for r in rows),
       off=empty25(frame.sat,proposals),duplicates=int((a>=.5).any(axis=0).sum()-len(jj)))
    return rows,support
def ranked27(rows,labels,top):
    out=[]
    for r in rows:
        obs=r['proposal']
        rank=[labels[x]for x in top[obs]]if obs>=0 else []
        success=r['shape']in rank[:1]
        out.append(dict(**r,top1=success,top3=r['shape']in rank[:3],top6=r['shape']in rank[:6],mask_and_id=success and r['mask50'],ranked=rank))
    return out
def attach27(memo,gt,mode,cut):
    assert memo.meta['digests']==[r.digest for r in gt]
    tab=dict(memo.table,keys=memo.meta['names'])
    rows=[];counts=[]
    for i,(frame,idx)in enumerate(zip(gt,table27(memo,mode,cut),strict=True)):
        q,c=match27(frame,tab,idx,i)
        rows.extend(q);counts.append(c)
    return rows,counts
def options27(v):
    yield 'center',.35,'common'
    yield 'center',.45,'common'
    if v=='v21':yield 'base',.35,'whole_previous'
    for how in ('masked','blended','with_prior'):yield 'center',.35,how
def key27(v,framing='center',cut=.35,how='common'):
    return f'{v}-{framing}-{cut:.2f}-{how}'
def evaluate27(z,v,gt):
    memo=forecasts27(z,v)
    prev=None
    res={};separate={}
    for mode,cut,how in options27(v):
        if prev!=(mode,cut):fixed,qty=attach27(memo,gt,mode,cut);prev=(mode,cut)
        ranking=scoremix27(memo.table,memo.meta['model']['score'],how)
        top=np.argsort(-ranking,kind='stable')[:,:6]
        rows=ranked27(fixed,memo.meta['names'],top)
        key=key27(v,mode,cut,how)
        u=summarize27(rows,qty);a=u['all']
        res[key]=u
        separate[key]=rows
        print(z,key,len(rows),a['located'],a['top1'],a['top3'],a['mask_and_id'],'partly visible',u['low']['top1'],'outside',u['totals'].get('off',0),flush=True)
    return res,separate
def paired27(q,r):
    assert [i['id']for i in q]==[j['id']for j in r]
    # One label set may recur across multiple cameras and scenes. Group by its original isolated subject.
    df={}
    for key in ('located','top1','mask_and_id','top3'):
        d=defaultdict(list)
        for m,n in zip(q,r,strict=True):
            assert (m['origin'],m['slot'])==(n['origin'],n['slot'])
            d[m['origin']].append(int(n[key])-int(m[key]))
        pairs=list(d.values())
        total=np.array([len(x)for x in pairs])
        diff=np.array([sum(x)for x in pairs])
        rng=np.random.default_rng(87225)
        choices=rng.integers(len(pairs),size=(10000,len(pairs)))
        dist=diff[choices].sum(1)/total[choices].sum(1)
        df[key]=dict(subjects=len(pairs),gains=sum(x.count(1)for x in pairs),losses=sum(x.count(-1)for x in pairs),
            change=round(float(diff.sum()/total.sum()),6),interval=np.quantile(dist,[.025,.975]).round(6).tolist(),
            by_origin={k:[sum(t),len(t)]for k,t in d.items()})
    return df
def verdict27(z):
    p=setup_load27()
    if z=='audit':
        assert sha09(FROZEN27)==read09(LOCK27)['decision']
        assert read09(LOCK27)['forecasts']==sealed27('audit')
        assert (S27/'labels'/'complete.json').is_file()
    gt=data27(z)
    measures={};by_model={}
    for name in NAMES27:
        rep,data=evaluate27(z,name,gt)
        measures.update(rep);by_model.update(data)
    chosen=key27(p['chosen'])
    comparisons={k:paired27(v,by_model[chosen])for k,v in by_model.items()if k!=chosen and k.endswith('common')}
    report=dict(settings=sha09(SENSOR27),forecasts=sealed27(z),split=z,labels=sha09(MAP24/(z+'.json')),selected=chosen,pairs=comparisons,
            scores=measures,code=codes24('score27'),warning='Serial views and composited scenes share subjects. Shape tags from a fixed geometric proxy with partial coverage. Outside-background counts are lower bounds. No measured missing part or approval accuracy.')
    path=S27/z/'results.json'
    frozen_file(path,report)
    if z=='dev':
        assert len(gt)==260
        issues=consistency27(report)
        # Freeze one alternative only for subsequent guide retrieval. The main open-reader metrics never use a trained design prior.
        candid=[key27(p['chosen'],how=k) for k in ('common','masked','blended','with_prior')]
        def utility(k):
            r=measures[k];a=r['all']
            return .40*a['top1_rate']+.30*a['macro']+.15*a['top3_rate']+.15*r['low']['top1_rate']
        best=max(candid,key=utility)
        frozen_file(FROZEN27,dict(settings=sha09(SENSOR27),code=codes24('score27'),dev=sha09(path),main=chosen,
                  extra_for_guide=best,weights={k:round(utility(k),8)for k in candid},checks=issues,auto_approval=False))
        print('frozen',read09(FROZEN27)['extra_for_guide'],issues,flush=True)
def consistency27(report):
    references={'v21':prior25()['score'],'v25':learned25()['choice']['dev']}
    for k in ARMS26:references[k]=history26(k)['choice']['location']
    agreement={}
    for k,prior in references.items():
        for cut in (.35,.45):
            truth=next(z for z in prior['table']if z['cut']==cut)['sparse']['values']
            new=report['scores'][key27(k,cut=cut)]['totals']
            delta={a:new.get(a,0)-truth[a]for a in ('n','all','hit','choices','small','tiny','off')}
            # Same batching and scores. A small drift is allowed for a reloaded BF16 decoder.
            assert delta['n']==delta['all']==delta['small']==0 and max(map(abs,delta.values()))<=12
            agreement[key27(k,cut=cut)]=delta
    return agreement
def sealed27(z):
    return {v:sha09(path27(z,v)/'forecast.json')for v in NAMES27}
def lock27():
    assert sha09(SENSOR27)==read09(FROZEN27)['settings']
    for k in NAMES27:forecasts27('audit',k)
    frozen_file(LOCK27,dict(decision=sha09(FROZEN27),forecasts=sealed27('audit'),rule=codes24('score27')))
    print('all predictions checked and sealed without part labels',flush=True)
if __name__=='__main__':
    for z in sys.argv[1:]:
        if z=='seal':lock27()
        elif z in ('dev','audit'):verdict27(z)
        else:raise ValueError('unknown evaluation role')
