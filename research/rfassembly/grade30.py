"""Development-only choice of a pose refiner. A guidance recommendation is never an assembly approval."""
from predict30 import *
from grading29 import *
METHODS30=['local','first','boundary','selected']
TARGET30=dict(goal='If valid require <15 degrees and silhouette IoU >=0.75. Strict also requires mean reprojection under 8 pixels at 384 resolution. Tight requires <10 degrees, IoU>=.85 and under 4 pixels.',
    select='0.33 tight + 0.33 strict + .20 valid + .14 exp(-mean reprojection/4) averaged across subjects. No selection by withheld results.',
    guide='Report the broadest fixed development display threshold with n>=30, observed strict success >=.91 and one-sided Wilson lower bound >=.84. This is a pose recommendation only; repeated photos violate independent trials. Never certify physical assembly or approval.',
    cuts=[.62,.66,.70,.74,.78,.82,.86,.90,.94],methods=METHODS30)
def choices30(original,refined,method):
    if method=='local':
        return NS(rot=original['rot'][:,0],t=original['t'][:,0],score=original['score'][:,0],
           display=original['dice'][:,0]*.72+.19*original['score'][:,0]+.09*(1.-original['hidden'][:,0]))
    q=sort30(refined,method)
    a=q.signals[:,0]
    # Competing rotations with comparable image agreement reduce our willingness to show an overlay.
    turn=np.sum(q.rot[:,0:1]*q.rot,axis=(2,3))
    distant=turn<1.+2.*np.cos(np.deg2rad(29))
    all_signals=q.signals[:,:,0]+.40*original['score'][np.arange(len(q.rot))[:,None],q.order]
    gap=all_signals[:,0]-np.where(distant,all_signals,-10.).max(1)
    margin=np.clip(gap/.13,0.,1.)
    display=.55*a[:,1]+.20*np.clip((a[:,2]+.16)/.43,0.,1.)+.16*np.clip(a[:,3]/.55,0.,1.)+.09*margin
    return NS(rot=q.rot[:,0],t=q.t[:,0],score=q.score[:,0],display=display)
def utility30(q):
    return .33*q['tight']+.33*q['strict']+.20*q['valid']+.14*math.exp(-q['px']/4.)
def overall30(items):
    macro=np.mean([np.mean([utility30(q)for q in rows])for rows in items.values()])
    joined=[x for a in items.values()for x in a]
    return dict(metrics=stats29(joined),subjects={k:stats29(arr)for k,arr in items.items()},macro=round(float(macro),7))
def display30(rows,cut):
    cases=[q for q in rows if q['display']>=cut]
    hits=sum(q['strict']for q in cases)
    z=1.6448536269514722;n=max(1,len(cases))
    p=hits/n
    low=(p+z**2/(2*n)-z*math.sqrt((p*(1.-p)+z**2/(4*n))/n))/(1.+z**2/n)
    return dict(cut=cut,shown=len(cases),strict=hits,valid=sum(q['valid']for q in cases),
         share=round(len(cases)/len(rows),6),conditional=round(p,6),lower=round(low,6),meet=n>=30 and p>=.91 and low>=.84)
def display_table30(by_subject):
    pool=[r for values in by_subject.values()for r in values]
    return [display30(pool,threshold)for threshold in TARGET30['cuts']]
def pair30(old,new):
    def count(k):
        vals={n:[int(r[k])-int(s[k])for r,s in zip(new[n],old[n],strict=True)]for n in new}
        d=np.int64([sum(q)for q in vals.values()]);b=np.int64([len(q)for q in vals.values()])
        sel=np.random.default_rng(SEED30).integers(len(d),size=(10000,len(d)))
        diff=d[sel].sum(1)/b[sel].sum(1)
        return dict(gain=sum(x.count(1)for x in vals.values()),lost=sum(x.count(-1)for x in vals.values()),
            rate=round(float(d.sum()/b.sum()),6),scene_interval=np.quantile(diff,[.025,.975]).round(6).tolist())
    return {k:count(k)for k in ('tight','strict','valid')}
def qualify30(z):
    if z=='audit':
        assert (S29/'camera-forecasts.json').is_file()and read09(FIXED30)['protocol']==TARGET30
        assert read09(S29/'camera-forecasts.json')['ribbons']==sha09(FITROOT30/'audit.json')
    else:assert z=='dev'
    summaries={k:{}for k in METHODS30}
    tic=perf_counter()
    for n in roots29(z):
        g=world29(n)
        large=initial_read29(z,n);fine=outputs30(z,n)
        policies={m:choices30(large,fine,m)for m in METHODS30}
        trial={m:[]for m in policies}
        for j,(q,fg) in enumerate(fresh_grade29(z,n,g)):
            r={}
            for k,answer in policies.items():
                a,t=answer.rot[j],answer.t[j]
                sig=(a.tobytes(),t.tobytes())
                if sig not in r:
                    u=raster29(g,a,t,384)>=0
                    r[sig]=camera_metrics29(q,g,a,t,fg,u)
                trial[k].append(dict(**r[sig],j=j,display=round(float(answer.display[j]),7)))
        for k,v in trial.items():summaries[k][n]=v
        print(z,'trial',n,[(k,sum(x['strict']for x in v),sum(x['tight']for x in v))for k,v in trial.items()],int(perf_counter()-tic),'s',flush=True)
    metrics={k:overall30(q)for k,q in summaries.items()}
    for k,row in metrics.items():
        t=row['metrics'];print(k,row['macro'],[t[tok]for tok in ('valid','strict','tight','flip')],t['px'],flush=True)
    if z=='dev':
        key=max(METHODS30,key=lambda k:metrics[k]['macro'])
        displays=display_table30(summaries[key])
        candidate=next((h for h in displays if h['meet']),None)
        frozen_file(FIXED30,dict(rules=sha09(FITROOT30/'design.json'),fit=sha09(FITROOT30/'dev.json'),protocol=TARGET30,selected=key,
            enrollment=displays,presentation=candidate,approval=False,rule=codes24('grade30 grading29')))
    else:key=read09(FIXED30)['selected']
    print('route on development',key,'recommended display',read09(FIXED30)['presentation'],flush=True)
    threshold=read09(FIXED30)['presentation']
    table=display_table30(summaries[key])
    outcome=next((r for r in table if threshold and r['cut']==threshold['cut']),None)
    item=dict(inputs=sha09(FITROOT30/(z+'.json')),method=sha09(FIXED30),choices=summaries,metrics=metrics,selected=key,presentation=outcome,
          score_differences=pair30(summaries['local'],summaries[key]),scope='poses of an expected model from an anonymous RGB query; no installation labels')
    frozen_file(S30/(z+'-scores.json'),item)
if __name__=='__main__':
    for z in sys.argv[1:]:qualify30(z)
