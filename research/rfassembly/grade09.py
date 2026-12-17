"""Post-lock aggregate metrics and paired controls. Keep derived cases out of independent photo counts."""
from sources09 import *
from outside09 import sim9,lad9
from decision09 import sealed9,projection9
from occlusion09 import varied_real,varied_mesh,load_meta
from variants09 import blind
from align09 import scenes
from data09 import names9
def prediction(name,version):
    if version in ('08','08B'):
        d=read09(D9/f'{name}-previous.json')
        if version=='08B':
            d['review']=d['review_b'];d['retake']=d['retake_b']
        d['margin']=np.float64(d['score'])-np.float64(d['threshold'])
        dim=32
    else:
        d=read09(D9/f'{name}-{version}-prediction.json');dim=48
    return {**{k:np.asarray(v) for k,v in d.items()},'size':dim}
def localization(p,truth):
    n=p['size']
    k=p['peak'];h,w=truth.shape[1:]
    assert h==w==384
    locs=p.get('top',k[:,None])
    mask=truth.reshape(-1,16,24,16,24).max((2,4))
    idx=np.arange(len(truth))[:,None]
    pk=mask[idx,(locs//n)*16//n,(locs%n)*16//n]>0
    exact=truth[np.arange(len(k)),(2*(k//n)+1)*192//n,(2*(k%n)+1)*192//n]>0
    return pk[:,0],exact,pk.any(1)
def ranknine(a,b):
    if not len(a) or not len(b):return None
    delta=a[:,None]-b[None]
    return round(float(((delta>0).sum()+.5*(delta==0).sum())/delta.size),5)
def metric(p,y,sel,loc=None,parts=None,hidden=False):
    a=p['review'];r=p['retake']
    assert len(a)==len(y) and not (a&r).any()
    pos=(y==1)&sel;neg=(y==0)&sel;cover=(y==2)&sel
    d=dict(positive=int(pos.sum()),negative=int(neg.sum()),tp=int(a[pos].sum()),fp=int(a[neg].sum()),
           positive_retake=int(r[pos].sum()),negative_retake=int(r[neg].sum()),
           auc=ranknine(p['margin'][pos],p['margin'][neg]))
    if hidden:
        return dict(pairs=int(neg.sum()),normal_false=int(a[neg].sum()),removed_alert_no_evidence=int(a[pos].sum()),
            recheck=int(r[neg].sum()),unverified=int((~r&~a&neg).sum()))
    if cover.any():
        d.update(cover=int(cover.sum()),cover_fp=int(a[cover].sum()),cover_retake=int(r[cover].sum()))
    if loc is not None:
        hit,exact,top=loc
        d.update(grid=int((a&hit&pos).sum()),point=int((a&exact&pos).sum()),peak=int((hit&pos).sum()))
        if 'top' in p:d.update(three_regions=int((top&pos).sum()))
    if parts is not None:
        target,design=parts
        correct=p['instance']==target
        d.update(instance=int((a&pos&correct).sum()),design=int((a&pos&design).sum()),
             rank1=int((pos&correct).sum()),rank3=int((pos&(p['rank']==target[:,None]).any(1)).sum()))
    return d
def true_camera():
    images,rows=scenes('test')
    ground=np.array([np.zeros((384,384),'uint8') if r[4] is None else r[4] for r in rows])
    y=np.array([r[2] for r in rows]);cat=np.array([r[3] for r in rows])
    result={};legacy=read09(D9/'historical.json')
    for version in ['08','08B','3d','dual','photo']:
        p=prediction('test',version);loc=localization(p,ground)
        d={c:metric(p,y,(cat==c if c!='all' else y>=0),loc) for c in ('all','Pig','Elephant')}
        d['same_detected']={k:int((np.array(legacy['old'+k])&(y==1)&p['review']).sum()) for k in ('5','6')}
        past=prediction('test','08')['review']
        d['paired_vs_08']=dict(both=int((past&p['review']&(y==1)).sum()),gained=int((~past&p['review']&(y==1)).sum()),
                       lost=int((past&~p['review']&(y==1)).sum()))
        result[version]=d
    previous=read09(A/'metrics08.json')['results']['relative']['all']
    d=result['08']['all']
    assert (d['tp'],d['fp'],d['grid'],d['point'])==tuple(previous[k] for k in ['tp','fp','localized','center_inside'])
    return result
def practical(name):
    if name=='test-partial':ims,rows=varied_real('test')
    else:ims,rows=blind('test')
    m=load_meta(name)[0]
    assert all((a['kind'],a['label'],a['pair'])==(b['kind'],b['label'],b['pair']) for a,b in zip(m,rows))
    y=np.array([r['label'] for r in rows]);k=np.array([r['kind'] for r in rows])
    f=np.array([r['visible'] if r['visible'] is not None else -1. for r in rows])
    gt=np.array([r['gt'] for r in rows])
    out={}
    for version in ('08','08B','3d','dual','photo'):
        p=prediction(name,version);loc=localization(p,gt)
        show=(f>=.05)|(y==0)
        d={typ:metric(p,y,show&((k==typ) if typ!='all' else (y>=0)),loc) for typ in ['all','partial','crop']}
        if name=='test-blind':
            d['partly_visible']=metric(p,y,(y==1)&(f>=.05)&(f<=.85),loc)
            d['mostly_visible']=metric(p,y,(y==1)&(f>.85),loc)
            hidden=(y==1)&(f<.05)
            d['obscured']=dict(images=int(hidden.sum()),alerts_without_sufficient_evidence=int(p['review'][hidden].sum()),
                        retake=int(p['retake'][hidden].sum()))
        else:
            assert np.all(y[::2]==0) and np.all(y[1::2]==1)
            d['both_right']=int((p['review'][1::2]&~p['review'][::2]).sum())
            d['same_view_margin_higher']=int((p['margin'][1::2]>p['margin'][::2]).sum())
        out[version]=d
    f=f[y==1]
    return dict(visible_fraction=np.quantile(f,[0,.1,.5,.9,1]).round(4).tolist(),results=out)
def part_trials():
    info=[];gt=[];names=[]
    for j,name in enumerate(names9('test','pose')):
        table=projection9(name)
        ims,r=varied_mesh('test',j)
        assert all(table[a['target']-1]==a['design'] for a in r)
        info.extend(r);gt.extend(a['gt'] for a in r);names.extend([table]*len(r))
        assert all(np.array_equal(ims[g],ims[g+1]) for g in range(0,len(r),2) if r[g]['kind']=='hidden')
    gt=np.stack(gt)
    y=np.array([a['label'] for a in info]);target=np.array([a['target'] for a in info])
    typ=np.array([a['kind'] for a in info]);cat=np.array([a['category'] for a in info])
    truck=np.array([c.startswith('truck') for c in cat])
    assert len(info)==1280 and truck.sum()==512
    groups={'31146':truck,'shapes':~truck}
    groups.update({c:cat==c for c in sorted(set(cat[truck]))})
    out={}
    for mode in ('pose','fixed'):
        p=prediction('cad',mode)
        loc=localization(p,gt)
        design=np.array([0<i<=len(t) and t[i-1]==r['design'] for i,t,r in zip(p['instance'],names,info)])
        side=out[mode]={}
        for group,sel in groups.items():
            d=side[group]={}
            for kind in ['clear','partial','crop','hidden']:
                use=sel&(typ==kind)
                r=metric(p,y,use,loc,(target,design),kind=='hidden')
                ix=np.where(use&(y==0))[0]
                before=p['review'][ix+1];ok=~p['review'][ix]
                correct=p['instance'][ix+1]==target[ix+1]
                if kind=='hidden':
                    r['score_max_abs_diff']=float(np.abs(p['score'][ix]-p['score'][ix+1]).max())
                    r['different_decisions']=int((p['review'][ix]!=p['review'][ix+1]).sum())
                    r['different_ids']=int((p['instance'][ix]!=p['instance'][ix+1]).sum())
                    assert not r['different_decisions']
                else:
                    r['alert_bad_only']=int((before&ok).sum())
                    r['correct_part_bad_only']=int((before&ok&correct).sum())
                    r['positive_ranked_higher']=int((p['score'][ix+1]>p['score'][ix]).sum())
                    # Reacquire with an unobstructed view, first without repair, then with repair.
                    untouched=ix-{'clear':0,'partial':2,'crop':4}[kind]
                    assert (typ[untouched]=='clear').all() and np.array_equal(target[untouched],target[ix])
                    same=(before&correct&p['review'][untouched+1]&(p['instance'][untouched+1]==target[ix]))
                    r['retake_same_missing_id']=int(same.sum())
                    r['then_quiet_after_repair']=int((same&~p['review'][untouched]).sum())
                    r['still_alert_after_repair']=int((before&p['review'][untouched]).sum())
                d[kind]=r
        out[mode]['active_visibility']=np.quantile([r['visible'] for r in info if r['kind'] in ['crop','partial']],[0,.1,.5,.9,1]).round(4).tolist()
    return out
def outside_metrics():
    out={}
    rows=read09(D9/'external-plan.json')['rows']
    y=np.array([r['fault'] for r in rows])
    bg=np.array([r['clutter'] for r in rows])
    model=np.array([r['model'] for r in rows])
    sel={'all':y>=0,'clutter':bg,'no_clutter':~bg,**{'model'+str(k):model==k for k in (2,3,4)}}
    for name,methods in [('pixie',['08','08B','3d']),('pixfull',['3d'])]:
        out[name]={v:{k:metric(prediction(name,v),y,q) for k,q in sel.items()} for v in methods}
    ims,bank,rows=lad9()
    y=np.array([r['fault'] for r in rows]);angle=np.array([r['angle'] for r in rows])
    out['lad']={v:{k:metric(prediction('lad',v),y,angle==k if k!='all' else y>=0)
          for k in ['all',*sorted(set(angle))]} for v in ['08','08B','photo']}
    ims,groups,rows=sim9()
    gt=np.stack([r['mask'] for r in rows])
    y=np.array([r['label'] for r in rows]);vis=gt.max((1,2))>0
    p=prediction('simheld','3d')
    loc=localization(p,gt)
    out['sim']={c:metric(p,y,((np.array(groups)==c) if c!='all' else (y>=0)),loc) for c in ['all','Gorilla','Cat']}
    out['sim']['unmarked']=int(((y==1)&~vis).sum())
    return out
def evaluate9():
    sealed9();cv2.setNumThreads(1)
    out=dict(protocol=sha09(D9/'sealed.json'),real=true_camera(),masks=read09(D9/'historical.json')['masks'],
             paired=practical('test-partial'),blind=practical('test-blind'),cad=part_trials(),external=outside_metrics())
    for k in ('3d','dual','photo'):
        print(k,out['real'][k]['all'],out['paired']['results'][k]['all'],flush=True)
        r=out['real'][k]['all']
        gates=dict(mask=out['masks']['f1']>=read09(A/'checks06.json')['real_segmentation']['f1'],recall=r['tp']>10,
              clean=r['fp']<=2,cover=r['cover_fp']<=1,grid=r['grid']>=5,point=r['point']>=3)
        out['real'][k].update(gates=gates,passed=all(gates.values()))
    out.update(automatic_approval=False,deployed=False)
    path=A/'metrics09.json'
    if path.exists():assert read09(path)==out
    else:save09(path,out)
if __name__=='__main__':evaluate9()
