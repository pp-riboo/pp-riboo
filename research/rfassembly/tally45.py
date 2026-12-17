"""Evaluate on 44 with the same operating point as the synthetic development bank.
The development decision is made without any evaluation photos or labels.
"""
from bundles44 import *
from metric39 import load39,metric39,forward39,basic35,colors35
from vote39 import recover39,readlog39,stamp39,EXAM39,confirm39
from collections import defaultdict
import torch

ROOT45=P/'v45'
RUBRIC45=dict(allowed_shift='Choose only on registered and perturbed development views of four independent modules, plus the two old synthetic development banks. New weight candidates are evaluated at their development cut on 515 synthetic normals. Also report them at the unchanged 39 cut. There is no calibration or optimization on real audit photos.',
    criteria='Compared to the selected 39 snapshot on development, admit at most 5 fewer visible exact slots overall, at most 4 fewer previous omissions, 2 fewer structural errors, 3 fewer small and 3 fewer partial, at most 7.5% errors in each synthetic normal bank. Physical development normals cannot lose more than 3 additional alarms for either angle class. Require >=4 additional paired successes across the two camera types with no individual regression larger than 3, and composite gain >=0.003. Keep the baseline if none qualify.',
    real='A hit requires the top alert to use a reliably transferred reference slot with at least twelve added projected pixels and to point inside a changed portion belonging to it. A paired success additionally needs a usable normal prediction without an alarm on that very same input under its earlier reference. No error types or single-part omissions inferred from this protocol.',
    internal='Dominant overlap if at least half of the interpretable missing pixels lie above the existing assembly. Slots are called small below 90 pixels. Tallies for observed-brick classification count repeated poses separately.',
    automatic=False)
def basis45():
    confirm39()
    w=readlog39()['chosen']['promising']
    assert stamp39(w)==read09(EXAM39)['model']
    return w
def shape45():
    return recover39(basis45()).eval()
def model_input45(v):
    return {k:v[k]for k in ('pixels','area','number','box','index','lengths')}
@lru_cache(14)
def real_mask45(src):
    rows=dataset44('dev')[src]['views']
    masks=np.zeros((len(rows),384,384),bool)
    for i,r in enumerate(rows):masks[i,48:336]=cv2.resize(read24('dev',src,r,'fg'),(384,288),interpolation=cv2.INTER_AREA)>127
    return masks
def dev45():
    q={};info=open_index44('dev')
    for k,r in info.items():
        stem=chunk44('dev',r['source'],r['reference'])
        labels=files44(stem)['targets']
        data=model_input45(region44('dev',k))
        index=read09(stem.with_suffix('.json'))
        assert index['checksums']['targets']==sha09(labels)
        with np.load(labels,allow_pickle=False)as f:added=f['add']
        q[k]=NS(inputs=data,context=colors35(data),change=added,old_mask=real_mask45(r['source']),source=r['source'],target=r['reference'])
    return q
@torch.inference_mode()
def forecast45(net,data,method='neighbor'):
    result={}
    for k,f in data.items():
        r=f.inputs;assert set(r)=={'pixels','area','number','box','index','lengths'}
        out=forward39(net,r,f.context,method)
        pred=basic35(out)
        result[k]={a:pred[a]for a in ['confidence','number','x','y','available','score_vector']}
    return result
def eval_frame45(p,q,index,change,mask,cut):
    valid=bool(p['available'][index])
    nominal=bool(q['available'][index])
    evidence=float(p['confidence'][index,0])
    clean=float(q['confidence'][index,0])
    correct=int(p['number'][index,0]);x=int(p['x'][index,0]);y=int(p['y'][index,0])
    counts=np.bincount(change.ravel(),minlength=256)
    counts[0]=0
    known=counts>=CONFIG44['valid_pixels']
    total=int(counts[known].sum())
    inner=known[change]&mask
    binary=evidence>=cut
    hit=bool(known[correct]and change[y,x]==correct)
    scores=p['score_vector'][index]
    seen=scores>=0.
    slots=known&seen
    return dict(positive=int(total>0),available=int(valid),paired_input=int(nominal),alarm=int(binary),
            exact=int(hit and binary),ranking=int(hit),slot=int(known[correct]and binary),
            normal_fp=int(clean>=cut),paired=int(hit and binary and nominal and clean<cut),
            ordered=int(valid and nominal and evidence>clean),
            internal=int(total>0 and 2*inner.sum()>=total),
            changed=int(known.sum()),supported=int(slots.sum()),recognized=int((slots&(scores>=cut)).sum()),
            small=int((known&(counts<90)).sum()),small_rec=int((known&(counts<90)&(scores>=cut)).sum()))
def aggregate45(data,outs,cut,which=(0,1)):
    info={}
    for column in which:
        clean=Counter();pending=Counter();inside=Counter();outside=Counter();lost=Counter();by_goal=defaultdict(Counter)
        for key,row in data.items():
            p=outs[key]
            if row.source!=row.target:continue
            valid=p['available'][column::2];values=p['confidence'][column::2,0]
            assert not row.change.any() and len(values)==len(row.change)
            clean.update(n=len(values),available=int(valid.sum()),false=int((values>=cut).sum()))
        for key,row in data.items():
            if row.source==row.target:continue
            p=outs[key]
            q=outs[row.source+'-'+row.source]
            assert p['confidence'].shape==q['confidence'].shape==(2*len(row.change),2)
            for i,change in enumerate(row.change):
                d=eval_frame45(p,q,2*i+column,change,row.old_mask[i],cut)
                if not d['positive']:
                    lost.update(n=1,alert=d['alarm'])
                    continue
                pending.update(d);by_goal[row.target].update(d)
                (inside if d['internal']else outside).update(d)
        info['fixed'if column==0 else'perturbed']=dict(normal=dict(clean),pending=dict(pending),dominated=dict(inside),
             exposed=dict(outside),no_proxy=dict(lost),families={k:dict(v)for k,v in by_goal.items()})
    return info
def value45(physical,cad):
    v=[]
    for values in physical.values():
        a=values['pending'];n=values['normal'];hard=values['dominated']
        v.append((.44*a['paired']+.20*a['exact']+.08*a['ordered'])/max(a['positive'],1)+
                 .15*a['recognized']/max(a['changed'],1)+.13*hard.get('paired',0)/max(hard.get('positive',0),1)-
                 1.3*n['false']/n['n'])
    return round(.54*float(np.mean(v))+.46*cad['objective'],7)
def qualifies45(before,after):
    old=before['cad']['dev'];new=after['cad']['dev']
    keeps={k:new[k]['strict']>=old[k]['strict']-v for k,v in
           dict(visible=5,prior=4,structure=2,small=3,partial=3).items()}
    for k in ['clean_old','clean_new']:keeps[k]=new[k]['fp']<=.075*new[k]['n']
    delta=0
    for s in ['fixed','perturbed']:
        a,b=before['real'][s],after['real'][s]
        diff=b['pending']['paired']-a['pending']['paired']
        delta+=diff
        keeps[s+'_paired']=diff>=-3
        keeps[s+'_normal']=b['normal']['false']<=a['normal']['false']+3
    keeps.update(total_gain=delta>=4,merit=after['merit']>=before['merit']+.003)
    return [name for name,b in keeps.items()if not b]
def compute45(net,synthetic,physical,oldcut):
    net.eval()
    m=metric39(net,synthetic)
    output=forecast45(net,physical)
    q=aggregate45(physical,output,m['cut'])
    ident=hashlib.sha256()
    for k,d in sorted(output.items()):
        for name,a in sorted(d.items()):ident.update(a.tobytes())
    stable=q if m['cut']==oldcut else aggregate45(physical,output,oldcut)
    return dict(real=q,cad=m,merit=value45(q,m),unchanged_cut=stable,predictions=ident.hexdigest())
def brief45(d):
    out=[d['merit'],round(d['cad']['cut'],4),d['cad']['dev']['visible']['strict']]
    for k in ('fixed','perturbed'):
        a=d['real'][k]
        out+=[a['pending']['positive'],a['pending']['exact'],a['pending']['paired'],a['normal']['false']]
    return out
def smoke45():
    init38();net=shape45()
    real=dev45();synthetic=load39()
    report=compute45(net,synthetic,real,basis45()['metrics']['cut'])
    assert report['cad']==basis45()['metrics']
    print('dev baseline 39',brief45(report),flush=True)
    print('pending',report['real']['perturbed']['pending'],'inside',report['real']['perturbed']['dominated'],flush=True)
if __name__=='__main__':smoke45()
