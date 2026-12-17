"""One threshold per model. No product ID, mask or camera angle is needed at inference."""
import math
import numpy as np
from archive import require, digest
from validation import KEYS

def metrics(rows,preds,threshold=.5):
    tn=fp=fn=tp=0
    for i,p in preds:
        require(math.isfinite(p) and 0<=p<=1,'Invalid probability')
        if rows[i]['binary_label']=='error':
            if p>=threshold:tp+=1
            else:fn+=1
        elif p>=threshold:fp+=1
        else:tn+=1
    n=tn+fp+fn+tp
    require(n>0 and tp+fn>0 and tn+fp>0,'Missing class in score group')
    return dict(pairs=n,accuracy=(tp+tn)/n,macro_f1=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),
                false_normal=fn/(fn+tp),false_alarm=fp/(fp+tn),
                balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)),tn=tn,fp=fp,fn=fn,tp=tp)

def describe(rows,preds,threshold=.5):
    m=metrics(rows,preds,threshold)
    m['by_angle']={}
    for a in (1.25,2.5,3.75,5.):
        v=[x for x in preds if rows[x[0]]['angle']==a]
        if len({rows[i]['binary_label'] for i,_ in v})==2:
            m['by_angle'][str(a)]=metrics(rows,v,threshold)
    m['miss_by_error']={}
    for k in ('missing','wrong_position','wrong_rotation'):
        scores=[p for i,p in preds if rows[i]['label']==k]
        if scores:m['miss_by_error'][k]=sum(p<threshold for p in scores)/len(scores)
    return m

def aggregate(rows,groups,threshold):
    scores={('31153' if k=='base' else k):metrics(rows,groups[k],threshold) for k in KEYS}
    means={k:sum(m[k] for m in scores.values())/len(scores) for k in
           ('accuracy','macro_f1','balanced_accuracy','false_normal','false_alarm')}
    return dict(**means,pairs=sum(m['pairs'] for m in scores.values()),products=scores)

def split_stages(d):
    cal=set()
    for k in KEYS:
        stages=sorted({d.rows[i]['stage'] for i in d.val[k]},key=lambda s:digest(('v44',s)))
        cal.update(stages[::3])
    return cal

def choose(rows,groups):
    grid=np.arange(5,96,dtype='float64')/100
    fp=[];fn=[]
    for group in groups.values():
        for label,out in (('normal',fp),('error',fn)):
            scores=np.array([p for i,p in group if rows[i]['binary_label']==label])
            require(len(scores)>0 and np.isfinite(scores).all(),'Invalid calibration subset')
            out.append(((scores[:,None]>=grid) if label=='normal' else (scores[:,None]<grid)).mean(0))
    a,b=np.mean(fp,0),np.mean(fn,0)
    # Penalize both directions. Do not trade the entire recall for a lower false alarm rate.
    cost=np.maximum(a,b)+.25*(a+b)
    j=min(range(len(grid)),key=lambda j:(cost[j],a[j],abs(grid[j]-.5)))
    return float(grid[j])

def assess(d,preds):
    cal=split_stages(d)
    tune={k:[x for x in preds[k] if d.rows[x[0]]['stage'] in cal] for k in KEYS}
    check={k:[x for x in preds[k] if d.rows[x[0]]['stage'] not in cal] for k in KEYS}
    t=choose(d.rows,tune)
    return dict(**aggregate(d.rows,check,t),threshold=t,
                calibration=aggregate(d.rows,tune,t),all_at_05=aggregate(d.rows,preds,.5),
                all_at_threshold=aggregate(d.rows,preds,t))

def selection_detail(d,preds,t):
    split=split_stages(d)
    rows=[x for k in KEYS for x in preds[k] if d.rows[x[0]]['stage'] not in split]
    return describe(d.rows,rows,t)

def review_previous(d,path,out):
    import json
    from archive import write
    if not path.is_file():return
    try:
        old=json.loads(path.read_bytes())
        probs={x['sample_id']:float(x['error_probability']) for x in old}
        expected={d.rows[i]['sample_id'] for k in KEYS for i in d.val[k]}
        if len(old)!=len(expected) or set(probs)!=expected:raise ValueError('validation IDs differ')
        preds={k:[(i,probs[d.rows[i]['sample_id']]) for i in d.val[k]] for k in KEYS}
        report=assess(d,preds)
        split=split_stages(d)
        check={k:[x for x in preds[k] if d.rows[x[0]]['stage'] not in split] for k in KEYS}
        report['selection_at_05']=aggregate(d.rows,check,.5)
        report['selection_pooled']=selection_detail(d,preds,report['threshold'])
        write(out,report)
        print('[V4.3 THRESHOLD REVIEW]',out,report['threshold'],'alarm',report['false_alarm'],'miss',report['false_normal'])
        return report
    except (OSError,KeyError,ValueError,TypeError) as exc:
        print('[SKIP V4.3 REVIEW]',exc)

