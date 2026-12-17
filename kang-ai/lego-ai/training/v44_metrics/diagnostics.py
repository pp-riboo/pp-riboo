"""Binary-only evaluation telemetry, independent of the optimization objective."""
import csv
import io
import math
from collections import Counter
import numpy as np
from archive import atomic, digest, require

PROBE_PAIRS = 600
PROBE_VERSION = "first_matched_views_v1"
PART_BINS = ("0-20","21-50","51-100","101-200","201+")
ANGLE_BINS = ("1.25","2.5","3.75","5.0")
FIXED_THRESHOLD = .5

def training_probe(d, plans, n=PROBE_PAIRS):
    """Fixed balanced subset of actual training schedule; early-epoch exposure is tracked."""
    require(n > 0 and n % 2 == 0, "Probe size must be positive and even")
    used_views = set()
    result = []
    for plan in plans:
        for i in plan:
            r = d.rows[i]
            if r['binary_label'] != 'error' or r['reference_dir'] in used_views:
                continue
            normal = d.norm[r['reference_dir']]
            require(normal in plan, "Probe lost its matched normal")
            used_views.add(r['reference_dir'])
            # Alternate which class is assigned to which inference rank.
            result.extend((normal,i) if len(used_views)%2 else (i,normal))
            if len(result) == n:
                require(len(set(result)) == n and set(result) <= set(d.train),
                        "Invalid training probe")
                return result
    raise ValueError("Insufficient unique matched views for fixed training probe")

def probe_info(d, ids):
    return dict(method=PROBE_VERSION,pairs=len(ids),
                sha256=digest([d.rows[i]['sample_id'] for i in ids]),
                labels=dict(Counter(d.rows[i]['binary_label'] for i in ids)),
                stages=len({d.rows[i]['stage'] for i in ids}),
                products=len({d.rows[i]['product_id'] for i in ids}))

def roc_auc(y, score):
    """Mann–Whitney AUC with average ranks for tied scores; None for one class."""
    y=np.asarray(y,dtype=bool); score=np.asarray(score,dtype=np.float64)
    pos=int(y.sum()); neg=len(y)-pos
    if not pos or not neg:
        return None
    order=np.argsort(score,kind='mergesort')
    s=score[order]
    _,start,count=np.unique(s,return_index=True,return_counts=True)
    ranks=np.repeat(start+(count+1)/2.0,count)
    return float((ranks[y[order]].sum()-pos*(pos+1)/2)/(pos*neg))

def confusion(y,p,t):
    pred=p>=t
    pos=int(y.sum()); neg=len(y)-pos
    tp=int(np.count_nonzero(y&pred)); tn=int(np.count_nonzero(~y&~pred))
    fn=pos-tp; fp=neg-tn
    recall=tp/pos if pos else None
    specificity=tn/neg if neg else None
    return dict(threshold=float(t),accuracy=(tp+tn)/len(y) if len(y) else None,
                balanced_accuracy=(recall+specificity)/2 if pos and neg else None,
                error_recall=recall,false_normal=fn/pos if pos else None,
                false_alarm=fp/neg if neg else None,
                tn=tn,fp=fp,fn=fn,tp=tp)

def part_bin(n):
    return next(k for limit,k in zip((20,50,100,200,float('inf')),PART_BINS) if n<=limit)

def summarize(d, preds, logits, threshold):
    """Evaluation-mode unweighted binary BCE + fixed/selected threshold metrics.
    preds and logits are aligned by immutable row ID, not array ordering guesses.
    """
    ids=[i for i,_ in preds]
    require(len(ids)==len(set(ids)) and set(ids)==set(logits),"Diagnostic ID mismatch")
    y=np.asarray([d.rows[i]['binary_label']=='error' for i in ids],dtype=bool)
    p=np.asarray([v for _,v in preds],dtype=np.float64)
    z=np.asarray([logits[i] for i in ids],dtype=np.float64)
    require(np.isfinite(z).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),
            "Invalid diagnostic scores")
    loss=np.logaddexp(0.,np.where(y,-z,z))
    def subset(mask):
        yy,pp,zz,ll=y[mask],p[mask],z[mask],loss[mask]
        pos=int(yy.sum()); neg=len(yy)-pos
        return dict(pairs=len(yy),normal=neg,error=pos,
                    bce=float(ll.mean()) if len(ll) else None,
                    balanced_bce=float((ll[yy].mean()+ll[~yy].mean())/2) if pos and neg else None,
                    roc_auc=roc_auc(yy,zz),
                    at_05=confusion(yy,pp,FIXED_THRESHOLD),
                    at_selected_threshold=confusion(yy,pp,threshold))
    out=subset(np.ones(len(y),dtype=bool))
    parts=np.asarray([part_bin(d.groups[d.rows[i]['stage']]['n']) for i in ids])
    angles=np.asarray([str(round(d.rows[i]['angle'],2)) for i in ids])
    products=np.asarray([d.rows[i]['product_id'] for i in ids])
    targets=np.asarray([('new' if d.rows[i]['target_is_new'] else 'existing')
                        if d.rows[i]['binary_label']=='error' else 'not_applicable' for i in ids])
    out['by_parts']={k:subset(parts==k) for k in PART_BINS}
    out['by_angle']={k:subset(angles==k) for k in ANGLE_BINS}
    out['by_product']={k:subset(products==k) for k in sorted(set(products))}
    # Normal images have no offending target. Report error recall/FNR, not binary
    # accuracy or AUC, for these two error-only groups.
    out['by_target']={}
    for key in ('new','existing'):
        mask=targets==key
        yy,pp=y[mask],p[mask]
        out['by_target'][key]=dict(pairs=len(yy),error=len(yy),normal=0,
            at_05=dict(error_recall=confusion(yy,pp,FIXED_THRESHOLD)['error_recall'],
                       false_normal=confusion(yy,pp,FIXED_THRESHOLD)['false_normal']),
            at_selected_threshold=dict(error_recall=confusion(yy,pp,threshold)['error_recall'],
                                       false_normal=confusion(yy,pp,threshold)['false_normal']))
    return out

def _write_csv(path, fields, rows):
    fp=io.StringIO(newline='')
    w=csv.DictWriter(fp,fieldnames=fields)
    w.writeheader(); w.writerows(rows)
    atomic(path,lambda f:f.write(fp.getvalue().encode('utf-8')))

def write_history(folder,hist):
    """Rebuild atomically on each completed epoch and on resume. Fractions, not percent."""
    fields=['epoch','validation_kind','scope','pairs','normal','error','training_objective',
            'fixed_threshold','selected_threshold','accuracy_at_05','balanced_accuracy_at_05',
            'accuracy_at_selected','balanced_accuracy_at_selected','roc_auc','bce','balanced_bce',
            'seen_probe_pairs','train_seconds','validation_seconds','train_probe_seconds']
    sf=['epoch','validation_kind','scope','group_by','group','pairs','normal','error','threshold_policy',
        'threshold','accuracy','balanced_accuracy','roc_auc','bce','balanced_bce','error_recall',
        'false_normal','false_alarm']
    main=[]; groups=[]
    for h in hist:
        for scope,x in h['diagnostics'].items():
            if scope not in ('train_probe','validation_selection','validation_all'):continue
            main.append(dict(epoch=h['epoch'],validation_kind=h['validation'],scope=scope,pairs=x['pairs'],
                normal=x['normal'],error=x['error'],training_objective=h['loss'] if scope=='train_probe' else None,
                fixed_threshold=FIXED_THRESHOLD,selected_threshold=h['threshold'],
                accuracy_at_05=x['at_05']['accuracy'],balanced_accuracy_at_05=x['at_05']['balanced_accuracy'],
                accuracy_at_selected=x['at_selected_threshold']['accuracy'],
                balanced_accuracy_at_selected=x['at_selected_threshold']['balanced_accuracy'],
                roc_auc=x['roc_auc'],bce=x['bce'],balanced_bce=x['balanced_bce'],
                seen_probe_pairs=x.get('seen_pairs'),train_seconds=h.get('train_seconds'),
                validation_seconds=h.get('validation_seconds'),train_probe_seconds=h.get('train_probe_seconds')))
            for dim in ('by_parts','by_angle','by_target','by_product'):
                for label,g in x[dim].items():
                    for policy in ('at_05','at_selected_threshold'):
                        m=g[policy]
                        groups.append(dict(epoch=h['epoch'],validation_kind=h['validation'],scope=scope,
                            group_by=dim,group=label,pairs=g['pairs'],normal=g['normal'],error=g['error'],
                            threshold_policy=policy,threshold=FIXED_THRESHOLD if policy=='at_05' else h['threshold'],
                            accuracy=m.get('accuracy'),balanced_accuracy=m.get('balanced_accuracy'),
                            roc_auc=g.get('roc_auc'),bce=g.get('bce'),balanced_bce=g.get('balanced_bce'),
                            error_recall=m.get('error_recall'),false_normal=m.get('false_normal'),false_alarm=m.get('false_alarm')))
    _write_csv(folder/'metrics.csv',fields,main)
    _write_csv(folder/'group_metrics.csv',sf,groups)
