"""Fixed stratified validation. Keep each sample on its full-evaluation GPU."""
from collections import Counter
from random import Random
from archive import require, LABELS, HOLD, digest

KEYS = ('base', *sorted(HOLD))
PER_RANK = 100
PERIOD = 5
TOP_K = 5

def quotas(rows, ids):
    counts=Counter(rows[i]['label'] for i in ids)
    exact={k:PER_RANK*counts[k]/len(ids) for k in LABELS}
    result={k:int(n) for k,n in exact.items()}
    for k in sorted(LABELS,key=lambda k:(result[k]-exact[k],k))[:PER_RANK-sum(result.values())]:
        result[k]+=1
    require(sum(result.values())==PER_RANK and all(0<result[k]<=counts[k] for k in LABELS),'Invalid validation quotas')
    return result

def fixed_validation(d,seed=42):
    rng=Random(seed)
    quick={}
    for key in KEYS:
        ids=d.val[key]
        by_rank=[[],[]]
        stages=Counter()
        for rank in range(2):
            local=ids[rank::2]
            counts=quotas(d.rows,local)
            # Spread the subset over construction stages and different error instances.
            states=Counter()
            for label in sorted(LABELS,key=counts.get):
                remaining=[i for i in local if d.rows[i]['label']==label]
                rng.shuffle(remaining)
                for _ in range(counts[label]):
                    i=min(remaining,key=lambda j:(stages[d.rows[j]['stage']],states[d.rows[j]['state_id']]))
                    remaining.remove(i)
                    stages[d.rows[i]['stage']]+=1
                    states[d.rows[i]['state_id']]+=1
                    by_rank[rank].append(i)
            rng.shuffle(by_rank[rank])
        subset=[i for pair in zip(*by_rank) for i in pair]
        require(len(subset)==len(set(subset))==2*PER_RANK,'Invalid quick split')
        for rank in range(2):
            require(set(subset[rank::2])<=set(ids[rank::2]),'Validation cache ownership changed')
        quick[key]=subset
    require(sum(len(d.val[k]) for k in KEYS)==3398,'Expected full split')
    require(not set(d.train).intersection(i for group in quick.values() for i in group),'Training leakage')
    return quick

def validation_info(d,quick):
    return dict(quick_pairs=600,full_pairs=3398,full_period=PERIOD,finalists=TOP_K,
        products={k:dict(labels=dict(Counter(d.rows[i]['label'] for i in ids)),
            stages=len({d.rows[i]['stage'] for i in ids})) for k,ids in quick.items()},
        subset_sha256=digest({k:[d.rows[i]['sample_id'] for i in v] for k,v in quick.items()}))

def rank_key(entry):
    fp,fn=entry['false_alarm'],entry['false_normal']
    return (-(max(fp,fn)+.25*(fp+fn)),entry['macro_f1'],-fp,-entry['epoch'])
