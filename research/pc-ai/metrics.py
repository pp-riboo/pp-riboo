"""Do not drop abstentions. Input: JSON list or JSONL. error = 0 or 1."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
def summarize(rows):
    y=np.array([r['error'] for r in rows])
    if set(y)!={0,1}:raise ValueError('two classes required')
    state=np.array([r['state'] for r in rows])
    positive=np.isin(state,['REVIEW','PERSISTS'])
    negative=np.isin(state,['QUIET','CLEARED'])
    withheld=~(positive|negative)
    err=y==1;ok=y==0
    out=dict(n=len(y),recall=positive[err].mean(),false_alarm=positive[ok].mean(),
        abstain=withheld.mean(),abstain_error=withheld[err].mean(),abstain_normal=withheld[ok].mean(),
        balanced_all=(positive[err].mean()+negative[ok].mean())/2)
    if all(r.get('pre_guard_score') is not None for r in rows):
        n=err.sum();scores=[r['pre_guard_score'] for r in rows]
        if not np.isfinite(scores).all():raise ValueError('nonfinite score')
        out['auc_pre_guard']=(rankdata(scores)[err].sum()-n*(n+1)/2)/(n*ok.sum())
    if all('ms' in r for r in rows):
        times=[r['ms'] for r in rows]
        out.update(mean_ms=np.mean(times),median_ms=np.median(times),p95_ms=np.percentile(times,95))
    return out
if __name__=='__main__':
    s=Path(sys.argv[1]).read_text(encoding='utf8')
    print(json.dumps(summarize(json.loads(s) if s.strip().startswith('[') else [json.loads(l) for l in s.splitlines()]),indent=2))
