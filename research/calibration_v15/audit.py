import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *

def main():
    rows=read(R/'reference_v14/results/aligned/roi_support-ensemble-matched-predictions.json');out={}
    for cat in ['Pig','Elephant']:
        pp=[r for r in rows if r['category']==cat and r['label']];nn=[r for r in rows if r['category']==cat and not r['label']];maxnormal=max(r['score'] for r in nn);threshold=pp[0]['threshold'];recover=[r for r in pp if not r['raw_error'] and r['score']>maxnormal]
        out[cat]={'missing':len(pp),'hits':sum(r['raw_error'] for r in pp),'threshold':threshold,'max_test_normal_score':maxnormal,'missed_but_above_all_test_normals':len(recover),'missing_overlapping_test_normal_range':sum(r['score']<=maxnormal for r in pp),'unregistered_missing':sum(not r['registration_success'] for r in pp),'missed_rows':[{'path':r['path'],'score':r['score'],'threshold_margin':r['score']-threshold,'registration_success':r['registration_success']} for r in pp if not r['raw_error']]}
    dump(ROOT/'results/v14-diagnosis.json',{'by_category':out,'scope':'Posthoc diagnostic of reused test only; the test-normal maximum is never used as an operating threshold or training parameter.'});print(json.dumps({k:{n:v for n,v in d.items() if n!='missed_rows'} for k,d in out.items()}),flush=True)
if __name__=='__main__':main()
