"""One held evaluation after all families/policies are locked; no parameter updates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from calibration import *

def main():
    setup();out=ROOT/'results';c=Cache()
    if (out/'evaluation-started.json').exists():raise RuntimeError('Held evaluation preserved; no iterative test tuning')
    locks={}
    for family in ['v15','v16']:
        folder=out/family;read(folder/'complete.json');lock=read(folder/'locked.json');assert lock['protocol_sha256']==sha(ROOT/'protocol.json') and lock['decisions_sha256']==sha(folder/'decisions.json') and lock['history_sha256']==sha(folder/'selection-history.json')
        for name,value in lock['checkpoints'].items():assert sha(folder/name)==value
        locks[family]=sha(folder/'locked.json')
    dump(out/'evaluation-started.json',{'source_sha256':sha(Path(__file__)),'training_locks':locks,'parameters_frozen_before_first_outer_test_scoring':True});all_results={}
    for family in ['v15','v16']:
        folder=out/family;_,raw,registry=feature_source(family);result={};variances={}
        for policy,decisions in read(folder/'decisions.json').items():
            routes={str(seed):[] for seed in SEEDS};routes['ensemble']=[]
            for held,d in decisions.items():
                ids=c.ids(held,'test');members=[torch.load(folder/m['checkpoint'],weights_only=True) for m in d['members']]
                for key,models in [(str(seed),[b]) for seed,b in zip(SEEDS,members)]+[('ensemble',members)]:
                    ss=scores(models,raw[ids],policy);zz=torch.stack([logits(b,raw[ids],b['normal_features']) for b in models]).mean(0)
                    for i,s,z in zip(ids,ss,zz):r=c.rows[i];routes[key].append({'path':r['path'],'category':held,'label':r['label'],'score':float(s),'raw_logit':float(z),'threshold':d['threshold'],'raw_error':bool(s>d['threshold']),'registration_success':registry[r['path']]['new_success'],'can_advance':False})
            for key,pred in routes.items():dump(folder/f'{policy}-{key}-predictions.json',pred);result[f'{policy}-{key}']=summarize17(pred)
            ss=np.array([[r['score'] for r in routes[str(seed)]] for seed in SEEDS]);dd=np.array([[r['raw_error'] for r in routes[str(seed)]] for seed in SEEDS]);variances[policy]={'mean_score_std':float(ss.std(0).mean()),'disagreement_images':int(np.any(dd!=dd[0],axis=0).sum())};m=result[policy+'-ensemble'];print('RESULT',family,policy,'hits',m['hits'],'FP',m['false_alarms'],'bywork',{cat:(r['hits'],r['false_alarms']) for cat,r in m['by_category'].items()},flush=True)
        dump(folder/'metrics.json',result);dump(folder/'variance.json',variances);all_results[family]=result
    dump(out/'evaluation-complete.json',{'families':2,'policies_per_family':3,'held_images':154,'same_historical_test_reused':True,'no_updates_after_test_scoring':True})
if __name__=='__main__':main()
