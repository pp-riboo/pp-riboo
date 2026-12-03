import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
V12=R/'preservation_v12'

def main():
    setup();out={};pred=read(V12/'results/cycle/cycle_guard_sim-predictions.json');support=read(V12/'results/cycle/cycle_guard_sim-normal-support.json')
    for cat,s in support.items():
        rr=[r for r in pred if r['category']==cat];b=torch.load(V12/'results/cycle'/f'cycle_guard_sim-{cat}.pt',weights_only=True);t=b['threshold'];raw_t=s['center']+s['scale']*float(torch.logit(torch.tensor(t)).clamp(-30,30));normal=[r['raw_map_score'] for r in rr if not r['label']]
        out[cat]={'selected_epoch':b['epoch'],'development':b['development'],'score_threshold':t,'support_center':s['center'],'support_scale':s['scale'],'support_raw_range':[min(s['scores']),max(s['scores'])],'test_normal_raw_range':[min(normal),max(normal)],'equivalent_raw_threshold':raw_t,'normal_above_support_max':sum(x>max(s['scores']) for x in normal),'normal_above_threshold':sum(x>raw_t for x in normal)}
    seeds=[20261128,20261129,20261130];rs=[]
    for s in seeds:
        pp=[r for r in pred if r['category']=='Pig'] if s==seeds[0] else read(V12/'results/replicas'/f'{s}-predictions.json');rs.append(sorted(pp,key=lambda r:r['path']))
    assert all([r['path'] for r in p]==[r['path'] for r in rs[0]] for p in rs)
    scores=np.array([[r['score'] for r in p] for p in rs]);raw=np.array([[r['raw_map_score'] for r in p] for p in rs]);dec=np.array([[r['raw_error'] for r in p] for p in rs]);threshold=np.array([p[0]['threshold'] for p in rs]);common=float(np.median(threshold));dd=scores>common
    result={'v12_category_calibration':out,'pig_initialization':{'seeds':seeds,'thresholds':threshold.tolist(),'mean_raw_score_std':float(raw.std(0).mean()),'mean_calibrated_score_std':float(scores.std(0).mean()),'decision_disagreement_images':int(np.any(dec!=dec[0],axis=0).sum()),'same_threshold_posthoc_disagreement_images':int(np.any(dd!=dd[0],axis=0).sum()),'posthoc_common_threshold':common,'posthoc_common_threshold_is_diagnostic_only':True},'scope':'Existing repeatedly used public tests, diagnostic only. No new labels or data. Support is ten normal photographs per work, not a population guarantee.'}
    dump(ROOT/'results/v12-audit.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
