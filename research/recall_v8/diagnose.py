"""Read-only v7 diagnosis; no held-label threshold optimization."""
from common import *
from aggregation import classify
from model import auc

def main():
    setup();p=R/'image_v7/results/lego';d=read(p/'comparison.json');alignments={r['path']:r for r in read(p/'alignments.json')};records=read(p/'records.json');rows=[]
    for f in read(p/'folds.json'):
        c=f['held_out'];b=torch.load(p/f'image-{c}.pt',weights_only=True);a=torch.load(p/f'features-{c}.pt',weights_only=True);cal=classify(b,a['held_calibration_raw'],leave_one_out=True);selfcal=classify(b,a['held_calibration_raw']);rs=[r for r in d['rows'] if r['category']==c];norm=[r['score'] for r in rs if not r['label']];pos=[r['score'] for r in rs if r['label']];calrecords=[r for r in records if r['category']==c and r['role']=='calibration']
        assert len(calrecords)==10
        rows.append({'category':c,'v7_threshold':b['threshold'],'missing_count':len(pos),'v7_hits':sum(r['raw_error'] and r['label'] for r in rs),'missing_score_min':min(pos),'missing_score_median':float(np.median(pos)),'missing_score_max':max(pos),'test_normal_score_median':float(np.median(norm)),'test_normal_score_max':max(norm),'auc':auc([r['label'] for r in rs],[r['score'] for r in rs]),'all_missing_below_threshold':max(pos)<=b['threshold'],'calibration_loo_scores':cal.tolist(),'calibration_self_included_p95':float(torch.quantile(selfcal,.95)),'calibration_self_inclusion_warning':'Diagnostic only. Including each photo in its own normal support is biased and is not the proposed fix.','calibration':[{'path':r['path'],'score':float(s),'alignment_success':alignments[r['path']]['success']} for r,s in zip(calrecords,cal)]})
    ans={'version':'v7 diagnosis','categories':rows,'test_used_for_diagnosis_not_threshold_fitting':True,'can_advance':False};dump(ROOT/'diagnosis.json',ans);print(json.dumps(rows,indent=2),flush=True)
if __name__=='__main__':main()
