import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from crossfit import *

def main():
    setup();c=Cache();by={r['path']:i for i,r in enumerate(c.rows)};v15={r['path']:r for r in read(R/'calibration_v15/results/expanded/ensemble-predictions.json')};v16={r['path']:r for r in read(R/'robust_v16/results/multiscale/ensemble-predictions.json')};decisions=read(R/'robust_v16/results/multiscale/decisions.json');f=torch.load(R/'robust_v16/cache/aligned-features.pt',weights_only=True);raw=torch.cat([f['all'],f['roi'],f['small']],1);report={}
    for cat in c.cats:
        rows=[r for r in v16.values() if r['category']==cat];normal=[r['score'] for r in rows if not r['label']];lost=[r for r in rows if r['label'] and v15[r['path']]['raw_error'] and not r['raw_error']];fp=[r for r in rows if not r['label'] and r['raw_error']];evidence=[]
        for r in fp:
            i=by[r['path']];contrib=[]
            for member in decisions[cat]['members']:
                b=torch.load(R/'robust_v16/results/multiscale'/member['checkpoint'],weights_only=True);z=transform(raw[i:i+1],b['normal_features'],b['pooled_scale'],b['scale'])[0].double();v=z*b['weight'];contrib.append([float(v[:54].sum()),float(v[54:163].sum()),float(v[163:].sum()),float(b['bias'])])
            evidence.append({'path':r['path'],'was_v15_false_alarm':v15[r['path']]['raw_error'],'score':r['score'],'threshold':r['threshold'],'mean_raw_logit_contribution_global_roi_small_bias':np.mean(contrib,axis=0).tolist()})
        report[cat]={'v15_hits':sum(r['label'] and v15[r['path']]['raw_error'] for r in rows),'v16_hits':sum(r['label'] and r['raw_error'] for r in rows),'v15_false_alarms':sum(not r['label'] and v15[r['path']]['raw_error'] for r in rows),'v16_false_alarms':len(fp),'lost_hits':len(lost),'lost_above_all_v16_test_normals':sum(r['score']>max(normal) for r in lost),'v16_missed_above_all_test_normals':sum(r['label'] and not r['raw_error'] and r['score']>max(normal) for r in rows),'false_alarm_evidence':evidence}
    registry={r['path']:r for r in read(R/'calibration_v15/results/aligned-records.json')};bank={}
    for cat in c.cats:
        ids=c.ids(cat,'fit');accepted=[i for i in ids if registry[c.rows[i]['path']]['new_success']];selfpairs=[]
        for i in accepted:
            for ref in registry[c.rows[i]['path']]['candidate_references']:
                if c.rows[by[ref]]['sha256']==c.rows[i]['sha256']:selfpairs.append(c.rows[i]['path'])
        bank[cat]={'fit_normal':len(ids),'accepted_normal':len(accepted),'self_or_exact_duplicate_reference':len(selfpairs)}
    dump(ROOT/'results/v16-diagnosis.json',{'by_category':report,'normal_bank_audit':bank,'scope':'Posthoc old-test diagnostic, not parameter selection; contribution is algebraic evidence, not independent causation'});print(json.dumps({cat:{k:v for k,v in r.items() if k!='false_alarm_evidence'} for cat,r in report.items()}),flush=True);print('NORMAL BANK',bank,flush=True)
if __name__=='__main__':main()
