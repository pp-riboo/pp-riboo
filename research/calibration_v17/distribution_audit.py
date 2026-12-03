"""Read-only post-evaluation diagnostic; never changes models or operating points."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from calibration import *

def main():
    setup();c=Cache();out={}
    for family in ['v15','v16']:
        _,raw,registry=feature_source(family);folder=ROOT/'results'/family;decisions=read(folder/'decisions.json')['reference_bank'];pred=read(folder/'reference_bank-ensemble-predictions.json');out[family]={}
        for cat,d in decisions.items():
            models=[torch.load(folder/m['checkpoint'],weights_only=True) for m in d['members']];norm=torch.stack([support_logits(b,'reference_bank') for b in models]).mean(0);rows=[r for r in pred if r['category']==cat];normal=[r for r in rows if not r['label']];out[family][cat]={'normal_bank_size':len(norm),'alpha':1-d['threshold'],'bank_logit_quantiles_10_50_90':torch.quantile(norm,torch.tensor([.1,.5,.9],dtype=torch.double)).tolist(),'test_normal_logits':[r['raw_logit'] for r in normal],'test_normal_tail_fractions':[1-r['score'] for r in normal],'test_normal_false_alarms':sum(r['raw_error'] for r in normal),'inner_oof_false_alarm_rate':d['inner_oof_metrics']['false_positive_rate'],'normal_support_paths':models[0]['normal_support_paths'],'bank_paths':models[0]['bank_paths']}
    dump(ROOT/'results/normal-distribution-audit.json',{'families':out,'scope':'Posthoc diagnostic of repeated historical test; no thresholds or parameters changed'});print(json.dumps({f:{c:{k:v for k,v in d.items() if k in ['normal_bank_size','alpha','test_normal_tail_fractions','test_normal_false_alarms']} for c,d in rows.items()} for f,rows in out.items()}),flush=True)
if __name__=='__main__':main()
