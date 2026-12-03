"""Independent arithmetic, parameter-change and saved-model checks."""
import hashlib,importlib.util,json,math,os,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;RESEARCH=ROOT.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def f1(y,p,n):
    cm=np.bincount(np.asarray(y)*n+np.asarray(p),minlength=n*n).reshape(n,n)
    return float(np.mean(2*np.diag(cm)/np.maximum(1,cm.sum(0)+cm.sum(1))))
def main():
    torch.set_num_threads(2)
    o=read(ROOT/'results/origami/comparison.json');l=read(ROOT/'results/lego/comparison.json')
    split=read(ROOT/'results/origami/split.json')
    groups={role:{r['model_id'] for r in split if r['role']==role} for role in ['fit','development','evaluation_reused']}
    assert not(groups['fit']&groups['development'] or groups['fit']&groups['evaluation_reused'] or groups['development']&groups['evaluation_reused'])
    for key in ['matched_frozen','finetuned']:
        r=o['results'][key];y=[a['actual'] for a in r['rows']];p=[a['predicted'] for a in r['rows']]
        assert abs(f1(y,p,21)-r['macro_f1'])<1e-6
        assert abs(float(np.mean(np.asarray(y)==p))-r['accuracy'])<1e-6
    assert [r['path'] for r in o['results']['matched_frozen']['rows']]==[r['path'] for r in o['results']['finetuned']['rows']]
    old_o=torch.load(RESEARCH/'domain_expansion/results/origami/shape-classifier.pt',weights_only=True)
    new_o=torch.load(ROOT/'results/origami/finetuned.pt',weights_only=True)['state']
    original=old_o['backbone_state']
    changed_origami=sum(not torch.equal(v,original[k]) for k,v in new_o.items() if k.startswith('features.') and k in original)
    old_l=torch.load(RESEARCH/'domain_expansion/results/lego/normal-memory.pt',weights_only=True)['backbone_state']
    new_l=torch.load(ROOT/'results/lego/finetuned-memory.pt',weights_only=True)['backbone_state']
    changed_lego=sum(not torch.equal(v,old_l[k]) for k,v in new_l.items() if not k.startswith('fc.') and k in old_l)
    assert changed_origami>0 and changed_lego>0
    for key in ['hits','errors','normal','false_alarms']:
        assert l['finetuned'][key]==sum(r[key] for r in l['per_category'].values())
    assert l['finetuned']['hits']==sum(r['label'] and r['raw_error'] for r in l['rows'])
    assert l['finetuned']['false_alarms']==sum(not r['label'] and r['raw_error'] for r in l['rows'])
    # Paired resampling grouped by public model ID; never infer capture independence.
    rng=np.random.default_rng(20261127);fine=o['results']['finetuned']['rows'];control=o['results']['matched_frozen']['rows']
    id_by_path={r['path']:r['model_id'] for r in split};blocks={}
    for i,r in enumerate(fine):blocks.setdefault(id_by_path[r['path']],[]).append(i)
    blocks=list(blocks.values());deltas=[]
    y=np.array([r['actual'] for r in fine]);p=np.array([r['predicted'] for r in fine]);q=np.array([r['predicted'] for r in control])
    for _ in range(2000):
        idx=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])
        deltas.append([np.mean(p[idx]==y[idx])-np.mean(q[idx]==y[idx]),f1(y[idx],p[idx],21)-f1(y[idx],q[idx],21)])
    bounds=np.quantile(deltas,[.025,.975],axis=0)
    baseline_l=read(RESEARCH/'domain_expansion/results/lego/metrics.json')
    differences=np.array([l['per_category'][c]['auroc']-baseline_l['per_category'][c]['auroc'] for c in sorted(l['per_category'])])
    lb=np.quantile([rng.choice(differences,len(differences),replace=True).mean() for _ in range(2000)],[.025,.975]).tolist()
    spec=importlib.util.spec_from_file_location('vision_predict',ROOT/'predict.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    smokes=[];score_diffs=[]
    for c in sorted(l['per_category']):
        for label in [0,1]:
            r=next(r for r in l['rows'] if r['category']==c and r['label']==label)
            response=m.predict('lego',RESEARCH/r['path'],c)
            score_diffs.append(abs(response['normal_memory_distance']-r['distance']))
            smokes.append({'task':'lego','category':c,'label':label,'response':response})
    for r in fine[:5]:
        response=m.predict('origami',RESEARCH/'domain_expansion/origami/extracted'/r['path'],device='cuda')
        expected=next(name for name,index in old_o['classes'].items() if index==r['predicted'])
        assert response['scores'][0]['label']==expected
        smokes.append({'task':'origami','response':response})
    assert max(score_diffs)<1e-5
    assert all(s['response']['source']=='model' and not s['response']['can_advance'] and s['response']['decision']=='uncertain' for s in smokes)
    ids=[os.environ.get(k,'') for k in ['USERNAME','COMPUTERNAME','USERPROFILE']]
    for path in ROOT.rglob('*.json'):
        text=path.read_text(encoding='utf-8')
        assert not any(v and len(v)>1 and v.lower() in text.lower() for v in ids)
    report={'model_id_cross_split_overlap':0,'metric_recalculation':'passed','changed_origami_feature_tensors':changed_origami,'changed_lego_feature_tensors':changed_lego,
        'origami_accuracy_delta_descriptive_95_interval':bounds[:,0].tolist(),'origami_macro_f1_delta_descriptive_95_interval':bounds[:,1].tolist(),
        'lego_category_mean_auroc_delta_descriptive_95_interval':lb,'bootstrap_limit':'Reused evaluation, no physical-capture/session independence; intervals are descriptive only.',
        'saved_model_cases':len(smokes),'max_lego_inference_score_difference':max(score_diffs),'local_identity_matches_in_new_json':0,'cases':smokes}
    (ROOT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},ensure_ascii=False))
if __name__=='__main__':main()
