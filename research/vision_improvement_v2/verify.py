"""Check holdout boundaries, saved metrics, original artifacts and real inference."""
import hashlib,importlib.util,json,os,zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def f1(y,p,n):
    cm=np.bincount(np.asarray(y)*n+np.asarray(p),minlength=n*n).reshape(n,n)
    return float((2*np.diag(cm)/np.maximum(1,cm.sum(0)+cm.sum(1))).mean())
def main():
    for rel,checksum in read(ROOT/'previous-lock.json').items():assert sha(R/rel)==checksum
    for task in ['origami','lego']:
        out=ROOT/'results'/task;start=read(out/'started.json');assert sha(out/'training-source-at-start.py')==start['code_sha256']
    o=read(ROOT/'results/origami/comparison.json');l=read(ROOT/'results/lego/comparison.json');folds=read(ROOT/'results/lego/folds.json');records=read(ROOT/'results/lego/records.json')
    bypath={r['path']:r for r in records};refs=read(ROOT/'results/lego/reference-map.json')
    pixels={}
    for r in records:
        with Image.open(R/r['path']) as im:
            rgb=im.convert('RGB');h=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        pixels.setdefault(h,[]).append(r)
    crossed=[rs for rs in pixels.values() if len({(r['category'],r['role']) for r in rs})>1]
    assert not crossed,'Cross-category or cross-split exact image duplicates'
    initial=torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True)
    actual_changes={}
    paths=[ROOT/'results/origami'/(o['selected']+'.pt')]+[ROOT/'results/lego'/(f['held_out']+'.pt') for f in folds]
    for p in paths:
        state=torch.load(p,map_location='cpu',weights_only=True)['state']
        count=sum(not torch.equal(v,initial[k.removeprefix('encoder.')]) for k,v in state.items() if k.startswith('encoder.') and k.removeprefix('encoder.') in initial and v.is_floating_point())
        assert count>0;actual_changes[p.stem]=count
    for p in refs:
        assert bypath[p['reference']]['role']=='fit'
        assert bypath[p['path']]['category']==bypath[p['reference']]['category']
        assert p['path']!=p['reference']
    for fold in folds:
        train,dev,test=map(set,[fold['train_paths'],fold['development_paths'],fold['evaluation_paths']])
        assert not(train&dev or train&test or dev&test)
        assert all(bypath[p]['category']==fold['held_out'] for p in test)
        assert all(bypath[p]['category'] not in [fold['held_out'],fold['development_category']] for p in train if bypath[p]['role']=='test')
        assert fold['proof']['cuda'] and fold['proof']['encoder_gradients_observed'] and fold['proof']['changed_encoder_tensors']>0
        assert sha(ROOT/'results/lego'/(fold['held_out']+'.pt'))==fold['checkpoint_sha256']
    assert len({r['path'] for r in l['rows']})==271
    assert abs(f1([r['actual'] for r in o['rows']],[r['predicted'] for r in o['rows']],21)-o['improved']['macro_f1'])<1e-6
    assert abs(np.mean([r['actual']==r['predicted'] for r in o['rows']])-o['improved']['accuracy'])<1e-6
    assert sum(r['label'] and r['raw_error'] for r in l['rows'])==l['improved_oof']['hits']
    assert sum(not r['label'] and r['raw_error'] for r in l['rows'])==l['improved_oof']['false_alarms']
    old_l=read(R/'vision_finetune/results/lego/comparison.json');old_by={r['path']:r for r in old_l['rows']}
    by_type={}
    for typ in ['Missing','Stains']:
        rs=[r for r in l['rows'] if Path(r['path']).parent.name==typ]
        by_type[typ]={'count':len(rs),'previous_hits':sum(old_by[r['path']]['raw_error'] for r in rs),'new_oof_hits':sum(r['raw_error'] for r in rs)}
    rng=np.random.default_rng(20261128);ys=np.array([r['actual'] for r in o['rows']]);new=np.array([r['predicted'] for r in o['rows']]);old=np.array([r['previous_predicted'] for r in o['rows']]);groups={}
    for i,r in enumerate(o['rows']):groups.setdefault(r['model_id'],[]).append(i)
    groups=list(groups.values());ds=[]
    for _ in range(2000):
        idx=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);ds.append([np.mean(new[idx]==ys[idx])-np.mean(old[idx]==ys[idx]),f1(ys[idx],new[idx],21)-f1(ys[idx],old[idx],21)])
    intervals=np.quantile(ds,[.025,.975],axis=0)
    spec=importlib.util.spec_from_file_location('improved_predict',ROOT/'predict.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);smokes=[];diffs=[]
    for cat in sorted(l['per_category']):
        for label in [0,1]:
            r=next(r for r in l['rows'] if r['category']==cat and r['label']==label)
            out=m.predict('lego',R/r['path'],cat,'cuda');diffs.append(abs(out['raw_defect_score']-r['score']));smokes.append(out)
            assert out['raw_error']==r['raw_error']
    assert max(diffs)<.0001
    classes=read(R/'domain_expansion/origami/class_mapping.json')['idx_to_class']
    for r in o['rows'][:5]:
        out=m.predict('origami',R/'domain_expansion/origami/extracted'/r['path'],device='cuda')
        assert out['scores'][0]['label']==classes[str(r['predicted'])];smokes.append(out)
    assert all(x['source']=='model' and not x['can_advance'] and x['decision']=='uncertain' for x in smokes)
    ids=[os.environ.get(k,'') for k in ['USERNAME','COMPUTERNAME','USERPROFILE']]
    for path in ROOT.rglob('*'):
        if path.suffix in ['.json','.log','.py']:
            text=path.read_text(encoding='utf-8');assert not any(v and len(v)>1 and v.casefold() in text.casefold() for v in ids)
        elif path.suffix=='.pt':
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    if name.endswith('.pkl'):
                        text=z.read(name).decode('utf-8',errors='ignore');assert not any(v and len(v)>1 and v.casefold() in text.casefold() for v in ids)
    report={'old_artifacts_unchanged':True,'training_source_digests_match':True,'lego_fold_leakage_checks':'passed','cross_category_or_role_pixel_duplicates':0,'independently_checked_encoder_changes':actual_changes,'references_fit_only_and_self_excluded':True,'metrics_recomputed':True,
        'lego_by_defect':by_type,'origami_accuracy_delta_descriptive_interval':intervals[:,0].tolist(),'origami_macro_f1_delta_descriptive_interval':intervals[:,1].tolist(),
        'bootstrap_warning':'Reused evaluation; model-ID groups are not verified physical sessions. LEGO OOF folds share training data and are not independent repeated trials.',
        'real_saved_model_cases':len(smokes),'max_lego_score_reload_difference':max(diffs),'local_identity_matches':0,'cases':smokes}
    (ROOT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='cases'},ensure_ascii=False))
if __name__=='__main__':main()
