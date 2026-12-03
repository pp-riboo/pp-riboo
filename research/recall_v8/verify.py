"""Reproduce threshold selection, splits, raw image features and operational failure gates."""
from common import *
from aggregation import feature_vector,support_mask,classify as old_score
from decision import DecisionHead,choose_threshold,score,aggregate,stable_condition
from train import prepare_train
from model import SpatialHead,infer,auc
from geometry import rgb,restore
from predict import predict
import zipfile,re

def main():
    setup();out=ROOT/'results/lego';prior=R/'image_v7/results/lego';d=read(out/'comparison.json');folds=read(out/'folds.json');records=read(out/'records.json');record={r['path']:r for r in records};lookup={r['path']:i for i,r in enumerate(records)};alignments=read(out/'alignments.json');inner=read(out/'inner-folds.json');started=read(out/'started.json')
    for rel,digest in read(out/'previous-lock.json').items():assert sha(R.parent/rel)==digest
    for name,key in [('train.py','source_sha256'),('common.py','common_sha256'),('protocol.json','protocol_sha256')]+[(n,n+'_sha256') for n in ['decision.py','aggregation.py','geometry.py','model.py']]:assert sha(ROOT/name)==started[key]
    lock=read(out/'selection-lock.json');assert lock['all_six_models_frozen_before_held_inference'] and sha(out/'folds.json')==lock['folds_sha256']
    for name,digest in lock['files'].items():assert sha(out/name)==digest
    replays=0;proofs=0;max_delta=0.
    for f in folds:
        held=f['held_out'];bundle=torch.load(out/f'image-{held}.pt',weights_only=True);assert sha(out/f'image-{held}.pt')==f['classifier_sha256']
        features=torch.load(prior/f'features-{held}.pt',weights_only=True);audit=torch.load(out/f'audit-{held}.pt',weights_only=True);tx,y,groups,pool=prepare_train(features,record)
        assert torch.equal(tx,audit['training_features']) and torch.equal(y,audit['training_labels']) and torch.equal(pool,bundle['pooled_normal_scale'])
        assert torch.equal(bundle['training_center'],tx.mean(0)) and torch.equal(bundle['training_scale'],tx.std(0).clamp_min(.2))
        train_paths=set(f['meta_training_paths']);dev_paths=set(f['threshold_fit_paths']);held_paths=set(f['evaluation_paths'])
        assert not(train_paths&dev_paths or train_paths&held_paths or dev_paths&held_paths)
        assert not({record[p]['pixel_sha256'] for p in train_paths}&{record[p]['pixel_sha256'] for p in held_paths|dev_paths})
        for i in [v for v in inner if v['outer_held']==held]:
            fit=set(i['fit_paths']);pred=set(i['prediction_paths']);assert not(fit&(pred|dev_paths|held_paths));assert not(pred&(dev_paths|held_paths))
            assert sha(prior/f"inner-{held}-{i['crossfit_category']}.pt")==i['checkpoint_sha256']
        selection=read(out/f'selection-{held}.json');best=max(selection['history'],key=lambda h:(h['operating']['f2'],-h['operating']['false_positive_rate'],h['development_auc'],-h['development_bce']))
        assert (best['kind'],best['epoch'])==(bundle['kind'],bundle['selected_epoch']) and best['operating']['threshold']==bundle['threshold']
        for evidence in selection['all_candidate_gradient_proofs']:
            assert evidence['cuda'] and evidence['gradients_observed'] and evidence['changed_head_tensors']>0;proofs+=1
        devcal=features['development_calibration_raw'];devraw=features['development_raw'];dx=torch.cat((stable_condition(devraw,devcal,pool),stable_condition(devcal,devcal,pool,True)))
        assert torch.equal(dx,audit['development_features'])
        classifier=DecisionHead(bundle['kind']).cuda().eval();classifier.load_state_dict(bundle['state'])
        with torch.inference_mode():ds=classifier(((dx-bundle['training_center'])/bundle['training_scale']).clamp(-6,6).cuda()).sigmoid().cpu()
        operating=choose_threshold(audit['development_labels'],ds);assert operating['threshold']==bundle['threshold'] and operating['false_positive_rate']<=.2+1e-8
        old=torch.load(out/f'v7-{held}.pt',weights_only=True);assert sha(out/f'v7-{held}.pt')==f['v7_classifier_sha256'];old['normal_features']=devcal
        ods=torch.cat((old_score(old,devraw),old_score(old,devcal,leave_one_out=True)));assert torch.allclose(ods,audit['development_v7_scores'],atol=1e-7);assert choose_threshold(audit['development_labels'],ods)['threshold']==f['v7_threshold_only']
        assert abs(float(torch.quantile(score(bundle,bundle['normal_features'],leave_one_out=True),.95))-f['p95_control_threshold'])<1e-7
        test=torch.load(out/f'evaluation-{held}.pt',weights_only=True);assert torch.equal(test['raw'],features['test_raw']);scores=score(bundle,test['raw'])
        for arm,threshold in [('v8_retrained_development_threshold',f['threshold']),('v8_retrained_normal_p95_control',f['p95_control_threshold'])]:
            rows={r['path']:r for r in d['rows'][arm]}
            for p,s in zip(test['paths'],scores):
                delta=abs(float(s)-rows[p]['score']);max_delta=max(max_delta,delta);assert delta<1e-7 and bool(s>threshold)==rows[p]['raw_error'];replays+=1
        assert sha(out/f'localizer-{held}.pt')==sha(prior/f'localizer-{held}.pt')==f['localizer_sha256']
    expected={(r['path'],r['label']) for r in read(prior/'comparison.json')['rows']}
    v3=read(R/'target_errors_v3/results/lego/comparison.json');assert expected=={(r['path'],r['label']) for r in v3['rows']}
    for arm,rows in d['rows'].items():
        assert expected=={(r['path'],r['label']) for r in rows};assert aggregate(rows)==d['arms'][arm]['full_raw'];assert aggregate([r for r in rows if r['alignment_success']])==d['arms'][arm]['aligned_subset_raw']
    x=torch.load(R/'pose_v6/cache/aligned.pt',weights_only=True);ux=torch.load(R/'pose_v6/cache/unaligned.pt',weights_only=True);mask_count=0;raw_count=0;ious=[]
    for f in folds:
        held=f['held_out'];test=torch.load(out/f'evaluation-{held}.pt',weights_only=True);ids=torch.tensor([lookup[p] for p in test['paths']]);model=SpatialHead().cuda().eval();model.load_state_dict(torch.load(out/f'localizer-{held}.pt',weights_only=True)['state']);p=infer(model,x[ids]);u=infer(model,ux[ids]);raw=[]
        for j,i in enumerate(ids.tolist()):
            r=records[i];a=alignments[i];reference,_=rgb(R/a['reference']);raw.append(feature_vector(p[j,0].numpy(),u[j,0].numpy(),x[i],support_mask(reference,a),a));raw_count+=1
            if r['label']:
                with Image.open(R/r['mask']) as im:
                    size=im.size;truth=torch.from_numpy(np.array(im.convert('L').resize((96,96),Image.Resampling.NEAREST))>127)[None]
                pred=restore(p[j],size)>.5;ious.append(float((pred&truth).sum()/(pred|truth).sum().clamp_min(1)));mask_count+=1
        assert torch.allclose(torch.stack(raw),test['raw'],atol=1e-6);print('raw feature and localization verified',held,flush=True)
    assert abs(float(np.mean(ious))-d['localization']['mean_missing_iou'])<1e-7;del x,ux;torch.cuda.empty_cache()
    rows=d['rows']['v8_retrained_development_threshold'];cases=0;gates=0
    for r in rows:
        if not r['alignment_success']:
            ans=predict(R/r['path'],R/r['reference'],r['category']);assert ans['score'] is None and ans['status']=='needs_retake' and not ans['can_advance'];gates+=1
    for f in folds:
        for label in [0,1]:
            r=next(r for r in rows if r['category']==f['held_out'] and r['label']==label and r['alignment_success']);ans=predict(R/r['path'],R/r['reference'],r['category']);assert abs(ans['score']-r['score'])<2e-5 and ans['raw_missing_prediction']==r['raw_error'] and not ans['can_advance'];cases+=1
    # Tied scores cannot be separated without violating the false-positive constraint.
    tied=choose_threshold(torch.tensor([0,0,1,1]),torch.tensor([.5,.5,.5,.5]));assert tied['false_alarms']==0 and tied['hits']==0
    tokens=[os.environ.get(k,'') for k in ['USERNAME','USERPROFILE','COMPUTERNAME']];tokens=[t for t in tokens if len(t)>1];scanned=0
    for p in list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list(out.glob('*')):
        if p.suffix=='.pt':
            with zipfile.ZipFile(p) as z:text='\n'.join(z.read(n).decode('utf-8',errors='ignore') for n in z.namelist() if n.endswith('.pkl'))
        elif p.suffix in ['.json','.py']:text=p.read_text(encoding='utf-8')
        else:continue
        assert not any(t.lower() in text.lower() for t in tokens);assert not re.search(r'(?i)[a-z]:[\\/]+Users[\\/]+',text);scanned+=1
    result={'all_checks_passed':True,'gpu_candidate_gradient_proofs':proofs,'inner_split_audits':len(inner),'development_thresholds_replayed':12,'v8_saved_score_decisions_replayed':replays,'raw_feature_replays':raw_count,'mask_iou_replays':mask_count,'max_saved_score_delta':max_delta,'cli_cases':cases,'failed_alignment_gates':gates,'same_v3_v7_v8_evaluation_paths':True,'prior_artifacts_unchanged':True,'localization_unchanged':True,'known_local_identity_matches':0,'metadata_items_scanned':scanned,'uploaded':False}
    dump(ROOT/'verification.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
