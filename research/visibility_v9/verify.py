"""Reproduce gradients, exclusions, thresholds, masks, matching and research CLI gates."""
from common import *
from network import Comparator,infer
from geometry import rgb,restore
from matching import descriptor,choose_many
from decision import choose_threshold,aggregate
from fusion import combine
from predict import predict
from predict_adaptation import predict as adapt_predict
from train import deltas
import zipfile,re

def main():
    setup();out=ROOT/'results/lego';dest=ROOT/'results/adaptation';records=read(out/'records.json');record={r['path']:r for r in records};lookup={r['path']:i for i,r in enumerate(records)};folds=read(out/'folds.json');report=read(out/'comparison.json');prepared=read(out/'prepared.json');started=read(out/'started.json');cache=torch.load(ROOT/'cache/early.pt',weights_only=True)
    for name,key in [('train.py','source_sha256'),('common.py','common_sha256'),('protocol.json','protocol_sha256')]+[(n,n+'_sha256') for n in ['network.py','matching.py','geometry.py','decision.py']]:assert sha(ROOT/name)==started[key]
    assert sha(ROOT/'cache/early.pt')==prepared['cache_sha256'];assert sha(ROOT/'prepare.py')==prepared['source_sha256'];assert sha(out/'encoder.pt')==prepared['encoder_sha256']
    for rel,digest in read(out/'previous-lock.json').items():assert sha(R.parent/rel)==digest
    lock=read(out/'selection-lock.json');assert lock['all_12_models_frozen_before_held_inference'] and sha(out/'folds.json')==lock['folds_sha256']
    for name,digest in lock['checkpoints'].items():assert sha(out/name)==digest
    state=torch.load(out/'encoder.pt',weights_only=True)['state'];initial={k.removeprefix('backbone.layer3.'):v for k,v in state.items() if k.startswith('backbone.layer3.')};rows_by_arm={arm:{r['path']:r for r in rs} for arm,rs in report['rows'].items()};replays=0;mask_count=0;max_delta=0.;bn_checks=0
    for f in folds:
        fit=set(f['fit_paths']);dev=set(f['development_paths']);test=set(f['evaluation_paths']);assert not(fit&dev or fit&test or dev&test)
        assert not({record[p]['pixel_sha256'] for p in fit}&{record[p]['pixel_sha256'] for p in test|dev})
        seed();model=Comparator(initial,f['arm']=='finetuned_layer3').cuda();before=snapshot(model);bundle=torch.load(out/f"{f['arm']}-{f['held_out']}.pt",weights_only=True);model.load_state_dict(bundle['state']);change=deltas(before,model,'block.');assert change==f['proof']['layer3_change']
        assert change['changed_tensors']>0 if f['arm']=='finetuned_layer3' else change['changed_tensors']==0
        assert deltas(before,model,'image_head.')['changed_tensors']>0
        for key,value in bundle['state'].items():
            if key.startswith('block.') and ('running_' in key or 'num_batches' in key):assert torch.equal(value,before[key]);bn_checks+=1
        best=max(f['history'],key=lambda h:(h['development_operating']['f2'],-h['development_operating']['false_positive_rate'],h['development_auc'],-h['development_bce']));assert best['epoch']==f['selected_epoch']
        dev_ids=torch.tensor([lookup[p] for p in f['development_paths']]);ds,_=infer(model,cache,dev_ids);op=choose_threshold([record[p]['label'] for p in f['development_paths']],ds);assert op['threshold']==f['threshold']
        ids=torch.tensor([lookup[p] for p in f['evaluation_paths']]);s,maps=infer(model,cache,ids)
        for path,value,mask in zip(f['evaluation_paths'],s,maps):
            r=rows_by_arm[f['arm']][path];delta=abs(float(value)-r['score']);max_delta=max(max_delta,delta);assert delta<1e-6 and bool(value>f['threshold'])==r['raw_error'];replays+=1
            if r['label']:
                with Image.open(R/r['mask']) as im:size=im.size;truth=torch.from_numpy(np.array(im.convert('L').resize((96,96),Image.Resampling.NEAREST))>127)[None]
                pred=restore(mask,size)>.5;iou=float((pred&truth).sum()/(pred|truth).sum().clamp_min(1));assert abs(iou-r['mask_iou_at_half'])<1e-7;mask_count+=1
        print('verified CNN',f['arm'],f['held_out'],flush=True)
    for arm,rs in report['rows'].items():assert aggregate(rs)==report['arms'][arm]['full_raw']
    alignments={a['path']:a for a in read(out/'alignments.json')};desc_cache={}
    def desc(path):
        if path not in desc_cache:desc_cache[path]=descriptor(rgb(R/path)[0])
        return desc_cache[path]
    for path in rows_by_arm['finetuned_layer3']:
        a=alignments[path];candidates=a['candidate_references'];assert all(record[p]['role']=='fit' and record[p]['category']==record[path]['category'] and p!=path for p in candidates)
        selected=choose_many(desc(path),[desc(p) for p in candidates],list(range(len(candidates))))
        assert [candidates[i] for i,_ in selected]==[r['path'] for r in a['references']]
        for (_,fresh),stored in zip(selected,a['references']):assert fresh['success']==stored['success'] and np.allclose(fresh['matrix'],stored['matrix'],atol=1e-8)
    fusion=read(out/'fusion.json');selection=read(out/'fusion-selection.json');assert sha(ROOT/'fusion-protocol.json')==selection['protocol_sha256'] and sha(ROOT/'fusion.py')==selection['source_sha256'];assert fusion['selection_sha256']==sha(out/'fusion-selection.json');smap={s['held_out']:s for s in selection['selections']};v8={r['path']:r for r in report['v8_rows']}
    for s in selection['selections']:
        assert s['selected_development']['false_alarms']<=s['baseline_development']['false_alarms']
        if s['alpha']>0:assert s['selected_development']['f2']>s['baseline_development']['f2']
    for r in fusion['rows']:
        a=v8[r['path']];b=rows_by_arm['finetuned_layer3'][r['path']];s=smap[r['category']];value=float(combine(a['score'],b['score'],s['v8_threshold'],s['v9_threshold'],s['alpha'],a['alignment_success'] and b['alignment_success']));assert abs(value-r['score'])<1e-7 and (value>.5)==r['raw_error']
    assert aggregate(fusion['rows'])==fusion['full_raw']
    # Known-category adaptation has its own split and is never relabeled unseen-category.
    adaptation=read(dest/'comparison.json');afolds=read(dest/'folds.json');astart=read(dest/'started.json');assert sha(ROOT/'adapt.py')==astart['source_sha256'] and sha(ROOT/'adaptation-protocol.json')==astart['protocol_sha256'];alock=read(dest/'selection-lock.json');assert sha(dest/'folds.json')==alock['folds_sha256'] and alock['all3locked_before_evaluation'];assert sha(ROOT/'cache/anchored.pt')==alock['cache_sha256'];anchored=torch.load(ROOT/'cache/anchored.pt',weights_only=True);warm=torch.load(out/'finetuned_layer3-Scorpion.pt',weights_only=True)['state'];arows={r['path']:r for r in adaptation['rows']};seen=[]
    for f in afolds:
        fit=set(f['fit_paths']);dev=set(f['development_paths']);test=set(f['evaluation_paths']);assert not(fit&dev or fit&test or dev&test);assert not({record[p]['pixel_sha256'] for p in fit}&{record[p]['pixel_sha256'] for p in test|dev});seen.extend(f['evaluation_paths'])
        assert all(record[p]['role']=='fit' or record[p]['category']!='Scorpion' for p in next(z for z in folds if z['held_out']=='Scorpion' and z['arm']=='finetuned_layer3')['fit_paths'])
        ck=dest/f"scorpion-viewfold-{f['held_view_group']}.pt";assert sha(ck)==f['checkpoint_sha256'];model=Comparator(finetune=True).cuda();model.load_state_dict(torch.load(ck,weights_only=True)['state']);assert deltas(warm,model,'block.')==f['proof']['layer3_change'];assert f['proof']['layer3_gradients']
        best=max(f['history'],key=lambda h:(h['development_operating']['f2'],-h['development_operating']['false_positive_rate'],h['development_auc'],-h['development_bce']));assert best['epoch']==f['selected_epoch']
        ds,_=infer(model,anchored,torch.tensor([lookup[p] for p in f['development_paths']]));assert choose_threshold([record[p]['label'] for p in f['development_paths']],ds)['threshold']==f['threshold']
        scores,maps=infer(model,anchored,torch.tensor([lookup[p] for p in f['evaluation_paths']]))
        for path,s,mask in zip(f['evaluation_paths'],scores,maps):
            r=arows[path];assert abs(float(s)-r['score'])<1e-6 and bool(s>f['threshold'])==r['raw_error']
            if r['label']:
                with Image.open(R/r['mask']) as im:size=im.size;truth=torch.from_numpy(np.array(im.convert('L').resize((96,96),Image.Resampling.NEAREST))>127)[None]
                pred=restore(mask,size)>.5;iou=float((pred&truth).sum()/(pred|truth).sum().clamp_min(1));assert abs(iou-r['new_dense_mask_iou'])<1e-7
    assert len(seen)==len(set(seen))==28;assert aggregate(adaptation['rows'])==adaptation['scorpion'];assert set(seen)=={p for p,r in v8.items() if r['category']=='Scorpion'};del cache,anchored;torch.cuda.empty_cache()
    cases=0;gates=0
    for arm,rows in report['rows'].items():
        for cat in sorted({r['category'] for r in rows}):
            for label in [0,1]:
                r=next(r for r in rows if r['category']==cat and r['label']==label and r['alignment_success']);ans=predict(R/r['path'],[R/p for p in r['references']],cat,arm);assert abs(ans['score']-r['score'])<2e-5 and ans['raw_missing_prediction']==r['raw_error'] and not ans['can_advance'];cases+=1
    for r in report['rows']['finetuned_layer3']:
        if not r['alignment_success']:
            ans=predict(R/r['path'],[R/p for p in r['references']],r['category']);assert ans['score'] is None and ans['status']=='needs_retake';gates+=1
    acases=0;agates=0
    for fold in range(3):
        for label in [0,1]:
            candidates=[r for r in adaptation['rows'] if r['held_view_group']==fold and r['label']==label and r['alignment_success']]
            if not candidates:continue
            r=candidates[0];ans=adapt_predict(R/r['path'],[R/p for p in r['references']],fold);assert abs(ans['score']-r['score'])<2e-5 and ans['raw_missing_prediction']==r['raw_error'] and not ans['can_advance'];acases+=1
    for r in adaptation['rows']:
        if not r['alignment_success']:
            ans=adapt_predict(R/r['path'],[R/p for p in r['references']],r['held_view_group']);assert ans['score'] is None and ans['status']=='needs_retake';agates+=1
    tokens=[os.environ.get(k,'') for k in ['USERNAME','USERPROFILE','COMPUTERNAME']];tokens=[t for t in tokens if len(t)>1];count=0
    for p in list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list(out.glob('*'))+list(dest.glob('*')):
        if p.suffix=='.pt':
            with zipfile.ZipFile(p) as z:text='\n'.join(z.read(n).decode('utf-8',errors='ignore') for n in z.namelist() if n.endswith('.pkl'))
        elif p.suffix in ['.py','.json']:text=p.read_text(encoding='utf-8')
        else:continue
        assert not any(t.lower() in text.lower() for t in tokens);assert not re.search(r'(?i)[a-z]:[\\/]+Users[\\/]+',text);count+=1
    result={'all_checks_passed':True,'unseen_category_cnn_models':12,'finetuned_layer3_models':6,'adaptation_layer3_models':3,'frozen_layer3_controls':6,'bn_state_checks':bn_checks,'saved_score_replays':replays,'mask_iou_replays':mask_count,'reference_alignment_replays':154,'max_score_delta':max_delta,'cli_cases':cases,'new_registration_failure_gates':gates,'adaptation_oof_replays':28,'adaptation_cli_cases':acases,'adaptation_failure_gates':agates,'prior_v8_unchanged':True,'known_local_identity_matches':0,'metadata_items_scanned':count,'uploaded':False};dump(ROOT/'verification.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
