"""Reproduce selected models, verify actual updated components and prior preservation."""
from common import *
from patches import PatchEncoder,PatchHead,extract,correspond,restore,crop_box,auc
from train_origami import features,probe
import predict,zipfile

def main():
    setup();assert torch.cuda.is_available();checks={}
    for task in ['lego','origami']:
        out=ROOT/'results'/task;started=read(out/'started.json')
        assert sha(ROOT/('train_'+task+'.py'))==started['source_sha256']==sha(out/'training-source-at-start.py')
        assert sha(ROOT/'common.py')==started['common_sha256'] and sha(ROOT/'protocol.json')==started['protocol_sha256']
        if task=='lego':assert sha(ROOT/'patches.py')==started['patches_sha256']
        for rel,value in read(out/'previous-lock.json').items():assert sha(R/rel)==value
    out=ROOT/'results/lego';report=read(out/'comparison.json');records=read(out/'records.json');previous=read(R/'pretraining_v4/results/lego/folds.json')
    for r in records:
        assert sha(R/r['path'])==r['sha256']
        if r['label']:assert sha(R/r['mask'])==r['mask_sha256']
    ck=out/'encoder.pt';assert sha(ck)==report['encoder_sha256'];enc=PatchEncoder().cuda().eval();enc.load_state_dict(torch.load(ck,weights_only=True)['state'])
    initial=snapshot(encoder(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True)))
    assert all(torch.equal(v.cpu(),initial[k]) for k,v in enc.backbone.state_dict().items())
    count=0;max_delta=0.;iou_values=[];distance_diagnostics=[];head_cases=0;banks_verified=0
    with torch.inference_mode():
        for fold,prior in zip(read(out/'folds.json'),previous):
            for key in ['held_out','development_category','fit_paths','development_paths','evaluation_paths']:assert fold[key]==prior[key]
            fit,dev,test=(set(fold[k]) for k in ['fit_paths','development_paths','evaluation_paths']);assert not(fit&dev or fit&test or dev&test)
            held=fold['held_out'];bank_path=out/(held+'-normal-bank.pt');assert sha(bank_path)==fold['bank_sha256'];bank_bundle=torch.load(bank_path,weights_only=True);bank=bank_bundle['features'].cuda()
            fit_rows=[r for r in records if r['category']==held and r['role']=='fit'];assert bank_bundle['source_paths']==[r['path'] for r in fit_rows]
            pattern=torch.arange(1024).reshape(32,32)[::2,::2].flatten()
            reconstructed=torch.cat([extract(enc,R/r['path'])[pattern] for r in fit_rows]);assert torch.equal(reconstructed,bank);banks_verified+=1
            ck=out/(held+'.pt');assert sha(ck)==fold['checkpoint_sha256'];bundle=torch.load(ck,weights_only=True);head=PatchHead().cuda().eval();head.load_state_dict(bundle['state'])
            seed();torch.randperm(len(fit)*1024);initial_head=PatchHead();d=proof(snapshot(initial_head),head)
            assert d['changed_encoder_tensors']==fold['proof']['changed_head_tensors']>0 and abs(d['max_encoder_delta']-fold['proof']['max_head_delta'])<1e-7
            assert fold['proof']['head_gradients_observed'] and fold['proof']['cuda'] and fold['proof']['changed_backbone_tensors']==0
            rows=[r for r in report['rows'] if r['category']==held]
            for r in rows:
                x=correspond(extract(enc,R/r['path']),bank).float();p=head((x-bundle['mean'].cuda())/bundle['std'].cuda()).sigmoid();s=float(p.topk(10).values.mean());delta=abs(s-r['score']);max_delta=max(max_delta,delta);assert delta<1e-5
                assert bool(s>bundle['threshold'])==r['raw_error'];count+=1
                if r['label']:
                    with Image.open(R/r['mask']) as im:
                        im=im.convert('L');size=im.size;gt=torch.from_numpy(np.array(im.resize((96,96),Image.Resampling.NEAREST))>127)[None]
                        tiny=torch.from_numpy((np.array(im.crop(crop_box(size)).resize((128,128),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None];target=F.max_pool2d(tiny,4).flatten().bool()
                    pred=restore(p.cpu(),size)>.5;iou=float((pred&gt).sum()/(pred|gt).sum().clamp_min(1));assert abs(iou-r['mask_iou_at_half'])<1e-7;iou_values.append(iou)
                    if target.any():
                        distance=x[:,-1].cpu();distance_diagnostics.append({'inside':float(distance[target].mean()),'outside':float(distance[~target].mean())})
            for label in [0,1]:
                r=next(r for r in rows if r['label']==label);response=predict.predict('lego',R/r['path'],held)
                assert response['source']=='model' and not response['can_advance'] and response['status']=='uncertain' and abs(response['score']-r['score'])<1e-5;head_cases+=1
        assert abs(float(np.mean(iou_values))-report['current_missing_iou'])<1e-7
    checks['lego']={'evaluation_images_replayed':count,'max_score_delta':max_delta,'fit_normal_banks_reconstructed':banks_verified,'cli_cases':head_cases,'unchanged_backbone':True,'trained_heads_verified':6,
                    'error_region_distance_lower_than_background_images':sum(r['inside']<r['outside'] for r in distance_diagnostics),'error_images_measured':len(distance_diagnostics),
                    'mean_error_region_distance':float(np.mean([r['inside'] for r in distance_diagnostics])),'mean_other_region_distance':float(np.mean([r['outside'] for r in distance_diagnostics]))}
    print('LEGO verified',count,flush=True)
    out=ROOT/'results/origami';report=read(out/'comparison.json');split=read(out/'split.json');fit=[r for r in split if r['role']=='fit'];dev=[r for r in split if r['role']=='development'];test=[r for r in split if r['role']=='evaluation_reused']
    sets=[{r['model_id'] for r in group} for group in [fit,dev,test]];assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    v2=R/'vision_improvement_v2/results/origami';teacher_path=v2/(read(v2/'comparison.json')['selected']+'.pt');initial=torch.load(teacher_path,weights_only=True)['state'];initial={k.removeprefix('encoder.'):v for k,v in initial.items() if k.startswith('encoder.')}
    ck=out/'encoder.pt';assert sha(ck)==report['checkpoint_sha256'];state=torch.load(ck,weights_only=True)['encoder'];m=encoder().cuda().eval();m.load_state_dict(state)
    for k,v in state.items():
        if not k.startswith('layer4.'):assert torch.equal(v,initial[k])
    assert proof(initial,m)['changed_encoder_tensors']==report['proof']['changed_encoder_tensors']>0
    assert report['proof']['cuda'] and report['proof']['encoder_gradients_observed']
    base=R/'domain_expansion/origami/extracted';classes=read(R/'domain_expansion/origami/class_mapping.json')['class_to_idx']
    for r in split:assert sha(base/r['path'])==r['sha256']
    x=images([base/r['path'] for r in fit],256,True);tx=images([base/r['path'] for r in test],256,True);y=torch.tensor([classes[r['label']] for r in fit]);ty=torch.tensor([classes[r['label']] for r in test])
    q=features(m,tx);pred=probe(features(m,x),y,q);assert pred.tolist()==[r['predicted'] for r in report['rows']]
    assert metrics(ty,pred)==report['current'];selection=read(out/'selection.json');assert report['promote_based_on_development']==(selection['trained_candidate']['development_macro_f1']>selection['epoch_zero_development']['macro_f1'])
    response=predict.predict('origami',base/test[0]['path']);assert response['fold_error_source']=='unavailable' and response['fold_error_score'] is None and not response['can_advance']
    assert np.allclose(response['embedding'],q[0].numpy(),atol=1e-5)
    checks['origami']={'evaluation_images_replayed':len(test),'only_layer4_weights_changed':True,'earlier_layers_unchanged':True,'model_ids_disjoint':True,'development_fallback_obeyed':True,'fold_error_model':False,'metrics':report['current']}
    tokens=[v.lower() for k in ['USERPROFILE','USERNAME','COMPUTERNAME'] if (v:=os.environ.get(k)) and len(v)>1];scanned=0
    for p in ROOT.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        texts=[]
        if p.suffix=='.pt':
            with zipfile.ZipFile(p) as z:texts=[z.read(n).decode('utf-8',errors='ignore') for n in z.namelist() if n.endswith('.pkl')]
        elif p.suffix in ['.py','.json','.log']:texts=[p.read_text(encoding='utf-8-sig')]
        for text in texts:assert not any(v in text.lower() for v in tokens),'Local identity found';scanned+=1
    dump(ROOT/'verification.json',{'all_checks_passed':True,'checks':checks,'previous_locked_artifacts_unchanged':True,'known_local_identity_matches':0,'text_or_metadata_items_scanned':scanned,'can_advance':False})
    print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
