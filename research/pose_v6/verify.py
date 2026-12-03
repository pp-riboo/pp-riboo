"""Verify geometry, same-reference control, trained components, score/mask replay, privacy."""
from common import *
from geometry import rgb,descriptor,align,warp,restore,crop_box,cv2
from model import Encoder,SpatialHead,pair_features,image_score,mask_ap
from train import aggregate
import predict,zipfile

def main():
    setup();assert torch.cuda.is_available();out=ROOT/'results/lego';report=read(out/'comparison.json');started=read(out/'started.json')
    assert sha(ROOT/'train.py')==started['source_sha256']==sha(out/'training-source-at-start.py')
    assert sha(ROOT/'common.py')==started['common_sha256'] and sha(ROOT/'protocol.json')==started['protocol_sha256']
    for name in ['geometry.py','model.py']:assert sha(ROOT/name)==started[name+'_sha256']
    assert read(ROOT/'alignment-selftest.json')['passed']
    for rel,digest in read(out/'previous-lock.json').items():assert sha(R/rel)==digest
    records=read(out/'records.json');lookup={r['path']:r for r in records};registrations={r['path']:r for r in read(out/'alignments.json')}
    for r in records:
        assert sha(R/r['path'])==r['sha256']
        if r['label']:assert sha(R/r['mask'])==r['mask_sha256']
    for r in registrations.values():
        assert r['path']!=r['reference'];assert lookup[r['reference']]['role']=='fit' and lookup[r['reference']]['label']==0 and lookup[r['reference']]['category']==lookup[r['path']]['category']
        for p in r['candidate_references']:assert lookup[p]['role']=='fit' and lookup[p]['label']==0 and lookup[p]['category']==lookup[r['path']]['category'] and p!=r['path']
    enc_ck=out/'encoder.pt';assert sha(enc_ck)==report['encoder_sha256'];enc=Encoder().cuda().eval();enc.load_state_dict(torch.load(enc_ck,weights_only=True)['state'])
    initial=snapshot(encoder(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True)));assert all(torch.equal(v.cpu(),initial[k]) for k,v in enc.backbone.state_dict().items())
    templates={f['held_out']:f for f in read(R/'recovery_v5/results/lego/folds.json')};folds=read(out/'folds.json');max_delta=0.;count=0;gated=0;cli_count=0
    feature_cache={};sizes={};targets={}
    # Recompute reference registration and feature inputs for every evaluation photo.
    for row in report['rows']['aligned']:
        path=row['path'];reference=row['reference'];q,size=rgb(R/path);r,_=rgb(R/reference);estimated=align(descriptor(q),descriptor(r));stored=registrations[path]
        assert estimated['success']==stored['success'];assert np.allclose(estimated['matrix'],stored['matrix'],atol=1e-9)
        registered,valid=warp(r,estimated);feature_cache[path]={'aligned':pair_features(enc,q,registered,valid),'unaligned_same_reference':pair_features(enc,q,r,np.ones((384,384),np.uint8))};sizes[path]=size
        if row['label']:
            with Image.open(R/row['mask']) as im:
                im=im.convert('L');full=torch.from_numpy(np.array(im.resize((96,96),Image.Resampling.NEAREST))>127)[None]
                crop=torch.from_numpy((np.array(im.crop(crop_box(size)).resize((192,192),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None];coarse=F.max_pool2d(crop,4)[0]
            targets[path]=(full,coarse)
    with torch.inference_mode():
        for fold in folds:
            template=templates[fold['held_out']]
            for key in ['development_category','fit_paths','development_paths','evaluation_paths']:assert fold[key]==template[key]
            fit,dev,test=(set(fold[k]) for k in ['fit_paths','development_paths','evaluation_paths']);assert not(fit&dev or fit&test or dev&test)
            ck=out/(fold['arm']+'-'+fold['held_out']+'.pt');assert sha(ck)==fold['checkpoint_sha256'];bundle=torch.load(ck,weights_only=True)
            seed();head=SpatialHead().cuda().eval();before=snapshot(head);head.load_state_dict(bundle['state']);change=proof(before,head)
            assert change['changed_encoder_tensors']==fold['proof']['changed_head_tensors']>0 and abs(change['max_encoder_delta']-fold['proof']['max_head_delta'])<1e-7
            assert fold['proof']['cuda'] and fold['proof']['head_gradients_observed'] and fold['proof']['changed_backbone_tensors']==0
            rows=[r for r in report['rows'][fold['arm']] if r['category']==fold['held_out']]
            for r in rows:
                x=feature_cache[r['path']][fold['arm']][None].cuda().float();p=(head(x).sigmoid()*x[:,-1:]).cpu();s=float(image_score(p)[0]);delta=abs(s-r['score']);max_delta=max(max_delta,delta);assert delta<1e-5
                assert bool(s>bundle['threshold'])==r['raw_error']
                if r['label']:
                    full,coarse=targets[r['path']];pred=restore(p,sizes[r['path']])>.5;iou=float((pred&full).sum()/(pred|full).sum().clamp_min(1));assert abs(iou-r['mask_iou_at_half'])<1e-7
                    assert abs(mask_ap(p,coarse)-r['coarse_mask_ap'])<1e-5
                count+=1
            for label in [0,1]:
                row=next(r for r in rows if r['label']==label);response=predict.predict(R/row['path'],R/row['reference'],row['category'],fold['arm'],True)
                assert response['source']=='model' and not response['can_advance'] and abs(response['score']-row['score'])<1e-5;cli_count+=1
        for row in report['rows']['aligned']:
            if not row['alignment_success']:
                response=predict.predict(R/row['path'],R/row['reference'],row['category']);assert response['source']=='unavailable' and response['score'] is None and not response['can_advance'];gated+=1
        for arm,rows in report['rows'].items():assert aggregate(rows)==report['arms'][arm]['full_raw']
    tokens=[v.lower() for k in ['USERPROFILE','USERNAME','COMPUTERNAME'] if (v:=os.environ.get(k)) and len(v)>1];scanned=0
    for path in ROOT.rglob('*'):
        if not path.is_file() or any(p in path.parts for p in ['.deps','cache','__pycache__']):continue
        texts=[]
        if path.suffix=='.pt':
            with zipfile.ZipFile(path) as z:texts=[z.read(n).decode('utf-8',errors='ignore') for n in z.namelist() if n.endswith('.pkl')]
        elif path.suffix in ['.py','.json','.log']:texts=[path.read_text(encoding='utf-8-sig')]
        for text in texts:assert not any(v in text.lower() for v in tokens),'Local identity found';scanned+=1
    result={'all_checks_passed':True,'arm_image_results_replayed':count,'max_score_delta':max_delta,'reference_registration_recomputed':len(feature_cache),'same_reference_control':True,'frozen_encoder_unchanged':True,'trained_decoders_verified':len(folds),'cli_cases':cli_count,'failed_alignment_retake_cases':gated,'prior_artifacts_unchanged':True,'known_local_identity_matches':0,'text_or_metadata_items_scanned':scanned,'can_advance':False}
    dump(ROOT/'verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
