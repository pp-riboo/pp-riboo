"""Reproduce both saved experiments, protect previous results, scan new identity metadata."""
from common import *
import zipfile
import predict
from train_lego import infer,ious
from train_origami import features,probe

def main():
    setup();assert torch.cuda.is_available();initial=torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True)
    initial_encoder=encoder(initial);before=snapshot(initial_encoder);checks={};deltas=[]
    for task in ['lego','origami']:
        out=ROOT/'results'/task;started=read(out/'started.json')
        assert sha(ROOT/('train_'+task+'.py'))==started['source_sha256']==sha(out/'training-source-at-start.py')
        assert sha(ROOT/'common.py')==started['common_sha256'] and sha(ROOT/'protocol.json')==started['protocol_sha256']
        for rel,digest in read(out/'previous-lock.json').items():assert sha(R/rel)==digest
    out=ROOT/'results/lego';report=read(out/'comparison.json');records=read(out/'records.json');by_path={r['path']:r for r in records};previous=read(R/'target_errors_v3/results/lego/folds.json')
    count=0;cli_cases=0
    for fold,oldfold in zip(read(out/'folds.json'),previous):
        for key in ['fit_paths','development_paths','evaluation_paths']:assert fold[key]==oldfold[key]
        fit,dev,test=(set(fold[k]) for k in ['fit_paths','development_paths','evaluation_paths'])
        assert not(fit&dev or fit&test or dev&test)
        ck=out/(fold['held_out']+'.pt');assert sha(ck)==fold['checkpoint_sha256'];bundle=torch.load(ck,weights_only=True,map_location='cpu')
        m=ReferenceMask().cuda().eval();m.load_state_dict(bundle['state']);evidence=proof(before,m.encoder)
        assert evidence['changed_encoder_tensors']==fold['proof']['changed_encoder_tensors']>0
        assert fold['proof']['cuda'] and fold['proof']['encoder_gradients_observed']
        rows=[r for r in report['rows'] if r['category']==fold['held_out']]
        for r in rows:
            assert sha(R/r['path'])==r['sha256'];ref=by_path[r['reference']]
            assert ref['category']==r['category'] and ref['role']=='fit' and ref['label']==0 and r['path']!=ref['path']
        x=images([R/r['path'] for r in rows],384);rx=images([R/r['reference'] for r in rows],384);scores,maps=infer(m,x,rx)
        for r,score,p in zip(rows,scores,maps):
            deltas.append(abs(float(score)-r['score']));assert deltas[-1]<1e-5
            assert bool(score>bundle['threshold'])==r['raw_error']
            if r['label']:
                assert sha(R/r['mask'])==r['mask_sha256']
                with Image.open(R/r['mask']) as im:gt=torch.from_numpy((np.array(im.convert('L').resize((96,96),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None]
                assert abs(float(ious(p[None],gt)[0])-r['mask_iou_at_half'])<1e-7
            count+=1
        for label in [0,1]:
            r=next(r for r in rows if r['label']==label);v=predict.predict('lego',R/r['path'],R/r['reference'],r['category'])
            assert not v['can_advance'] and v['status']=='uncertain' and abs(v['score']-r['score'])<1e-5;cli_cases+=1
        del m
    recalculated=binary(torch.tensor([r['label'] for r in report['rows']]),torch.tensor([r['raw_error'] for r in report['rows']]))
    assert recalculated==report['current']
    checks['lego']={'evaluation_photos_replayed':count,'max_score_delta':max(deltas),'same_splits_as_v3':True,'cli_cases':cli_cases,'metrics':recalculated}
    print('verified LEGO',count,flush=True)
    out=ROOT/'results/origami';report=read(out/'comparison.json');split=read(out/'split.json');fit=[r for r in split if r['role']=='fit'];dev=[r for r in split if r['role']=='development'];test=[r for r in split if r['role']=='evaluation_reused']
    sets=[{r['model_id'] for r in rows} for rows in [fit,dev,test]]
    assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    base=R/'domain_expansion/origami/extracted';classes=read(R/'domain_expansion/origami/class_mapping.json')['class_to_idx']
    for r in split:assert sha(base/r['path'])==r['sha256']
    ck=out/'encoder.pt';assert sha(ck)==report['checkpoint_sha256'];bundle=torch.load(ck,weights_only=True,map_location='cpu');m=encoder().cuda().eval();m.load_state_dict(bundle['encoder'])
    assert proof(before,m)['changed_encoder_tensors']==report['proof']['changed_encoder_tensors']>0
    assert report['proof']['cuda'] and report['proof']['encoder_gradients_observed']
    x=images([base/r['path'] for r in fit],256,True);tx=images([base/r['path'] for r in test],256,True)
    y=torch.tensor([classes[r['label']] for r in fit]);ty=torch.tensor([classes[r['label']] for r in test]);bank=features(m,x);q=features(m,tx);p=probe(bank,y,q)
    assert p.tolist()==[r['self_supervised'] for r in report['rows']]
    measure=metrics(ty,p)
    for k,v in measure.items():assert abs(v-report['metrics']['self_supervised'][k])<1e-7
    response=predict.predict('origami',base/test[0]['path']);assert response['fold_error_source']=='unavailable' and response['fold_error_score'] is None and not response['can_advance']
    assert np.allclose(response['embedding'],q[0].numpy(),atol=1e-5)
    checks['origami']={'self_supervised_evaluation_photos_replayed':len(test),'fit_model_ids_disjoint_from_dev_and_evaluation':True,'metrics':measure,'error_detector_trained':False}
    tokens=[v.lower() for k in ['USERPROFILE','USERNAME','COMPUTERNAME'] if (v:=os.environ.get(k)) and len(v)>1];scanned=0
    for path in ROOT.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:continue
        texts=[]
        if path.suffix=='.pt':
            with zipfile.ZipFile(path) as z:texts=[z.read(n).decode('utf-8',errors='ignore') for n in z.namelist() if n.endswith('.pkl')]
        elif path.suffix in ['.py','.json','.log']:texts=[path.read_text(encoding='utf-8-sig')]
        for text in texts:assert not any(v in text.lower() for v in tokens),'Known local identity found';scanned+=1
    dump(ROOT/'verification.json',{'all_checks_passed':True,'checks':checks,'previous_locked_artifacts_unchanged':True,'known_local_identity_matches':0,'text_or_metadata_items_scanned':scanned,'can_advance':False})
    print(json.dumps(checks,indent=2),flush=True)
if __name__=='__main__':main()
