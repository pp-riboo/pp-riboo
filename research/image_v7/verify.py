"""Leakage audit, full held prediction replay, localization preservation and runtime gates."""
from common import *
from aggregation import classify,FEATURE_NAMES
from geometry import rgb,restore
from model import SpatialHead,infer,image_score
from train import aggregate,extract
from aggregation import support_mask
from predict import predict
import zipfile,re

def main():
    setup();out=ROOT/'results/lego';report=read(out/'comparison.json');folds=read(out/'folds.json');inner=read(out/'inner-folds.json');records=read(out/'records.json');alignments=read(out/'alignments.json');lookup={r['path']:i for i,r in enumerate(records)};record={r['path']:r for r in records}
    old=read(R/'pose_v6/results/lego/comparison.json');oldrows={r['path']:r for r in old['rows']['aligned']};rows={r['path']:r for r in report['rows']};assert rows.keys()==oldrows.keys()
    for rel,digest in read(out/'previous-lock.json').items():assert sha(R.parent/rel)==digest,'Prior artifact changed'
    started=read(out/'started.json')
    for file,key in [('train.py','source_sha256'),('common.py','common_sha256'),('protocol.json','protocol_sha256'),('aggregation.py','aggregation.py_sha256'),('model.py','model.py_sha256'),('geometry.py','geometry.py_sha256')]:assert sha(ROOT/file)==started[key]
    assert len(inner)==24 and len(folds)==6
    for fold in folds:
        held=fold['held_out'];forbidden=set(fold['evaluation_paths']+fold['development_paths']);assert not(forbidden&set(fold['meta_training_paths']))
        expected=set()
        for item in [i for i in inner if i['outer_held']==held]:
            fit=set(item['fit_paths']);pred=set(item['prediction_paths']);assert not(fit&(pred|forbidden));assert not(pred&forbidden)
            assert not({record[p]['pixel_sha256'] for p in fit}&{record[p]['pixel_sha256'] for p in pred|forbidden})
            assert all(record[p]['role']=='fit' or record[p]['category'] not in [held,fold['development_category'],item['crossfit_category']] for p in fit)
            assert item['proof']['cuda'] and item['proof']['gradients_observed'] and item['proof']['changed_head_tensors']>0
            assert sha(out/f"inner-{held}-{item['crossfit_category']}.pt")==item['checkpoint_sha256'];expected|=pred
        assert expected==set(fold['meta_training_paths']);assert fold['proof']['cuda'] and fold['proof']['gradients_observed'] and fold['proof']['changed_head_tensors']>0
        assert sha(out/f'localizer-{held}.pt')==sha(R/'pose_v6/results/lego'/f'aligned-{held}.pt')==fold['localizer_sha256']
        assert sha(out/f'image-{held}.pt')==fold['classifier_sha256'];assert sha(out/f'selection-{held}.json')==fold['selection_sha256']
        selection=read(out/f'selection-{held}.json');best=max(selection['history'],key=lambda h:(h['development_auc'],-h['development_balanced_bce']));assert (best['kind'],best['epoch'])==(fold['kind'],fold['selected_epoch'])
    supports=[]
    for a in alignments:
        reference,_=rgb(R/a['reference']);supports.append(support_mask(reference,a))
    x=torch.load(R/'pose_v6/cache/aligned.pt',weights_only=True);ux=torch.load(R/'pose_v6/cache/unaligned.pt',weights_only=True);max_delta=0.;max_local_delta=0.;ious=[];verified=0
    for fold in folds:
        held=fold['held_out'];bundle=torch.load(out/f'image-{held}.pt',weights_only=True);features=torch.load(out/f'features-{held}.pt',weights_only=True)
        assert bundle['feature_names']==FEATURE_NAMES
        score=classify(bundle,features['test_raw']);cal=classify(bundle,features['held_calibration_raw'],leave_one_out=True);assert abs(float(torch.quantile(cal,.95))-bundle['threshold'])<1e-7
        ids=torch.tensor([lookup[p] for p in fold['evaluation_paths']]);head=SpatialHead().cuda().eval();head.load_state_dict(torch.load(out/f'localizer-{held}.pt',weights_only=True)['state'])
        raw=extract(head,ids,x,ux,supports,alignments);assert torch.allclose(raw,features['test_raw'],atol=1e-6);fresh=classify(bundle,raw);prob=infer(head,x[ids]);localscores=image_score(prob)
        for j,(path,s) in enumerate(zip(fold['evaluation_paths'],score)):
            row=rows[path];delta=abs(float(s)-row['score']);max_delta=max(max_delta,delta);assert delta<1e-6 and abs(float(fresh[j])-row['score'])<1e-6
            assert bool(s>bundle['threshold'])==row['raw_error'];d=abs(float(localscores[j])-oldrows[path]['score']);max_local_delta=max(max_local_delta,d);assert d<1e-5
            if row['label']:
                with Image.open(R/row['mask']) as im:
                    size=im.size;truth=torch.from_numpy((np.array(im.convert('L').resize((96,96),Image.Resampling.NEAREST))>127))[None]
                pred=restore(prob[j],size)>.5;iou=float((pred&truth).sum()/(pred|truth).sum().clamp_min(1));assert abs(iou-row['mask_iou_at_half'])<1e-7;ious.append(iou)
            verified+=1
        print('verified',held,flush=True)
    assert aggregate(report['rows'])==report['current']['full_raw'];assert abs(float(np.mean(ious))-report['current']['mean_missing_iou'])<1e-7
    del x,ux;torch.cuda.empty_cache();cases=0;failed=0
    for row in report['rows']:
        if not row['alignment_success']:
            r=predict(R/row['path'],R/row['reference'],row['category']);assert r['score'] is None and r['status']=='needs_retake' and not r['can_advance'];failed+=1
    for fold in folds:
        for label in [0,1]:
            row=next(r for r in report['rows'] if r['category']==fold['held_out'] and r['alignment_success'] and r['label']==label)
            r=predict(R/row['path'],R/row['reference'],row['category']);assert r['source']=='model' and not r['can_advance'];assert abs(r['score']-row['score'])<2e-5;cases+=1
    tokens=[os.environ.get(k,'') for k in ['USERNAME','USERPROFILE','COMPUTERNAME']];tokens=[t for t in tokens if len(t)>1]
    for p in list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list(out.glob('*')):
        if p.suffix=='.pt':
            with zipfile.ZipFile(p) as z:text='\n'.join(z.read(n).decode('utf-8',errors='ignore') for n in z.namelist() if n.endswith('.pkl'))
        elif p.suffix in ['.json','.py']:text=p.read_text(encoding='utf-8')
        else:continue
        assert not any(t.lower() in text.lower() for t in tokens),'Known identity detected'
        assert not re.search(r'(?i)[a-z]:[\\/]+Users[\\/]+',text),'Personal home path detected'
    ans={'all_checks_passed':True,'held_predictions_replayed':verified,'inner_split_audits':len(inner),'image_gradient_proofs':len(folds),'held_raw_feature_replay':True,'max_image_score_delta':max_delta,'max_v6_localization_score_delta':max_local_delta,'missing_mask_iou_replays':len(ious),'normal_missing_cli_cases':cases,'alignment_failure_gates':failed,'prior_artifacts_unchanged':True,'known_local_identity_matches':0,'external_uploads':False,'torch':str(torch.__version__),'numpy':np.__version__}
    dump(ROOT/'verification.json',ans);print(json.dumps(ans,indent=2),flush=True)
if __name__=='__main__':main()
