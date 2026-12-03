"""Immutable experiment, metric, and real-weight-update verification."""
from utils20 import *
from score20 import summarize
from view20 import SpatialView

def main():
 setup();out=ROOT/'results';selection=read(out/'selection-before-external.json');start=read(out/'external-start.json');complete=read(out/'external-complete.json');score=read(out/'score-start.json');assert start['selection_sha256']==sha(out/'selection-before-external.json');assert selection['recipe_sha256']==sha(ROOT/'recipe.json');assert selection['protocol_sha256']==sha(ROOT/'protocol.json')
 for name,h in start['sources'].items():assert sha(ROOT/name)==h
 for name,h in read(out/'source-lock.json')['training_sources'].items():assert sha(ROOT/name)==h
 guard=read(out/'blind-guard.json');assert guard['blocked_attempts']==0 and guard['source_sha256']==sha(ROOT/'blind_guard20.py')
 for row in read(ROOT/'source/acquisition.json')['records']:assert sha(ROOT/row['path'])==row['sha256']
 for name,h in start['v19_sources'].items():assert sha(R/'alignment_v19'/name)==h
 for name,h in selection['checkpoints'].items():assert sha(out/name)==h
 for name,h in selection['v19_checkpoints'].items():assert sha(R/'alignment_v19/results'/name)==h
 for name,h in selection['v18_checkpoints'].items():assert sha(R/'external_v18/results'/name)==h
 for key,path in [('v19_selection_sha256',R/'alignment_v19/results/selection-before-external.json'),('v18_selection_sha256',R/'external_v18/results/selection-before-external.json'),('v18_foreground_sha256',R/'calibration_v15/results/segmentation.pt'),('imagenet_sha256',R/'lego_mad_v2/weights/resnet18-f37072fd.pth'),('selector_source_sha256',ROOT/'select20.py')]:assert sha(path)==selection[key]
 assert complete['predictions_sha256']==score['frozen_predictions_sha256']==sha(out/'external-predictions.json');assert score['source_sha256']==sha(ROOT/'score20.py');assert complete['foreground_sha256']==sha(ROOT/'cache/external-foreground.pt')
 assert read(out/'detector-start.json')['source_sha256']==sha(ROOT/'train_detector20.py');assert read(out/'view-start.json')['source_sha256']==sha(ROOT/'train_view20.py');assert len(read(out/'detector-history.json'))==40 and len(read(out/'view-history.json'))==40
 before=torch.load(R/'alignment_v19/results/detector.pt',weights_only=True,map_location='cpu')['state'];after=torch.load(out/'detector.pt',weights_only=True,map_location='cpu')['state'];det=sum(not torch.equal(v,after[k]) for k,v in before.items() if k.startswith(('stem','layer')) and v.is_floating_point());assert det>0;before=SpatialView(pretrained=True).encoder.state_dict();after=torch.load(out/'view.pt',weights_only=True,map_location='cpu')['state'];view=sum(not torch.equal(v,after['encoder.'+k]) for k,v in before.items() if v.is_floating_point());assert view>0
 pred=read(out/'external-predictions.json');per=read(out/'per-image-metrics.json');metrics=read(out/'metrics.json')['methods'];sequences=read(ROOT/'source/selection.json')['sequences'];rows=read(ROOT/'development-records.json');assert not {r['sequence'] for r in rows}&{s for s,v in sequences.items() if v=='external'}
 previous=read(R/'alignment_v19/results/external-predictions.json');replay={}
 for method in ['v18','v19']:
  old={r['path']:r for r in previous[method]};checked=[r for r in pred[method] if r['benchmark']=='legacy18'];differences=[]
  for row in checked:
   before=old[row['path'].removeprefix('../alignment_v19/')];differences.append(abs(row['error_score']-before['error_score']));assert row['template']==before['template'];assert row['registration']['success']==before['registration']['success']
  assert len(checked)==288 and max(differences)<1e-6;replay[method]={'matched_images':len(checked),'maximum_score_difference':max(differences),'template_and_registration_unchanged':True}
 dump(out/'baseline-replay-verification.json',{'passed':True,'methods':replay})
 for name,records in pred.items():
  assert len(records)==588 and all(r['can_advance'] is False for r in records)
  for b in ['new15','legacy18']:assert summarize([r for r in per[name] if r['benchmark']==b])==metrics[name][b]['all']
  assert all(r['error_flag']==(r['error_score']>=selection['v18_error_threshold']) for r in records)
 rng=np.random.default_rng(20261129);uncertainty={}
 for benchmark in ['new15','legacy18']:
  seq=sorted(metrics['v20'][benchmark]['by_sequence']);ids=rng.integers(0,len(seq),(5000,len(seq)));uncertainty[benchmark]={}
  for baseline in ['v18','v19']:
   values={}
   for key,sign in [('mask_iou',1),('background_fpr',-1),('view_mean_deg',-1)]:
    delta=np.array([sign*(metrics['v20'][benchmark]['by_sequence'][s][key]-metrics[baseline][benchmark]['by_sequence'][s][key]) for s in seq]);values[key]={'improvement_mean':float(delta.mean()),'paired_object_bootstrap95percent':np.quantile(delta[ids].mean(1),[.025,.975]).tolist()}
   uncertainty[benchmark][baseline]=values
 dump(out/'paired-uncertainty.json',{'unit':'whole object sequence; frames not independent','replicates':5000,'comparisons':uncertainty});dump(out/'verification.json',{'passed':True,'detector_encoder_tensors_changed':det,'view_encoder_tensors_changed':view,'epochs_total':80,'predictions_verified':1764,'v18_v19_weights_and_sources_unchanged':True,'new_test_objects_excluded_from_training_and_selection':True,'prediction_commit_before_gt_scoring':score['gt_opened_only_after_predictions_saved'],'test_retuning':False,'can_advance':False});print('v20 verification passed; encoder tensors changed',det,view,flush=True)

if __name__=='__main__':main()
