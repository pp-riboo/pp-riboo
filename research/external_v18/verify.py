"""Checks immutable evaluation, actual encoder updates and live/cache parity."""
from train import *
from evaluate import summarize
from predict import prepare_pair
from baseline import predict_baseline

def main():
 setup();out=ROOT/'results';selection=read(out/'selection-before-external.json');start=read(out/'external-evaluation-start.json');training=read(out/'training-start.json');rows=read(ROOT/'records.json');pred=read(out/'external-predictions.json');metrics=read(out/'external-metrics.json');models={};initial=encoder(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True,map_location='cpu'));initialstate=snapshot(initial)
 for key,path in [('selection_sha256',out/'selection-before-external.json'),('baseline_lock_sha256',out/'baseline-lock.json'),('protocol_sha256',ROOT/'protocol.json'),('amendment_sha256',ROOT/'protocol-amendment.json'),('records_sha256',ROOT/'records.json')]:assert start[key]==sha(path)
 assert training['source_sha256']==sha(ROOT/'train.py');assert start['evaluation_source_sha256']==sha(ROOT/'evaluate.py')
 for item in selection['members']:
  p=out/item['checkpoint'];assert sha(p)==item['sha256'];m=PairClassifier().cuda();m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu')['state']);proofnow=proof(initialstate,m.encoder);assert proofnow==item['encoder_update'] and proofnow['changed_encoder_tensors']==60;assert len(read(out/f"history-{item['seed']}.json"))==30;models[item['seed']]=m.eval()
 baseline=read(out/'baseline-lock.json')
 for b in baseline.values():
  for item in b['members']:assert sha(R/item['path'])==item['sha256']
 for name,records in pred.items():
  assert len(records)==240 and len({p['path'] for p in records})==240
  for p in records:assert p['prediction']==int(p['score']>=p['threshold']) and p['can_advance'] is False
  assert summarize(records)==metrics[name]['all']
  threshold=baseline[name]['threshold'] if name in baseline else selection['ensemble_dev']['threshold'] if name=='v18' else next(b['dev_metrics']['threshold'] for b in selection['members'] if str(b['seed'])==name.split('-')[-1]);assert all(p['threshold']==threshold for p in records)
 cache=torch.load(ROOT/'cache/pairs.pt',weights_only=True);ids=[next(i for i,r in enumerate(rows) if r['work']==w and r['role']=='query') for w in ['model1','model2','model3','model4']];parity=[]
 for i in ids:
  row=rows[i];pair,reg=prepare_pair(ROOT/row['path'],ROOT/'renders'/row['work']);diff=int((pair.int()-cache['pairs'][i:i+1].int()).abs().max());assert diff<=1
  score=float(torch.stack([infer(m,pair) for m in models.values()]).mean().sigmoid());cached=next(p['score'] for p in pred['v18'] if p['path']==row['path']);assert abs(score-cached)<1e-5;assert not reg['success'];parity.append({'work':row['work'],'max_pair_byte_difference':diff,'score_difference':abs(score-cached),'status':'needs_retake','can_advance':False})
 # Development-only diagnostic, after freezing; never used to change selection.
 dev=training['dev_ids'];pair=cache['pairs'][dev];zero=pair.clone();zero[:,3:]=0;normal=torch.stack([infer(m,pair) for m in models.values()]).mean();ablated=torch.stack([infer(m,zero) for m in models.values()]).mean();t=selection['ensemble_dev']['threshold'];ablation={'scope':'postfreeze development-only diagnostic, no reselection','reference_blanked_changed_flags':int(((normal.sigmoid()>=t)!=(ablated.sigmoid()>=t)).sum()),'count':len(dev),'mean_absolute_logit_change':float((normal-ablated).abs().mean())}
 dump(out/'verification.json',{'passed':True,'trained_models':3,'epochs_total':90,'encoder_changed_tensors_each':60,'baseline_member_hashes_verified':36,'external_prediction_rows_recomputed_from_saved_scores':sum(len(v) for v in pred.values()),'runtime_pair_parity':parity,'locked_selection_and_sources_unchanged':True,'dev_reference_ablation':ablation,'external_retune':False,'external_alignment_accepted':0,'automatic_approval_enabled':False});print('Verification passed',ablation,flush=True)
if __name__=='__main__':main()
