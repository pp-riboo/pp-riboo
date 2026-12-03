from data import *
from baseline import Net as Base
from model import Net
from deployment import blend,baseline_model
lock=read(OUT/'frozen.json');assert sha(OUT/'model.pt')==lock['model_sha256'];assert sha(AREA/'train.py')==lock['train_source_sha256'];assert sha(AREA/'data.py')==lock['data_source_sha256']
records=read(AREA/'eval-records.json')['records'];assert all(r['split']=='test' for r in records)
old_hashes=set()
for version in ['guide_v39','guide_v40']:
 folder=ROOT/'research'/version
 for path in {r['normal'] for r in read(folder/'records.json')['records']}:old_hashes.add(sha(folder/path))
new_hashes={sha(AREA/r['normal']) for r in records};assert not new_hashes&old_hashes
keys=torch.load(OUT/'model.pt',weights_only=True)['keys'];d=load('test',records,AREA,keys);all_results={};probs={};shared_keys=torch.load(ROOT/'research/guide_v39/results/model.pt',weights_only=True)['keys'];shared_ix=torch.tensor([i for i,c in enumerate(d['context']) if keys[c] in shared_keys])
for version in ['v39','v40','v41']:
 path=OUT/'model.pt' if version=='v41' else ROOT/('research/guide_'+version+'/results/model.pt');ck=torch.load(path,weights_only=True)
 selected=subset(d,shared_ix) if version=='v39' else subset(d,torch.arange(len(d['y'])));selected['context']=torch.tensor([ck['keys'].index(keys[c]) for c in selected['context']])
 cls=Net if version=='v41' and lock['winner']!='balanced_global' else Base;m=cls(len(ck['keys'])).cuda();m.load_state_dict(ck['state']);p=predict(m,selected)
 if version=='v41' and lock['winner']=='blended_local':
  teacher=baseline_model();p=blend(p,predict(teacher,selected),lock);del teacher
 probs[version]=p
 result={'shared':metrics(d['y'][shared_ix],p if version=='v39' else p[shared_ix])}
 if version!='v39':
  result['all']=metrics(d['y'],p);result['by_stage']={}
  for key in sorted({r['model_key'] for r in records}):
   ix=torch.where(d['context']==keys.index(key))[0];result['by_stage'][key]=metrics(d['y'][ix],p[ix])
  result['missing_area']={}
  for name,lo,hi in [('small',.001,.01),('medium',.01,.05),('large',.05,2)]:
   ix=torch.where((d['y']==1)&(d['sizes']>=lo)&(d['sizes']<hi))[0];pred=p[ix].argmax(1);result['missing_area'][name]=dict(count=len(ix),correct=int((pred==1).sum()),normal=int((pred==0).sum()))
 all_results[version]=result;del m
report=dict(scope='Fresh synthetic views of known stages; not independent real photos or unseen products',models=all_results,visible_count=len(d['y']),hidden_excluded=d['hidden'],new_normal_view_hashes=len(new_hashes),overlap_with_previous_normal_images=0,model_frozen_before_evaluation=True,thresholds_adjusted_on_test=False,eval_records_sha256=sha(AREA/'eval-records.json'))
write('predictions.json',[dict(id=d['ids'][i],model_key=keys[int(d['context'][i])],truth=LABELS[int(d['y'][i])],v40=LABELS[int(probs['v40'][i].argmax())],v41=LABELS[int(probs['v41'][i].argmax())],v41_confidence=float(probs['v41'][i].max())) for i in range(len(d['y']))]);report['deployment_source_sha256']=sha(AREA/'deployment.py');report['evaluator_source_sha256']=sha(Path(__file__));write('comparison.json',report);print(json.dumps({v:r['shared'] for v,r in all_results.items()}))
