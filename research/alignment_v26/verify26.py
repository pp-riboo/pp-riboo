from utils26 import *

def main():
 lock=read(ROOT/'results/frozen.json')
 for group,base in [('models',ROOT/'results'),('artifacts',ROOT/'results'),('sources',ROOT),('dependencies',R)]:
  for n,h in lock[group].items():assert sha(base/n)==h
 assert sha(ROOT/'protocol.json')==lock['protocol_sha256'];assert sha(ROOT/'head-protocol.json')==lock['head_protocol_sha256']
 trained={}
 for name,parent in [('local',V21),('region',V23),('pose',V23)]:
  ck=torch.load(ROOT/f'results/{name}.pt',weights_only=True,map_location='cpu');old=torch.load(parent/f'results/{name}.pt',weights_only=True,map_location='cpu');changed=[k for k,v in ck['state'].items() if v.is_floating_point() and not torch.equal(v,old['state'][k])];assert changed==ck['changed_tensors'];assert all(torch.isfinite(v).all() for v in ck['state'].values())
  meta=read(ROOT/f'results/{name}-training.json');source='train26.py' if name=='local' else f'train_{name}s26.py';key='source_sha256' if name=='local' else 'training_source_sha256';assert meta[key]==sha(ROOT/source);assert meta['checkpoint_sha256']==sha(ROOT/f'results/{name}.pt')
  trained[name]={'changed_tensors':len(changed),'selected_epoch':ck['epoch'],'sha256':sha(ROOT/f'results/{name}.pt'),'epochs':meta['epochs'],'parameters':meta['parameters']}
 complete=read(ROOT/'results/test-complete.json');assert complete['predictions_sha256']==sha(ROOT/'results/test-predictions.json');assert complete['frozen_sha256']==sha(ROOT/'results/frozen.json');assert complete['masks_sha256']==sha(ROOT/'cache/test-masks.pt')
 rows=read(ROOT/'results/test-predictions.json');assert len(rows)==588;assert all(not r['v26']['can_advance'] for r in rows)
 def check(v):
  if isinstance(v,float):assert np.isfinite(v)
  elif isinstance(v,dict):
   for x in v.values():check(x)
  elif isinstance(v,list):
   for x in v:check(x)
 check(rows)
 sys.path.insert(0,str(R));from model_contract import validate_contract
 dump(ROOT/'results/verification.json',{'passed':True,'trained':trained,'contract':validate_contract(read(ROOT/'results/feature-contract.json'),R),'frozen_sources_and_dependencies_unchanged':True,'all_predictions_finite':True,'predictions':len(rows),'all_can_advance_false':True,'app_applied':False,'external_training_or_uploads':False});print('Training, frozen dependencies, 588 finite outputs and contracts verified',flush=True)
if __name__=='__main__':main()
