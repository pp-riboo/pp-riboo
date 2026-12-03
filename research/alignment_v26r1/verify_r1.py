from utils_r1 import *

def main():
 lock=read(ROOT/'results/frozen.json');assert sha(V26/'results/frozen.json')==lock['parent_frozen_sha256'];assert sha(V26/'results/test-predictions.json')==lock['parent_prediction_sha256'];assert sha(ROOT/'protocol.json')==lock['protocol_sha256'];assert sha(ROOT/'results/development.json')==lock['development_sha256']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 parent=read(V26/'results/frozen.json');assert parent['policy']==lock['policy']
 for key,base in [('models',V26/'results'),('sources',V26),('artifacts',V26/'results'),('dependencies',R)]:
  for n,h in parent[key].items():assert sha(base/n)==h
 complete=read(ROOT/'results/test-complete.json');assert complete['frozen_sha256']==sha(ROOT/'results/frozen.json');assert complete['predictions_sha256']==sha(ROOT/'results/test-predictions.json');assert complete['masks_sha256']==sha(ROOT/'cache/test-masks.pt');rows=read(ROOT/'results/test-predictions.json');assert len(rows)==588 and all(not r['v26r1']['can_advance'] for r in rows)
 def finite(v):
  if isinstance(v,float):assert np.isfinite(v)
  elif isinstance(v,dict):
   for x in v.values():finite(x)
  elif isinstance(v,list):
   for x in v:finite(x)
 finite(rows);metrics=read(ROOT/'results/metrics.json')['methods'];promote=all(metrics['v26r1'][b]['all']['object_precise5']>=metrics['v23'][b]['all']['object_precise5'] and metrics['v26r1'][b]['all']['object_bad10']<=metrics['v23'][b]['all']['object_bad10'] for b in ['legacy18','new15'])
 dump(ROOT/'results/verification.json',{'passed':True,'parent_weights_policy_and_sources_unchanged':True,'new_weight_training':False,'inherited_training':'v26 CNN12/region40/pose60 epochs','predictions':588,'finite':True,'all_can_advance_false':True,'recommend_replacing_v23':bool(promote),'app_applied':False});print('Recovery verification passed; v23 replacement recommended',promote,flush=True)
if __name__=='__main__':main()
