from utils26 import *

def main():
 records=read(ROOT/'source/pair-records.json');old=read(V21/'source/pair-records.json');tr=[i for i,r in enumerate(records) if r['split']=='train'];replay=[i for i,r in enumerate(old) if r['split']=='train'];rng=np.random.default_rng(20261129);used=set();reused=set();new_draws=old_draws=0
 # Exact reconstruction of the NumPy choices in frozen train26.py. Torch's
 # separate RNG controls image noise and points, not these pair selections.
 for epoch in range(12):
  order=rng.permutation(tr)
  for step,start in enumerate(range(0,len(order),12)):
   if step%4==3:ids=rng.choice(replay,12,replace=False).tolist();reused.update(ids);old_draws+=len(ids)
   else:ids=order[start:start+12].tolist();used.update(ids);new_draws+=len(ids)
 assert used==set(tr)
 before=read(ROOT/'results/local-before.json')['details'];after=read(ROOT/'results/local-development.json')['details'];assert [r['index'] for r in before]==[r['index'] for r in after];groups={}
 for a,b in zip(before,after):
  if a['kind']=='near':groups.setdefault(a['sequence'],[]).append(b['pck8']-a['pck8'])
 delta=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(20261130);boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
 result={'passed':True,'sampling_reconstruction_source_sha256':sha(ROOT/'train26.py'),'new_unique_pairs_used':len(used),'new_pair_draws':new_draws,'replay_unique_pairs_used':len(reused),'replay_pair_draws':old_draws,'replay_available_pairs':len(replay),'all_new_training_pairs_seen':True,'training_used_dev_pairs':False,'near_pck8_object_paired_bootstrap':{'objects':len(delta),'mean_delta':float(delta.mean()),'percentile95':np.quantile(boot,[.025,.975]).tolist(),'positive_objects':int((delta>0).sum()),'negative_objects':int((delta<0).sum()),'scope':'Same checkpoint-selection development set; descriptive uncertainty, not independent significance test.'}}
 dump(ROOT/'results/learning-audit.json',result);print(result,flush=True)
if __name__=='__main__':main()
