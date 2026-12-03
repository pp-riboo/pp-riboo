from recovery_r1 import *
from blind_guard22 import install
import atexit

def main():
 setup();assert not(ROOT/'results/test-start.json').exists();lock=read(ROOT/'results/frozen.json');assert sha(V26/'results/frozen.json')==lock['parent_frozen_sha256'];assert sha(V26/'results/test-predictions.json')==lock['parent_prediction_sha256'];assert sha(ROOT/'protocol.json')==lock['protocol_sha256']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 dump(ROOT/'results/test-start.json',{'frozen_sha256':sha(ROOT/'results/frozen.json')});guard=install();atexit.register(lambda:dump(ROOT/'results/blind-guard.json',guard));rows=read(V26/'results/test-predictions.json');old_masks=torch.load(V26/'cache/test-masks.pt',weights_only=True);p=Recovery();out=[];masks=[]
 for i,(r,saved) in enumerate(zip(rows,old_masks)):
  path=V20/r['path'];assert sha(path)==r['sha256'];photo=rgb(path);raw=r['raw'];mm,_,nold=p.proposals24(path,photo);assert len(mm)==len(raw['proposal_scores']);assert np.array_equal(mm[r['v26']['selected_proposal']],saved['selected'].numpy());assert np.array_equal(mm[raw['ranked_proposal']],saved['ranked'].numpy());raw['masks']=mm
  raw=p.recover(path,photo,raw,r['sequence'],path.parent.parent/'mesh/gt_mesh.ply',refs_for(r['sequence'],True));result=decide24(raw,lock['policy'])
  if not raw['recovery']['mask_mismatch']:assert result==r['v26']
  masks.append({'selected':torch.tensor(mm[result['selected_proposal']]),'ranked':torch.tensor(mm[raw['ranked_proposal']])});raw.pop('masks');out.append({**{k:r[k] for k in ['path','sequence','benchmark','sha256']},'v26r1':result,'raw':raw,'unchanged_selection':result==r['v26']})
  if i%20==0:print('Frozen candidate recovery',i,'/',len(rows),flush=True)
 dump(ROOT/'results/test-predictions.json',out);torch.save(masks,ROOT/'cache/test-masks.pt');dump(ROOT/'results/test-complete.json',{'frozen_sha256':sha(ROOT/'results/frozen.json'),'predictions_sha256':sha(ROOT/'results/test-predictions.json'),'masks_sha256':sha(ROOT/'cache/test-masks.pt'),'count':len(out),'test_labels_used':False});print('All recovery predictions saved before scoring',len(out),flush=True)
if __name__=='__main__':main()
