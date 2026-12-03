from pipeline25 import *
from blind_guard22 import install
import atexit

def main():
 setup();assert not(ROOT/'results/test-start.json').exists();lock=read(ROOT/'results/frozen.json')
 assert sha(ROOT/'protocol.json')==lock['protocol_sha256']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 for n,h in lock['artifacts'].items():assert sha(ROOT/'results'/n)==h
 for n,h in lock['dependencies'].items():assert sha(R/n)==h
 dump(ROOT/'results/test-start.json',{'frozen_sha256':sha(ROOT/'results/frozen.json'),'all_query_labels_blocked':True});guard=install();atexit.register(lambda:dump(ROOT/'results/blind-guard.json',guard));rows=read(V21/'results/test-predictions.json');p=Pipeline25();out=[];masks=[]
 for i,r in enumerate(rows):
  path=V20/r['path'];assert sha(path)==r['sha256'];raw=p.predict24(path,r['sequence'],path.parent.parent/'mesh/gt_mesh.ply',refs_for(r['sequence'],True),None);selected=decide24(raw,lock['policy']);masks.append({'selected':torch.tensor(raw['masks'][selected['selected_proposal']]),'ranked':torch.tensor(raw['masks'][raw['ranked_proposal']])});raw.pop('masks');raw.pop('pose_features');out.append({'path':r['path'],'sequence':r['sequence'],'benchmark':r['benchmark'],'sha256':r['sha256'],'v25':selected,'raw':raw})
  if i%10==0:print('Frozen v25 blind predictions',i,'/',len(rows),flush=True)
 dump(ROOT/'results/test-predictions.json',out);torch.save(masks,ROOT/'cache/test-masks.pt');dump(ROOT/'results/test-complete.json',{'frozen_sha256':sha(ROOT/'results/frozen.json'),'predictions_sha256':sha(ROOT/'results/test-predictions.json'),'masks_sha256':sha(ROOT/'cache/test-masks.pt'),'count':len(out),'test_labels_used':False});print('All predictions saved before scoring',len(out),flush=True)
if __name__=='__main__':main()
