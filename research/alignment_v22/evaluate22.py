from pipeline22 import *
from blind_guard22 import install
def main():
 import atexit
 setup();assert not(ROOT/'results/test-start.json').exists();lock=read(ROOT/'results/frozen.json')
 assert sha(ROOT/'source/dependency-lock.json')==lock['dependency_lock_sha256'];dependencies=read(ROOT/'source/dependency-lock.json')
 for n,h in dependencies['vendor'].items():assert sha(ROOT/n)==h
 for n,h in dependencies['v21_sources'].items():assert sha(V21/n)==h
 for n,h in dependencies['v20_sources'].items():assert sha(V20/n)==h
 assert sha(V21/'results/local.pt')==dependencies['v21_local_sha256']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 assert sha(ROOT/'weights/sam_vit_b_01ec64.pth')==lock['sam_sha256'];assert sha(V21/'results/test-predictions.json')==lock['v21_predictions_sha256'];dump(ROOT/'results/test-start.json',{'frozen_sha256':sha(ROOT/'results/frozen.json'),'query_gt_used':False});guard=install();atexit.register(lambda:dump(ROOT/'results/blind-guard.json',guard));baseline=read(V21/'results/test-predictions.json');manifest=read(V20/'source/templates-external.json')['records'];old=read(R/'alignment_v19/source/templates-external.json')['records'];manifest.update({s:{**v,'templates':[{**t,'path':'../alignment_v19/'+t['path']} for t in v['templates']]} for s,v in old.items()});p=Pipeline22();out=[];maskrecords=[];policy=lock['policy']
 for i,r in enumerate(baseline):
  photo=V20/r['path'];assert sha(photo)==r['sha256'];refs=[{**t,'path':str((V20/t['path']).resolve())} for t in manifest[r['sequence']]['templates']];raw=p.predict(photo,r['sequence'],photo.parent.parent/'mesh/gt_mesh.ply',refs,r);selected=decide(raw,policy['threshold'],policy['min_frame']);onlyold={**raw,'candidates':[c for c in raw['candidates'] if c['proposal']==0]};ablation=decide(onlyold,policy['threshold'],policy['min_frame']);maskrecords.append({'selected':torch.tensor(raw['masks'][selected['selected_proposal']]),'ranked':torch.tensor(raw['top_proposal_mask']),'baseline':torch.tensor(raw['masks'][0])});raw.pop('masks');raw.pop('top_proposal_mask');out.append({'path':r['path'],'sequence':r['sequence'],'benchmark':r['benchmark'],'sha256':r['sha256'],'v22':selected,'v21_whole_gate':ablation,'raw':raw})
  if i%20==0:print('Blind v22',i,'/',len(baseline),flush=True)
 dump(ROOT/'results/test-predictions.json',out);torch.save(maskrecords,ROOT/'cache/test-masks.pt');dump(ROOT/'results/test-complete.json',{'predictions_sha256':sha(ROOT/'results/test-predictions.json'),'masks_sha256':sha(ROOT/'cache/test-masks.pt'),'frozen_sha256':sha(ROOT/'results/frozen.json'),'count':len(out),'query_gt_read':False});print('Blind v22 complete',len(out),flush=True)
if __name__=='__main__':main()
