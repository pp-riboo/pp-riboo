from whole22 import *
from geometry21 import crop
def main():
 setup();allrows=read(V20/'development-records.json');groups={}
 for r in allrows:groups.setdefault(r['sequence'],[]).append(r)
 rng=np.random.default_rng(20261129);bank=[];notes=[];counter=0;focal=read(V21/'source/training-camera.json')['normalized_focal'];seqs=sorted(groups);meshes={}
 for seq in seqs:
  rows=sorted(groups[seq],key=lambda r:hashlib.sha256(('verify22/'+r['path']).encode()).hexdigest());role=rows[0]['split'];rows=rows[:6 if role=='train' else 4];folder=(V20/rows[0]['path']).parent.parent;m=normalized_mesh(folder/'mesh/gt_mesh.ply');others=[s for s in seqs if groups[s][0]['split']==role and s!=seq];other=others[int(rng.integers(len(others)))];otherfolder=(V20/groups[other][0]['path']).parent.parent;distractor=normalized_mesh(otherfolder/'mesh/gt_mesh.ply')
  for r in rows:
   photo=rgb(V20/r['path']);pose=np.array(r['camera_to_world']);Ktrue=np.loadtxt((V20/r['path']).parent.parent/'intrinsic'/f'{Path(r["path"]).stem}.txt');gt=np.array(Image.open(V20/r['mask']).convert('L'))>0;yy,xx=np.where(gt);side=max(xx.max()-xx.min()+1,yy.max()-yy.min()+1);Kfull=np.array([[focal[0]*photo.shape[1],0,photo.shape[1]/2],[0,focal[1]*photo.shape[0],photo.shape[0]/2],[0,0,1.]]);baseR=pose[:3,:3].T;pos=(pose[:3,3]-m['center'])/m['diameter'];baseT=-baseR@pos
   for j in range(12):
    wrong=j>=10;mm=distractor if wrong else m;rr=baseR.copy();tt=baseT.copy();kind='exact' if j<2 else 'perturbed' if j<10 else 'wrong_target_real_photo'
    if j>=2:
     angle=[0,0,2,5,10,20,45,90,180,30,0,15][j];axis=rng.normal(size=3);axis/=np.linalg.norm(axis);rr=cv2.Rodrigues(axis*np.radians(angle))[0]@rr;tt+=(rng.normal(size=3)*([.0,.0,.005,.01,.02,.04,.1,.2,.1,.4,.0,.04][j]));tt[2]=max(tt[2],.2)
    c=whole_context(photo,mm,rr,tt,Kfull)
    if c is None or c['mask'].sum()<64:continue
    target=dense_truth(c,m,pose,Ktrue,side,wrong);bank.append({'query':tensor(c['query']),'reference':tensor(c['reference']),'mask':torch.from_numpy(c['mask']),'target':torch.tensor(target).half()});notes.append({'path':r['path'],'sequence':seq,'split':role,'kind':kind,'frame_fraction':c['frame_fraction'],'target_fraction':float(target[c['mask']>0].mean()),'wrong_mesh':other if wrong else None})
   counter+=1
  print('Verifier pairs',seq,len(bank),flush=True)
 torch.save({k:torch.stack([x[k] for x in bank]) for k in bank[0]},ROOT/'cache/verifier-pairs.pt');dump(ROOT/'source/verifier-records.json',notes);dump(ROOT/'source/verifier-preparation.json',{'pairs':len(bank),'base_photos':counter,'synthetic_pose_and_wrong_target_labels':True,'actual_missing_error_labels':False,'source_sha256':sha(Path(__file__))});print('Whole-shape pairs complete',len(bank),flush=True)
if __name__=='__main__':main()
