from utils26 import *
from geometry26 import normalized_mesh,crop,render,template,ref_camera,smooth
from geometry21 import project
import time

def selection():
 allrows=read(V20/'development-records.json');chosen=[]
 for seq in sorted({r['sequence'] for r in allrows}):
  ids=[i for i,r in enumerate(allrows) if r['sequence']==seq]
  limit=12 if allrows[ids[0]]['split']=='train' else 4
  chosen+=sorted(ids,key=lambda i:hashlib.sha256(('local26/'+allrows[i]['path']).encode()).hexdigest())[:limit]
 return allrows,sorted(chosen)

def main():
 setup();assert torch.cuda.is_available();assert not(ROOT/'cache/pairs.pt').exists()
 allrows,chosen=selection();probs=torch.load(V20/'cache/development-foreground.pt',weights_only=True).numpy();refs=read(V20/'source/templates-development.json')['records'];rng=np.random.default_rng(20261129)
 records=[];bank=[];audit=[];last=None;t0=time.perf_counter();inputs=[]
 for j,i in enumerate(chosen):
  r=allrows[i];seq=r['sequence'];path=V20/r['path'];folder=path.parent.parent
  if seq!=last:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=seq
  assert sha(path)==r['sha256'];photo=rgb(path);gt=np.array(Image.open(V20/r['mask']).convert('L'))>0;pose=np.array(r['camera_to_world']);rot=pose[:3,:3];pos=(pose[:3,3]-m['center'])/m['diameter'];K=np.loadtxt(folder/'intrinsic'/f'{path.stem}.txt')
  dp=V21/'public/mobilebrick'/seq/'gt_depth'/f'{path.stem}.png';depth=cv2.imread(str(dp),cv2.IMREAD_UNCHANGED);assert depth is not None;depth=depth.astype('float32')*.001
  cmask=gt if r['split']=='train' and i%2==0 else probs[i,0]>.4
  q,qmask,A=crop(photo,cmask,.5);qd=cv2.warpAffine(depth,A[:2],(224,224),flags=cv2.INTER_NEAREST);qgt=cv2.warpAffine(gt.astype('uint8'),A[:2],(224,224),flags=cv2.INTER_NEAREST);Kq=A@K
  yy,xx=np.where((qd>0)&(qgt>0)&(qmask>0));uv=np.stack([xx,yy],1);xyz=(np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(Kq).T)*qd[yy,xx,None];world=((xyz@rot.T+pose[:3,3])-m['center'])/m['diameter']
  tt=refs[seq]['templates'];near=np.argsort([-np.trace(rot.T@np.array(t['rotation'])) for t in tt])[:3];k=int(near[i%3]);t=tt[k]
  for kind in ['near','exact']:
   if kind=='near':ref,rm,rx,Kref=template(m,t);rr,rpos,_=ref_camera(t)
   else:ref,rm,rx=render(m,rot,pos,Kq);ref=smooth(ref,rm);Kref=Kq;rr,rpos=rot,pos
   puv,pz=project(world,rr,rpos,Kref);px=np.rint(puv).astype(int);ok=(px>=0).all(1)&(px<224).all(1)&(pz>0);ind=np.where(ok)[0];ok[ind]&=rm[px[ind,1],px[ind,0]]>0;ind=np.where(ok)[0];ok[ind]&=np.linalg.norm(rx[px[ind,1],px[ind,0]]-world[ind],axis=1)<.025;before=int(ok.sum());ind=np.where(ok)[0]
   back,_=project(rx[px[ind,1],px[ind,0]],rot,pos,Kq);cycle=np.linalg.norm(back-uv[ind],axis=1);ok[ind]&=cycle<=2.;ind=np.where(ok)[0]
   audit.append({'row':i,'split':r['split'],'kind':kind,'before_cycle':before,'after_cycle':len(ind),'cycle_median_before':float(np.median(cycle)) if len(cycle) else None})
   if len(ind)<64:continue
   rng.shuffle(ind);cells=(uv[ind,1]//6)*38+uv[ind,0]//6;_,unique=np.unique(cells,return_index=True);ind=ind[unique];ind=rng.choice(ind,256,replace=len(ind)<256)
   bank.append({'query':tensor(q),'reference':tensor(ref),'qmask':torch.from_numpy(qmask),'rmask':torch.from_numpy(rm),'query_xy':torch.tensor(uv[ind],dtype=torch.float32),'reference_xy':torch.tensor(puv[ind],dtype=torch.float32)})
   records.append({'row':i,'sequence':seq,'split':r['split'],'kind':kind,'template':k,'path':path.resolve().relative_to(R).as_posix(),'sha256':r['sha256']})
  inputs.append({'path':path.resolve().relative_to(R).as_posix(),'sha256':sha(path),'depth_sha256':sha(dp),'mask_sha256':sha(V20/r['mask']),'mesh_sha256':sha(folder/'mesh/gt_mesh.ply')})
  if j%40==0:print('Surface correspondence preparation',j+1,'/',len(chosen),'pairs',len(bank),flush=True)
 torch.save({k:torch.stack([b[k] for b in bank]) for k in bank[0]},ROOT/'cache/pairs.pt');dump(ROOT/'source/pair-records.json',records);dump(ROOT/'source/input-hashes.json',inputs);dump(ROOT/'results/label-audit.json',audit)
 groups={s:{r['sequence'] for r in records if r['split']==s} for s in ['train','dev']};assert not(groups['train']&groups['dev'])
 dump(ROOT/'results/preparation.json',{'pairs':len(bank),'photos':len(chosen),'train_objects':len(groups['train']),'dev_objects':len(groups['dev']),'pair_sha256':sha(ROOT/'cache/pairs.pt'),'records_sha256':sha(ROOT/'source/pair-records.json'),'source_sha256':sha(Path(__file__)),'seconds':time.perf_counter()-t0,'new_downloads':0,'test_used':False});print('Prepared',len(bank),flush=True)

if __name__=='__main__':main()
