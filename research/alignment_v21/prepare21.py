from geometry21 import *
def main():
 setup();rows=read(OLD/'development-records.json');prob=torch.load(OLD/'cache/development-foreground.pt',weights_only=True).float().numpy();manifest=read(OLD/'source/templates-development.json')['records'];rng=np.random.default_rng(20261129);records=[];bank=[];focals=[];last=None;frames=[];diagnostics=[]
 for i,r in enumerate(rows):
  seq=r['sequence'];path=OLD/r['path'];folder=path.parent.parent
  if seq!=last:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=seq
  photo=rgb(path);gt=np.array(Image.open(OLD/r['mask']).convert('L'))>0;pose=np.array(r['camera_to_world']);rot=pose[:3,:3];pos=(pose[:3,3]-m['center'])/m['diameter'];K=np.loadtxt(folder/'intrinsic'/f'{path.stem}.txt');depth=cv2.imread(str(ROOT/'public/mobilebrick'/seq/'gt_depth'/f'{path.stem}.png'),cv2.IMREAD_UNCHANGED).astype('float32')*.001
  if r['split']=='train':focals.append([K[0,0]/photo.shape[1],K[1,1]/photo.shape[0]])
  # Use detector crops on dev, alternate detector/GT crops on training only.
  cmask=gt if r['split']=='train' and i%2==0 else prob[i,0]>.4;q,qmask,A=crop(photo,cmask,.5);qd=cv2.warpAffine(depth,A[:2],(SIZE,SIZE),flags=cv2.INTER_NEAREST);qgt=cv2.warpAffine(gt.astype('uint8'),A[:2],(SIZE,SIZE),flags=cv2.INTER_NEAREST);Kq=A@K
  yy,xx=np.where((qd>0)&(qgt>0)&(qmask>0));uv=np.stack([xx,yy],1);xyz=(np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(Kq).T)*qd[yy,xx,None];world=((xyz@rot.T+pose[:3,3])-m['center'])/m['diameter']
  # Diverse nearby template positive and exact-pose diagnostic/supervision pair.
  tt=manifest[seq]['templates'];errors=np.array([np.trace(rot.T@np.array(t['rotation'])) for t in tt]);near=np.argsort(-errors)[:3];k=int(near[i%3]);t=tt[k]
  for kind in ['near','exact']:
   if kind=='near':ref,rm,rx,Kref=template(m,t);rr,rpos,_=ref_camera(t)
   else:ref,rm,rx=render(m,rot,pos,Kq);ref=smooth(ref,rm);Kref=Kq;rr=rot;rpos=pos
   puv,pz=project(world,rr,rpos,Kref);px=np.rint(puv).astype(int);ok=(px[:,0]>=0)&(px[:,0]<SIZE)&(px[:,1]>=0)&(px[:,1]<SIZE)&(pz>0);ind=np.where(ok)[0];ok[ind]&=rm[px[ind,1],px[ind,0]]>0;ind=np.where(ok)[0];ok[ind]&=np.linalg.norm(rx[px[ind,1],px[ind,0]]-world[ind],axis=1)<.025;ind=np.where(ok)[0]
   if len(ind)<64:continue
   # Uniform spatial cell selection, not 256 adjacent pixels on one stud.
   rng.shuffle(ind);cells=(uv[ind,1]//6)*38+uv[ind,0]//6;_,unique=np.unique(cells,return_index=True);ind=ind[unique];ind=rng.choice(ind,256,replace=len(ind)<256)
   bank.append({'query':tensor(q),'reference':tensor(ref),'qmask':torch.from_numpy(qmask),'rmask':torch.from_numpy(rm),'query_xy':torch.tensor(uv[ind],dtype=torch.float32),'reference_xy':torch.tensor(puv[ind],dtype=torch.float32)})
   records.append({'row':i,'sequence':seq,'split':r['split'],'kind':kind,'template':k,'visible_candidates':int(len(ind))})
  if i%100==0:print('Visible correspondence pairs',i,'/',len(rows),len(bank),flush=True)
 torch.save({k:torch.stack([b[k] for b in bank]) for k in bank[0]},ROOT/'cache/pairs.pt');dump(ROOT/'source/pair-records.json',records);dump(ROOT/'source/training-camera.json',{'normalized_focal':np.median(focals,axis=0).tolist(),'training_frames':len(focals),'query_test_calibration_used':False});dump(ROOT/'source/preparation.json',{'pairs':len(bank),'records_sha256':sha(ROOT/'source/pair-records.json'),'depth_units':'millimeters -> meters','label_surface_distance_max_diameter':.025,'renderer':'nearest visible mesh vertex, 1px hole fill with surface IDs, NOT triangle-perfect depth','train_objects':100,'dev_objects':20,'source_sha256':sha(Path(__file__))})
 print('Prepared',len(bank),flush=True)
if __name__=='__main__':main()
