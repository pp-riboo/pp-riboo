"""Development diagnostic with a GT-near reference; NOT blind end-to-end accuracy."""
from utils26 import *
from model21 import LocalDescriptor
from pipeline21 import grid_features,estimate
from geometry26 import normalized_mesh,crop,template
from geometry21 import project
from metrics21 import geometry_metrics

@torch.inference_mode()
def main():
 setup();data=torch.load(ROOT/'cache/pairs.pt',weights_only=True,mmap=True);records=read(ROOT/'source/pair-records.json');rows=read(V20/'development-records.json');refs=read(V20/'source/templates-development.json')['records'];models={}
 for name,path in [('v21_frozen_used_by_v25',V21/'results/local.pt'),('v26',ROOT/'results/local.pt')]:
  model=LocalDescriptor().cuda().eval();model.load_state_dict(torch.load(path,weights_only=True)['state']);models[name]=model
 probs=torch.load(V20/'cache/development-foreground.pt',weights_only=True).numpy();out=[];last=None
 for i,rec in enumerate(records):
  if rec['split']!='dev' or rec['kind']!='near':continue
  row=rows[rec['row']];folder=(V20/row['path']).parent.parent
  if row['sequence']!=last:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=row['sequence']
  photo=rgb(V20/row['path']);_,_,A=crop(photo,probs[rec['row'],0]>.4,.5);K=A@np.loadtxt(folder/'intrinsic'/f'{Path(row["path"]).stem}.txt');pose=np.array(row['camera_to_world']);rot=pose[:3,:3];pos=(pose[:3,3]-m['center'])/m['diameter'];im,mask,world,_=template(m,refs[row['sequence']]['templates'][rec['template']]);assert np.array_equal(im,data['reference'][i].permute(1,2,0).numpy())
  item={'sequence':rec['sequence'],'row':rec['row'],'scope':'GT-near template and provided camera intrinsic; detector crop; NOT end-to-end'}
  for name,model in models.items():
   q,r=model(torch.stack([data['query'][i],data['reference'][i]]).cuda().float());qf,qxy=grid_features(q,data['qmask'][i].numpy());rf,rxy=grid_features(r,mask);ss=qf@rf.T;val,ix=ss.topk(2,dim=1);back=ss.argmax(0);ii=torch.arange(len(qxy),device='cuda');keep=(back[ix[:,0]]==ii)&(val[:,0]>.3)&((val[:,0]-val[:,1])>.003);ii=ii[keep];jj=ix[keep,0];conf=val[keep,0]
   if len(ii)>256:kk=conf.topk(256).indices;ii=ii[kk];jj=jj[kk];conf=conf[kk]
   rp=np.rint(rxy[jj.cpu().numpy()]).astype(int);xyz=world[rp[:,1],rp[:,0]];fit=estimate(qxy[ii.cpu().numpy()],xyz,K,conf.cpu().numpy());gtuv,_=project(xyz,rot,pos,K);err=np.linalg.norm(gtuv-qxy[ii.cpu().numpy()],axis=1)
   value={'matches':len(ii),'match_correct5':int((err<=5).sum()),'accepted':fit['accepted'],'pose_error_px224':None}
   if fit['accepted']:
    rr=np.array(fit['rotation_world_to_camera']);pp=-rr.T@np.array(fit['translation']);v=m['vertices'][np.linspace(0,len(m['vertices'])-1,min(2000,len(m['vertices']))).astype(int)];a,_=project(v,rot,pos,K);b,_=project(v,rr.T,pp,K);value['pose_error_px224']=float(np.mean(np.linalg.norm(a-b,axis=1)))
   item[name]=value
  out.append(item)
 result={'scope':'Controlled development only, GT-near reference and known intrinsics. Not blind test or actual missing detection. Pose error is crop-normalized, NOT the object-normalized v25 final benchmark.','rows':out,'methods':{}}
 for name in models:
  vals=[r[name] for r in out];result['methods'][name]={'photos':len(vals),'matches':sum(v['matches'] for v in vals),'match_precision5':sum(v['match_correct5'] for v in vals)/max(1,sum(v['matches'] for v in vals)),'accepted':sum(v['accepted'] for v in vals),'correct5':sum(v['pose_error_px224'] is not None and v['pose_error_px224']<=5 for v in vals),'wrong10':sum(v['pose_error_px224'] is not None and v['pose_error_px224']>10 for v in vals)}
 dump(ROOT/'results/controlled-development.json',result);print(result['methods'],flush=True)
if __name__=='__main__':main()
