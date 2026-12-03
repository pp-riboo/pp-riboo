"""Controlled CAD-render tests, never real-error or independent photo evidence."""
from utils24 import *
from geometry21 import normalized_mesh,render,camera,smooth,project
import argparse

def generate():
 assert (ROOT/'results/frozen.json').exists();assert not(ROOT/'synthetic/truth.json').exists();rng=np.random.default_rng(20261130);rows=read(V21/'results/test-predictions.json');groups={r['sequence']:r for r in rows};sequences=sorted(groups,key=lambda s:hashlib.sha256(('synthetic24/'+s).encode()).hexdigest())[:8];manifest=[];truth=[];focal=read(V21/'source/training-camera.json')['normalized_focal'];size=512;K=np.array([[focal[0]*size,0,size/2],[0,focal[1]*size,size/2],[0,0,1.]])
 for number,seq in enumerate(sequences):
  mesh=(V20/groups[seq]['path']).parent.parent/'mesh/gt_mesh.ply';m=normalized_mesh(mesh);e,a=np.radians([rng.uniform(-65,65),rng.uniform(0,360)]);direction=np.array([np.cos(e)*np.cos(a),np.sin(e),np.cos(e)*np.sin(a)]);rotation=camera(direction);position=direction*1.5;im,mask,xyz=render(m,rotation,position,K,size);im=smooth(im,mask);tint=rng.uniform(.7,1.3,3);im=np.clip(im.astype(float)*tint,0,255).astype('uint8');base=np.full((size,size,3),225,np.uint8);clutter=base.copy()
  for _ in range(40):
   x,y=rng.integers(0,size,2);w,h=rng.integers(15,130,2);color=tuple(int(v) for v in rng.integers(20,230,3));cv2.rectangle(clutter,(int(x),int(y)),(int(x+w),int(y+h)),color,-1)
  for condition in ['plain','clutter','occluded','target_absent']:
   canvas=base.copy() if condition=='plain' else clutter.copy();visible=mask.copy()
   if condition!='target_absent':canvas[mask>0]=im[mask>0]
   else:visible[:]=0
   if condition=='occluded':
    yy,xx=np.where(mask);left=int(np.quantile(xx,.40));right=int(np.quantile(xx,.68));canvas[:,left:right]=np.array([94,113,137],np.uint8);visible[:,left:right]=0
   name=f'{number:02d}-{condition}';photo=ROOT/'synthetic'/f'{name}.png';maskpath=ROOT/'synthetic'/f'{name}-mask.png';Image.fromarray(canvas).save(photo);Image.fromarray(visible*255).save(maskpath);manifest.append({'id':name,'sequence':seq,'path':photo.relative_to(ROOT).as_posix(),'mesh':mesh.relative_to(R).as_posix(),'sha256':sha(photo)})
   truth.append({'id':name,'condition':condition,'rotation_camera_to_world':rotation.tolist(),'position_normalized':position.tolist(),'intrinsic':K.tolist(),'mask':maskpath.relative_to(ROOT).as_posix(),'full_mask_bbox_side':int(max(np.ptp(np.where(mask)[0]),np.ptp(np.where(mask)[1]))+1),'visible_fraction':float(visible.sum()/max(1,mask.sum()))})
 dump(ROOT/'synthetic/manifest.json',manifest);dump(ROOT/'synthetic/truth.json',truth);dump(ROOT/'results/synthetic-design.json',{'count':len(manifest),'objects':len(sequences),'conditions':['plain','clutter','occluded','target_absent'],'source_sha256':sha(Path(__file__)),'manifest_sha256':sha(ROOT/'synthetic/manifest.json'),'truth_sha256':sha(ROOT/'synthetic/truth.json'),'generated_after_model_freeze':True,'raw_photo_or_private_data_used':False,'training_used':False,'actual_missing_parts':False,'shared_renderer_with_reference':True,'not_independent_real_world_performance':True});print('Generated controlled synthetic cases',len(manifest),flush=True)

def predict():
 from pipeline24 import Pipeline24,decide24
 from pipeline23 import decide23
 import builtins,io
 setup();assert not(ROOT/'results/synthetic-predictions.json').exists();rows=read(ROOT/'synthetic/manifest.json');policy=read(ROOT/'results/frozen.json')['policy'];oldpolicy=read(V23/'results/frozen.json')['policy'];p=Pipeline24();records=[];masks=[]
 def guard(original):
  def wrapped(path,*args,**kwargs):
   name=str(path).replace('\\','/').lower()
   if name.endswith('truth.json') or name.endswith('-mask.png'):raise RuntimeError('Synthetic truth blocked during inference')
   return original(path,*args,**kwargs)
  return wrapped
 builtins.open=guard(builtins.open);io.open=guard(io.open)
 for i,r in enumerate(rows):
  path=ROOT/r['path'];assert sha(path)==r['sha256'];refs=refs_for(r['sequence'],True);baseline=p.base.predict(path,r['sequence'],R/r['mesh'],refs)
  current=p.region;p.region=p.previous_region
  try:old=p.predict23(path,r['sequence'],R/r['mesh'],refs,baseline)
  finally:p.region=current
  new=p.predict24(path,r['sequence'],R/r['mesh'],refs,baseline);a=decide23(old,oldpolicy['threshold'],oldpolicy['min_frame']);b=decide24(new,policy);records.append({'id':r['id'],'v23':a,'v24':b});masks.append({'v23':torch.tensor(old['masks'][a['selected_proposal']]),'v24':torch.tensor(new['masks'][b['selected_proposal']])});print('Synthetic frozen inference',i+1,'/',len(rows),flush=True)
 dump(ROOT/'results/synthetic-predictions.json',records);torch.save(masks,ROOT/'cache/synthetic-masks.pt');dump(ROOT/'results/synthetic-complete.json',{'predictions_sha256':sha(ROOT/'results/synthetic-predictions.json'),'masks_sha256':sha(ROOT/'cache/synthetic-masks.pt'),'count':len(records),'truth_used_in_inference':False})

def score():
 assert not(ROOT/'results/synthetic-metrics.json').exists();complete=read(ROOT/'results/synthetic-complete.json');assert sha(ROOT/'results/synthetic-predictions.json')==complete['predictions_sha256'];rows=read(ROOT/'synthetic/manifest.json');truth=read(ROOT/'synthetic/truth.json');predictions=read(ROOT/'results/synthetic-predictions.json');masks=torch.load(ROOT/'cache/synthetic-masks.pt',weights_only=True);per=[]
 for r,t,p,mm in zip(rows,truth,predictions,masks):
  assert r['id']==t['id']==p['id'];m=normalized_mesh(R/r['mesh']);v=m['vertices'][np.linspace(0,len(m['vertices'])-1,min(2000,len(m['vertices']))).astype(int)];gt=np.array(Image.open(ROOT/t['mask']).resize((256,256),Image.Resampling.NEAREST))>0
  for version in ['v23','v24']:
   result=p[version];reg=result['registration'];accepted=reg['accepted'];error=None;mask=mm[version].numpy()>0
   if accepted and t['condition']!='target_absent':
    A=np.array(result['crop_matrix']);target,z=project(v,np.array(t['rotation_camera_to_world']),np.array(t['position_normalized']),A@np.array(t['intrinsic']));rr=np.array(reg['rotation_world_to_camera']);pos=-rr.T@np.array(reg['translation']);estimated,zz=project(v,rr.T,pos,np.array(result['approximate_intrinsic_crop']));error=float(np.linalg.norm(target-estimated,axis=1).mean()*224/(A[0,0]*t['full_mask_bbox_side'])) if np.all(zz>0) else 1e6
   per.append({'id':r['id'],'version':version,'condition':t['condition'],'accepted':accepted,'object_error_px224':error,'good5':bool(error is not None and error<=5),'bad10':bool(error is not None and error>10),'visible_region_iou':float((mask&gt).sum()/max(1,(mask|gt).sum())),'can_advance':False})
 summary={version:{condition:{'count':len(a),'accepted':sum(x['accepted'] for x in a),'good5':sum(x['good5'] for x in a),'bad10':sum(x['bad10'] for x in a),'mean_visible_iou':float(np.mean([x['visible_region_iou'] for x in a]))} for condition in ['plain','clutter','occluded','target_absent'] for a in [[x for x in per if x['version']==version and x['condition']==condition]]} for version in ['v23','v24']};dump(ROOT/'results/synthetic-metrics.json',{'methods':summary,'per_case':per,'not_real_error_accuracy':True,'not_used_for_training_or_selection':True});canvas=Image.new('RGB',(4*256,8*280),'white')
 from PIL import ImageDraw
 draw=ImageDraw.Draw(canvas)
 for i,r in enumerate(rows):
  x=(i%4)*256;y=(i//4)*280;canvas.paste(Image.open(ROOT/r['path']).resize((256,256)),(x,y));draw.text((x+4,y+258),r['id'],fill='black')
 canvas.save(ROOT/'previews/synthetic-contact.jpg');print(summary,flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['generate','predict','score']);args=parser.parse_args();globals()[args.stage]()
