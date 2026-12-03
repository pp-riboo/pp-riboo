import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *
from small import small_features
from segment import Segment
from foreground_alignment import fg_descriptor,select
from geometry import rgb,descriptor,align,warp,crop_box
from network import backbone,early,features as residual,condition
from cycle import correct
from matching import tensor

def make_records():
 rows=[]
 for item in read(ROOT/'source/lad-acquisition.json')['records']:
  p=Path(item['path'])
  if '/real_photos/images/' not in p.as_posix():continue
  annotation=ROOT/str(p).replace('images','labels');annotation=annotation.with_suffix('.txt');labels=[int(line.split()[0]) for line in annotation.read_text().splitlines() if line.strip()];assert labels and set(labels)<={0,1}
  label=int(1 in labels);angle=int(p.stem.rsplit('_',1)[1].replace('deg',''));split='dev' if angle==270 else 'train'
  rows.append({'path':p.as_posix(),'work':'lad','role':'normal_support' if label==0 and split=='train' else 'query','split':split,'label':label,'mask':None,'sha256':item['sha256'],'domain':'LAD-real','angle':angle,'annotation':annotation.relative_to(ROOT).as_posix()})
 for item in read(ROOT/'source/render-manifest.json')['records']:rows.append({'path':item['path'],'work':item['work'],'role':'normal_support','split':'external','label':0,'mask':None,'sha256':item['sha256'],'domain':'canonical_render'})
 for item in read(ROOT/'source/pixie-acquisition.json')['records']:
  if item['split']!='external_test':continue
  parts=item['source'].split('/');rows.append({'path':item['path'],'work':parts[1],'role':'query','split':'external','label':int(parts[3].startswith('assembly_mistake')),'scenario':parts[3],'mask':None,'sha256':item['sha256'],'domain':'PIXIE-real'})
 rows.sort(key=lambda r:(r['work'],r['role'],r['path']));return rows

def main():
 setup();assert not(ROOT/'cache/prepared.json').exists();rows=make_records();works=sorted({r['work'] for r in rows});images=[rgb(ROOT/r['path'])[0] for r in rows];base=backbone().cuda().requires_grad_(False);embedding=[]
 import hashlib
 for row,a in zip(rows,images):row['prepared_pixel_sha256']=hashlib.sha256(a.tobytes()).hexdigest()
 for key in ['sha256','prepared_pixel_sha256']:
  sets={split:{r[key] for r in rows if r['split']==split} for split in ['train','dev','external']};assert not(sets['train']&sets['dev'] or sets['train']&sets['external'] or sets['dev']&sets['external'])
 for split in ['train','dev']:assert {r['label'] for r in rows if r['split']==split}=={0,1}
 with torch.inference_mode():
  for j in range(0,len(rows),16):batch=torch.stack([torch.from_numpy(a).permute(2,0,1) for a in images[j:j+16]]).cuda().float();z=normalize(batch);z=base.layer4(base.layer3(base.layer2(base.layer1(base.maxpool(base.relu(base.bn1(base.conv1(z))))))));embedding.append(F.normalize(z.mean((2,3)),dim=1).cpu())
 embedding=torch.cat(embedding);supports={};cals={};banks={};candidates={}
 for work in works:
  ids=[i for i,r in enumerate(rows) if r['work']==work and r['role']=='normal_support'];assert len(ids)>=20;supports[work]=ids;cals[work]=[ids[round(k*(len(ids)-1)/9)] for k in range(10)];banks[work]=[i for i in ids if i not in cals[work]]
  for i,r in enumerate(rows):
   if r['work']!=work:continue
   pool=[j for j in ids if rows[i]['sha256']!=rows[j]['sha256']];order=sorted(pool,key=lambda j:-float(embedding[i]@embedding[j]));candidates[i]=order[:8]
 dump(ROOT/'records.json',rows);dump(ROOT/'support.json',{'calibration':cals,'bank':banks,'references':supports});print('split counts',[(s,sum(r['split']==s for r in rows)) for s in ['train','dev','external']],flush=True);pairs=None
 for family in ['v15','v16']:
  seg=Segment().cuda();source=R/('calibration_v15' if family=='v15' else 'robust_v16');seg.load_state_dict(torch.load(source/'results/segmentation.pt',weights_only=True)['state']);seg.eval();probs=torch.zeros(len(rows),1,96,96)
  with torch.inference_mode():
   for j in range(0,len(rows),16):batch=torch.stack([torch.from_numpy(a).permute(2,0,1) for a in images[j:j+16]]).float().cuda();probs[j:j+16]=F.interpolate(seg(F.interpolate(batch,(256,256),mode='bilinear',align_corners=False)).sigmoid(),(96,96),mode='bilinear',align_corners=False).cpu()
  desc=[fg_descriptor(a,p) for a,p in zip(images,probs)];origdesc=[descriptor(a) for a in images];values=torch.zeros(len(rows),9,96,96,dtype=torch.float16);valid=torch.zeros(len(rows),1,96,96);regions=torch.zeros_like(valid);colors=torch.zeros(len(rows),3,96,96,dtype=torch.float16);registration=[]
  if family=='v15':pairs=torch.zeros(len(rows),6,224,224,dtype=torch.uint8)
  for i,row in enumerate(rows):
   refs=candidates[i];anchor=refs[0];original=align(origdesc[i],origdesc[anchor]);original['reference']=str(anchor);choice=select(desc[i],probs[i],[(str(j),desc[j],probs[j]) for j in refs],original);idx=int(choice['reference']);reg=choice['registration'];a=images[i];r,v=warp(images[idx],reg)
   with torch.inference_mode():
    q=early(base,tensor(a)).half().float();rf=early(base,tensor(r)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(r)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();vv=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');rf,rc,_,_=correct(q,rf,color[:,3:],vv);values[i]=residual(base,q,rf,torch.cat((color[:,:3],rc),1))[0].half().cpu();valid[i]=vv[0].cpu();colors[i]=color[0,:3].half().cpu();regions[i],_=region(probs[i],probs[idx],reg,valid[i])
    if family=='v15':pairs[i]=F.interpolate(torch.cat((tensor(a),tensor(r)),1),(224,224),mode='bilinear',align_corners=False)[0].byte().cpu()
   registration.append({'path':row['path'],'reference':rows[idx]['path'],'candidate_references':[rows[j]['path'] for j in refs],'success':reg['success'],'registration':reg})
   if i%150==0:print('features',family,i,'/',len(rows),flush=True)
  x=torch.zeros_like(values);norm={}
  for work in works:
   ids=[i for i,r in enumerate(rows) if r['work']==work];ci=cals[work];color=colors[ci].float();fg=((color.max(1).values-color.min(1).values>.2)|(color.min(1).values>.65))&(valid[ci,0]>.5);v=values[ci].float().permute(1,0,2,3).flatten(1)[:,fg.flatten()]
   if v.shape[1]<100:v=values[ci].float().permute(1,0,2,3).flatten(1)
   center=torch.quantile(v,.5,dim=1);scale=((torch.quantile(v,.95,dim=1)-center)/1.645).clamp_min(torch.tensor([.01,.001,.01,.001,.01,.001,.01,.01,.01]));x[ids]=condition(values[ids].float(),center,scale).half();norm[work]={'center':center.tolist(),'scale':scale.tolist()}
  features=[]
  for j in range(0,len(rows),16):xx=x[j:j+16].float().cuda();vv=valid[j:j+16].cuda();mm=regions[j:j+16].cuda();roi=roi_describe(xx,vv,mm);features.append((roi if family=='v15' else torch.cat([describe(xx,vv),roi,small_features(xx,mm)],1)).cpu())
  torch.save({'raw':torch.cat(features),'valid':valid,'regions':regions},ROOT/f'cache/{family}.pt');dump(ROOT/f'results/{family}-registration.json',registration);dump(ROOT/f'results/{family}-normalization.json',norm)
 targets=torch.zeros(len(rows),1,56,56)
 for i,row in enumerate(rows):
  if row['mask']:
   im=Image.open(ROOT/row['mask']).convert('L');targets[i,0]=torch.from_numpy(np.array(im.crop(crop_box(im.size)).resize((56,56),Image.Resampling.NEAREST),copy=True))/255
 torch.save({'pairs':pairs,'targets':targets},ROOT/'cache/pairs.pt');dump(ROOT/'records.json',rows);dump(ROOT/'support.json',{'calibration':cals,'bank':banks,'references':supports});dump(ROOT/'cache/prepared.json',{'protocol_sha256':sha(ROOT/'protocol.json'),'records_sha256':sha(ROOT/'records.json'),'source_sha256':sha(Path(__file__)),'rows':len(rows),'uses_external_gt_pose_or_crop':False,'training_query_count':sum(r['split']=='train' and r['role']=='query' for r in rows),'external_query_count':sum(r['split']=='external' and r['role']=='query' for r in rows)});print('prepared',len(rows),flush=True)
if __name__=='__main__':main()
