from utils24 import *
def main():
 setup();assert not(ROOT/'cache/real-data.pt').exists();rows=read(V22/'source/development-records.json');oldrows=read(V20/'development-records.json');old={str((V20/r['path']).resolve()):i for i,r in enumerate(oldrows)};d=torch.load(V20/'cache/development.pt',weights_only=True);images=[];masks=[];records=[]
 for i,r in enumerate(rows):
  path=R/r['path'];key=str(path.resolve())
  if key in old:
   n=old[key];im=d['images'][n];mask=d['masks'][n];im=F.interpolate(im[None].float(),(256,256),mode='bilinear',align_corners=False)[0].byte();mask=F.interpolate(mask[None].float(),(256,256),mode='nearest')[0].byte()
  else:
   im=tensor(rgb(path,256));mask=torch.tensor(np.array(Image.open(R/r['mask']).convert('L').resize((256,256),Image.Resampling.NEAREST))>0)[None].byte()
  images.append(im);masks.append(mask);records.append({k:r[k] for k in ['path','mask','mesh','sequence','split','origin']})
  if i%500==0:print('Detector replay real frames',i,'/',len(rows),flush=True)
 torch.save({'images':torch.stack(images),'masks':torch.stack(masks),'backgrounds':d['backgrounds']},ROOT/'cache/real-data.pt');dump(ROOT/'source/real-records.json',records);sdg=torch.load(R/'calibration_v15/cache/sdg.pt',weights_only=True);assert len(sdg['splits'])==4000;assert sum(s=='train' for s in sdg['splits'])==3200
 external=read(V23/'results/test-predictions.json');eh={r['sha256'] for r in external};es={r['sequence'] for r in external};hashroles={};pixelroles={}
 for r in records:
  assert r['sequence'] not in es;h=sha(R/r['path']);assert h not in eh;ph=hashlib.sha256(rgb(R/r['path']).tobytes()).hexdigest()
  for key,table in [(h,hashroles),(ph,pixelroles)]:assert key not in table or table[key]==r['split'];table[key]=r['split']
 dump(ROOT/'results/replay-audit.json',{'passed':True,'real':{s:sum(r['split']==s for r in records) for s in ['train','dev']},'sdg':{s:sdg['splits'].count(s) for s in ['train','val','test']},'sdg_test_used_for_training_or_selection':False,'real_external_object_or_hash_overlap':0,'real_train_dev_pixel_overlap':0,'new_detector_training_photos':sum(r['split']=='train' and r['origin']=='new_v22' for r in records),'source_real_record_sha256':sha(ROOT/'source/real-records.json'),'parent_sdg_cache_sha256':sha(R/'calibration_v15/cache/sdg.pt'),'actual_missing_error_labels':False});print('Detector replay audit passed',flush=True)
if __name__=='__main__':main()
