"""Train/dev preparation only. New evaluation images/GT are never opened."""
from utils20 import *
import time,zlib
OLD=R/'alignment_v19'

def main():
 setup();assert not(ROOT/'cache/development.pt').exists();selection=read(ROOT/'source/selection.json');files=[r for r in selection['files'] if r['split']!='external'];start=time.monotonic()
 while any(not(ROOT/'public/mobilebrick'/r['name']).exists() or (ROOT/'public/mobilebrick'/r['name']).stat().st_size!=r['size'] for r in files):
  assert time.monotonic()-start<10800,'Data download incomplete';time.sleep(10)
 for r in files:
  b=(ROOT/'public/mobilebrick'/r['name']).read_bytes();assert len(b)==r['size'] and zlib.crc32(b)&0xffffffff==r['crc']
 oldrows=read(OLD/'development-records.json');rows=[];images=[];masks=[];background=[]
 candidates=[{**r,'path':'../alignment_v19/'+r['path'],'mask':'../alignment_v19/'+r['mask'],'origin':'v19_existing'} for r in oldrows]
 for r in sorted(files,key=lambda x:x['name']):
  if '/image/' not in r['name']:continue
  p=ROOT/'public/mobilebrick'/r['name'];stem=p.stem;seq=r['sequence'];maskpath=ROOT/'public/mobilebrick'/seq/'mask'/f'{stem}.png';pose=np.loadtxt(ROOT/'public/mobilebrick'/seq/'pose'/f'{stem}.txt');a=rgb(p);candidates.append({'path':p.relative_to(ROOT).as_posix(),'mask':maskpath.relative_to(ROOT).as_posix(),'sequence':seq,'split':r['split'],'camera_to_world':pose.tolist(),'origin':'new_v20','width':a.shape[1],'height':a.shape[0]})
 for row in candidates:
  a=rgb(ROOT/row['path']);mask=np.array(Image.open(ROOT/row['mask']).convert('L'))>0;a=cv2.resize(a,(320,320));mask=cv2.resize(mask.astype('uint8'),(320,320),interpolation=cv2.INTER_NEAREST);images.append(tensor(a));masks.append(torch.from_numpy(mask)[None]);rows.append({**row,'sha256':sha(ROOT/row['path'])})
  if row['split']=='train':
   # Real background, accepted only when the known TRAIN object mask is empty.
   for attempt in range(50):
    size=int(np.random.randint(64,161));x,y=np.random.randint(0,321-size,size=2)
    if mask[y:y+size,x:x+size].sum()==0:
     background.append(tensor(cv2.resize(a[y:y+size,x:x+size],(160,160))));break
 assert len(background)>500;assert len({r['sha256'] for r in rows})==len(rows)
 start=time.monotonic()
 while not(ROOT/'source/dtd-visual-review.json').exists():
  assert time.monotonic()-start<10800;time.sleep(10)
 review=read(ROOT/'source/dtd-visual-review.json');assert review['approved_for_background_augmentation'];texture_records=read(ROOT/'source/dtd-acquisition.json')['records'];textures=[tensor(rgb(ROOT/r['path'],160)) for r in texture_records if r['path'] not in review['excluded_paths']];assert len(textures)>50;patch_count=len(background);background.extend(textures[i%len(textures)] for i in range(patch_count))
 torch.save({'images':torch.stack(images),'masks':torch.stack(masks),'backgrounds':torch.stack(background)},ROOT/'cache/development.pt');dump(ROOT/'development-records.json',rows);dump(ROOT/'results/development-preparation.json',{'train':sum(r['split']=='train' for r in rows),'dev':sum(r['split']=='dev' for r in rows),'new_train':sum(r['split']=='train' and r['origin']=='new_v20' for r in rows),'new_dev':sum(r['split']=='dev' and r['origin']=='new_v20' for r in rows),'train_only_real_background_patches':patch_count,'dtd_distinct_background_photos':len(textures),'background_resampling_is_augmentation_not_additional_capture':True,'external_queries_read':0,'source_sha256':sha(Path(__file__))});print('Development prepared',len(rows),'real background patches',patch_count,'DTD',len(textures),flush=True)

if __name__=='__main__':main()
