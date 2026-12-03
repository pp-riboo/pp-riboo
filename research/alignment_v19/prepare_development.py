"""Read only preselected train/development photographs, never external queries."""
from utils19 import *
import time,zlib
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args();selection=read(ROOT/'source/selection.json');files=[r for r in selection['files'] if r['split']!='external'];assert not(ROOT/'cache/development.pt').exists()
 if args.wait:
  while any(not(ROOT/'public/mobilebrick'/r['name']).exists() or (ROOT/'public/mobilebrick'/r['name']).stat().st_size!=r['size'] for r in files):time.sleep(10)
 for item in files:
  data=(ROOT/'public/mobilebrick'/item['name']).read_bytes();assert len(data)==item['size'] and zlib.crc32(data)&0xffffffff==item['crc']
 rows=[];images=[];masks=[]
 for item in sorted(files,key=lambda r:r['name']):
  if '/image/' not in item['name']:continue
  p=ROOT/'public/mobilebrick'/item['name'];stem=p.stem;seq=item['sequence'];maskpath=ROOT/'public/mobilebrick'/seq/'mask'/f'{stem}.png';a=rgb(p);mask=np.array(Image.open(maskpath).convert('L'));assert a.shape[:2]==mask.shape;pose=np.loadtxt(ROOT/'public/mobilebrick'/seq/'pose'/f'{stem}.txt');images.append(tensor(cv2.resize(a,(256,256))));masks.append(torch.from_numpy(cv2.resize((mask>0).astype('uint8'),(256,256),interpolation=cv2.INTER_NEAREST))[None]);rows.append({'path':p.relative_to(ROOT).as_posix(),'mask':maskpath.relative_to(ROOT).as_posix(),'sequence':seq,'split':item['split'],'sha256':sha(p),'mask_sha256':sha(maskpath),'camera_to_world':pose.tolist(),'width':a.shape[1],'height':a.shape[0]})
 sets={s:{r['sha256'] for r in rows if r['split']==s} for s in ['train','dev']};assert not sets['train']&sets['dev'];torch.save({'images':torch.stack(images),'masks':torch.stack(masks)},ROOT/'cache/development.pt');dump(ROOT/'development-records.json',rows);dump(ROOT/'results/development-preparation.json',{'rows':len(rows),'train':sum(r['split']=='train' for r in rows),'dev':sum(r['split']=='dev' for r in rows),'external_queries_read':0,'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':sha(Path(__file__))});print('Development prepared',len(rows),flush=True)
if __name__=='__main__':setup();main()
