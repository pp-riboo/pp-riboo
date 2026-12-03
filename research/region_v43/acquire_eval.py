"""Download unacquired public evaluation RGB only AFTER model/policy freeze."""
from common import *
import urllib.request,io
def main():
 lock=read(ROOT/'frozen.json');assert sha(ROOT/'foreground.pt')==lock['model_sha256'];assert sha(ROOT/'development-regions.json')==lock['development_sha256']
 selection=read(ROOT/'evaluation-selection.json');out=ROOT/'eval-images';out.mkdir(exist_ok=True);rows=[]
 for c in selection['fresh_cases']:
  url=f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{selection["commit"]}/{c["path"]}'
  with urllib.request.urlopen(url,timeout=60) as response:b=response.read(20_000_001)
  assert len(b)==c['size'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==c['blob_sha']
  photo=np.array(Image.open(io.BytesIO(b)).convert('RGB'));h,w=photo.shape[:2];cal=read(RESEARCH/'resources_v42/sources'/f'{c["model"]}-calibration.json');K=np.array(cal['intrinsics_mtx']);photo=cv2.undistort(photo,K,np.array(cal['dist_coeffs']));size=(round(w*640/max(w,h)),round(h*640/max(w,h)));K[0]*=size[0]/w;K[1]*=size[1]/h
  photo=cv2.resize(photo,size);p=out/(c['id']+'.png');Image.fromarray(photo).save(p);rows.append(dict(c,image=p.relative_to(ROOT).as_posix(),intrinsic=K.tolist(),source_sha256=hashlib.sha256(b).hexdigest(),exif_removed=True));print('fresh public RGB',len(rows),flush=True)
 write(ROOT/'eval-acquisition.json',dict(rows=rows,model_frozen_before_download=True,pose_answers_read=False,uploads=False))
if __name__=='__main__':main()
