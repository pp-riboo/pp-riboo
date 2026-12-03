"""Fetch only committed public RGB after confidence model freeze; strip EXIF."""
from confidence import *
import urllib.request,io

def main():
 lock=read(HERE/'frozen.json')
 for r in lock['models']:assert sha(HERE/r['path'])==r['sha256']
 selection=read(HERE/'evaluation-selection.json');assert sha(HERE/'evaluation-selection.json')==lock['eval_selection_sha256'];dest=HERE/'eval-images';dest.mkdir(exist_ok=True);rows=[]
 for c in selection['fresh_cases']:
  url=f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{selection["commit"]}/{c["path"]}'
  with urllib.request.urlopen(url,timeout=60) as response:b=response.read(20_000_001)
  assert len(b)==c['size'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==c['blob_sha'];rgb=np.array(Image.open(io.BytesIO(b)).convert('RGB'));h,w=rgb.shape[:2];cal=read(RESEARCH/'resources_v42/sources'/f'{c["model"]}-calibration.json');K=np.array(cal['intrinsics_mtx']);rgb=cv2.undistort(rgb,K,np.array(cal['dist_coeffs']));size=(round(w*640/max(w,h)),round(h*640/max(w,h)));K[0]*=size[0]/w;K[1]*=size[1]/h;rgb=cv2.resize(rgb,size);p=dest/(c['id']+'.png');Image.fromarray(rgb).save(p);rows.append(dict(c,image=p.relative_to(RESEARCH).as_posix(),intrinsic=K.tolist(),source_sha256=hashlib.sha256(b).hexdigest(),processed_sha256=sha(p),exif_removed=True));print('fresh v45 public RGB',len(rows),flush=True)
 write(HERE/'eval-acquisition.json',dict(rows=rows,model_frozen_before_download=True,pose_answers_read=False,uploads=False,independent_models=False))
if __name__=='__main__':main()
