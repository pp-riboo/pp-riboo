"""Acquire pinned public RGBs only after the candidate model has been frozen."""
from pathlib import Path
import argparse,hashlib,json,urllib.request,io,os
import numpy as np,cv2
from PIL import Image
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')

def acquire(model_freeze,policy_freeze):
 model_freeze=Path(model_freeze).resolve();assert model_freeze.is_relative_to(RESEARCH.resolve()) and model_freeze.is_file()
 policy_freeze=Path(policy_freeze).resolve();assert policy_freeze.is_relative_to(RESEARCH.resolve()) and policy_freeze.is_file();policy_hash=sha(policy_freeze);policy=read(policy_freeze);assert policy['train_freeze_sha256']==sha(model_freeze)
 selection=read(HERE/'evaluation-selection.json');lock=read(HERE/'selection-frozen.json')
 assert sha(HERE/'evaluation-selection.json')==lock['selection_sha256']
 assert selection['total_original_bytes']<=selection['download_cap_bytes']
 if (HERE/'eval-acquisition.json').exists():
  old=read(HERE/'eval-acquisition.json');assert old['model_freeze_sha256']==sha(model_freeze);assert old['policy_freeze_sha256']==policy_hash
  for row in old['rows']:assert sha(RESEARCH/row['image'])==row['processed_sha256']
  return old['rows']
 destination=HERE/'eval-images';destination.mkdir(exist_ok=True);rows=[];total=0
 write(HERE/'acquisition-start.json',dict(model_freeze_sha256=sha(model_freeze),policy_freeze_sha256=policy_hash,selection_sha256=sha(HERE/'evaluation-selection.json'),answers_read=False,external_upload=False))
 for item in selection['fresh_cases']:
  assert sha(policy_freeze)==policy_hash
  url=f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{selection["commit"]}/{item["path"]}'
  with urllib.request.urlopen(url,timeout=60) as response:blob=response.read(item['size']+1)
  assert len(blob)==item['size'];assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()==item['blob_sha'];total+=len(blob);assert total<=selection['download_cap_bytes']
  rgb=np.array(Image.open(io.BytesIO(blob)).convert('RGB'));h,w=rgb.shape[:2]
  calibration=read(RESEARCH/'resources_v42/sources'/f'{item["model"]}-calibration.json');intrinsic=np.array(calibration['intrinsics_mtx'],dtype=float);rgb=cv2.undistort(rgb,intrinsic,np.array(calibration['dist_coeffs']))
  size=(round(w*640/max(w,h)),round(h*640/max(w,h)));intrinsic[0]*=size[0]/w;intrinsic[1]*=size[1]/h;path=destination/(item['id']+'.png');Image.fromarray(cv2.resize(rgb,size)).save(path)
  with Image.open(path) as check:assert not check.getexif()
  rows.append(dict(item,image=path.relative_to(RESEARCH).as_posix(),source=item['path'],scope='fresh16_v48',intrinsic=intrinsic.tolist(),processed_sha256=sha(path),exif_removed=True))
  print('v48 public RGB',len(rows),'/',len(selection['fresh_cases']),flush=True)
 report=dict(rows=rows,original_bytes=total,model_freeze_sha256=sha(model_freeze),policy_freeze_sha256=policy_hash,selection_sha256=sha(HERE/'evaluation-selection.json'),answers_read=False,uploaded=False,new_products=False,new_source=False)
 write(HERE/'eval-acquisition.json',report);return rows

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--model-freeze',required=True);parser.add_argument('--policy-freeze',required=True);args=parser.parse_args();acquire(args.model_freeze,args.policy_freeze)
