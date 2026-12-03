import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
from pathlib import Path
import json,hashlib,torch,numpy as np
from PIL import Image
from baseline import LABELS
AREA=Path(__file__).resolve().parent;ROOT=AREA.parents[1];OUT=AREA/'results';torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(name,d):(OUT/name).write_text(json.dumps(d,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(split,records,area,keys):
 xs=[];ys=[];ms=[];ks=[];ids=[];sizes=[];normals={};hidden=0
 for r in records:
  if r['split']!=split or r['model_key'].startswith('paper-'):continue
  a=np.asarray(Image.open(area/r['image']).convert('RGB'))
  if r['normal'] not in normals:normals[r['normal']]=np.asarray(Image.open(area/r['normal']).convert('RGB'))
  b=normals[r['normal']];mask=(np.abs(a.astype(np.int16)-b.astype(np.int16)).max(2)>15).astype('float32')
  if r['kind']!='normal' and mask.mean()<.001:hidden+=1;continue
  xs.append(torch.from_numpy(a.copy()).permute(2,0,1));ys.append(LABELS.index(r['kind']));ks.append(keys.index(r['model_key']));ids.append(r['id']);sizes.append(float(mask.mean()));ms.append(torch.nn.functional.adaptive_max_pool2d(torch.from_numpy(mask)[None],(7,7)))
 return dict(x=torch.stack(xs),y=torch.tensor(ys),mask=torch.stack(ms),context=torch.tensor(ks),ids=ids,sizes=torch.tensor(sizes),hidden=hidden)
def image(x,aug=False):
 x=x.cuda().float()/255
 if aug:x=(x*(.85+.3*torch.rand(len(x),1,1,1,device='cuda'))+torch.randn_like(x)*.008).clamp(0,1)
 return (x-torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None])/torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
def metrics(y,p):
 pred=p.argmax(1);conf=torch.zeros(7,7,dtype=torch.int64)
 for a,b in zip(y,pred):conf[a,b]+=1
 rec=[float(conf[i,i]/conf[i].sum()) for i in range(4)]
 return dict(count=len(y),confusion=conf.tolist(),normal_fp=int(conf[0].sum()-conf[0,0]),normal_count=int(conf[0].sum()),missing_recall=rec[1],missing_to_normal=int(conf[1,0]),macro=sum(rec)/4,other_recall=(rec[2]+rec[3])/2)
@torch.no_grad()
def predict(m,d):
 m.eval();p=[]
 for ix in torch.arange(len(d['y'])).split(64):p.append(m(image(d['x'][ix]),d['context'][ix].cuda())[0].softmax(1).cpu())
 return torch.cat(p)
def subset(d,ix):return {k:(v[ix] if torch.is_tensor(v) else [v[i] for i in ix] if isinstance(v,list) else v) for k,v in d.items()}
