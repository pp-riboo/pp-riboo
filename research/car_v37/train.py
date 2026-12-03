"""v37: train/dev only, retained v35 mask weights, new whole-image head."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import json,time,hashlib,sys
from pathlib import Path
from io import BytesIO
import torch,numpy as np
import torch.nn.functional as F
from PIL import Image
from core import ROOT,Net,encoder,encode_image,residual
AREA=Path(__file__).parent;OUT=AREA/'results';CACHE=AREA/'cache';CACHE.mkdir(exist_ok=True)
torch.set_num_threads(2)
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jpeg(im):
 for q in (95,92):
  b=BytesIO();im.save(b,format='JPEG',quality=q);im=Image.open(BytesIO(b.getvalue())).convert('RGB')
 return im
def make_bank():
 p=OUT/'normal-bank.pt'
 if p.exists():return torch.load(p,weights_only=True)['features']
 enc=encoder('cuda');fs=[]
 for r in read(AREA/'render-records.json')['records']:
  if r['split']!='bank':continue
  with Image.open(AREA/r['image']) as im:fs.append(encode_image(enc,jpeg(im.convert('RGB')),'cuda')['features'])
 bank=torch.stack(fs);torch.save(dict(features=bank),p);print('BANK',len(bank),flush=True);return bank
def prepare(split,bank):
 assert split in ('train','dev')
 p=CACHE/(split+'.pt')
 if p.exists():return torch.load(p,weights_only=True)
 raw=torch.load(ROOT/f'research/car_v36/features/{split}.pt',weights_only=True)
 kinds={r['id']:r['kind'] for r in read(ROOT/'research/car_v36/render-records.json')['records'] if r['split']==split}
 ids=[i for i,id in enumerate(raw['ids']) if kinds[id.rsplit('-a',1)[0]] in ('normal','single_missing')]
 d={k:[v[i] for i in ids] if isinstance(v,list) else v[ids] for k,v in raw.items() if k!='x'}
 xs=[]
 for n,i in enumerate(ids):
  x,_=residual(raw['x'][i],bank,'cuda');xs.append(x.half())
  if n%400==0:print('DENSE',split,n,flush=True)
 d['x']=torch.stack(xs);torch.save(d,p);return d
@torch.no_grad()
def scores(net,d):
 net.eval();return torch.cat([net(x.cuda().float())[0].sigmoid().cpu() for x in d['x'].split(64)])
def calibrate(p,d):
 n=[t for t in np.linspace(.001,.499,100) if not ((p<=t)&(d['y']==1)).any()]
 e=[t for t in np.linspace(.501,.999,100) if not ((p>=t)&(d['y']==0)).any()]
 return dict(normal_max=float(max(n)) if n else -1,missing_min=float(min(e)) if e else 1.01)
def train():
 assert torch.cuda.is_available() and not (OUT/'frozen.json').exists()
 torch.manual_seed(3701);bank=make_bank();tr=prepare('train',bank);dv=prepare('dev',bank)
 net=Net().cuda();parent=torch.load(ROOT/'research/car_v35/results/head.pt',weights_only=True)['state']
 net.segment.load_state_dict({k[len('segment.'):]:v for k,v in parent.items() if k.startswith('segment.')})
 initial={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
 opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.002)
 positives=torch.where(tr['y']==1)[0];normals=torch.where(tr['y']==0)[0]
 normal_by_view={}
 for i in normals.tolist():normal_by_view.setdefault(tr['ids'][i].split('--1')[0],[]).append(i)
 history=[];best=-1e9;steps=0;start=time.monotonic()
 for epoch in range(60):
  net.train();losses=[]
  for posids in positives[torch.randperm(len(positives))].split(32):
   negids=torch.tensor([normal_by_view[tr['ids'][i].rsplit('-',2)[0]][torch.randint(len(normal_by_view[tr['ids'][i].rsplit('-',2)[0]]),(1,)).item()] for i in posids.tolist()])
   ix=torch.cat([posids,negids]);y=tr['y'][ix].cuda().float();m=tr['mask'][ix].cuda();a,b=net(tr['x'][ix].cuda().float())
   px=F.binary_cross_entropy_with_logits(b,m,reduction='none');pos=(px*m).flatten(1).sum(1)/m.flatten(1).sum(1).clamp_min(1);neg=(px*(1-m)).flatten(1).mean(1)
   seg=(pos+neg).mean();rank=F.softplus(.4-(a[:len(posids)]-a[len(posids):])).mean()
   loss=F.binary_cross_entropy_with_logits(a,y)+.3*seg+.25*rank
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();steps+=1;losses.append(float(loss))
  p=scores(net,dv);th=calibrate(p,dv);nc=float((p[dv['y']==0]<=th['normal_max']).float().mean());mc=float((p[dv['y']==1]>=th['missing_min']).float().mean());bce=float(F.binary_cross_entropy(p,dv['y'].float()));criterion=.5*(nc+mc)-.05*bce
  history.append(dict(epoch=epoch+1,dev_normal_coverage=nc,dev_missing_coverage=mc,dev_bce=bce,loss=float(np.mean(losses))))
  if criterion>best:best=criterion;torch.save(dict(state={k:v.cpu() for k,v in net.state_dict().items()},epoch=epoch+1),OUT/'head.pt')
  if epoch%5==0:print('EPOCH',epoch+1,round(nc,3),round(mc,3),flush=True)
 selected=torch.load(OUT/'head.pt',weights_only=True);net.load_state_dict(selected['state']);th=calibrate(scores(net,dv),dv)
 write(OUT/'history.json',history)
 write(OUT/'training-proof.json',dict(device=torch.cuda.get_device_name(0),encoder_frozen=True,parent_model='v35 segmentation branch; image head newly initialized',parent_sha256=sha(ROOT/'research/car_v35/results/head.pt'),inherited_tensors=6,trainable_parameters=sum(p.numel() for p in net.parameters()),optimizer_steps=steps,changed_tensors=sum(not torch.equal(initial[k],v.cpu()) for k,v in net.state_dict().items()),optimization_seconds=round(time.monotonic()-start,2)))
 write(OUT/'frozen.json',dict(model_version='car-v37-dense-missing',data_version='31040-dense-normal-single-missing-1',core_sha256=sha(AREA/'core.py'),checkpoint_sha256=sha(OUT/'head.pt'),bank_sha256=sha(OUT/'normal-bank.pt'),protocol_sha256=sha(AREA/'protocol.json'),thresholds=th,ood_max=.075,selected_epoch=selected['epoch'],real_photo_approval_validated=False,test_used_for_selection=False,part_identity_validated=False))
 print('FROZEN',th,flush=True)
if __name__=='__main__':train()
