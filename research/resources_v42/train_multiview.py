"""Actual local CUDA fine-tuning of the v41 feature encoder for cross-view retrieval.
No missing-part labels: these results cannot establish error detection accuracy.
"""
from pathlib import Path
import os,json,hashlib,time,copy
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import numpy as np,torch
from PIL import Image
from torchvision.models import mobilenet_v3_small
F=torch.nn.functional;ROOT=Path(__file__).resolve().parent;OUT=ROOT/'retrieval';OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,d):(OUT/name).write_text(json.dumps(d,indent=2))
def features(model,x):return F.normalize(model(x).mean((2,3)),dim=1)
def image(x,augment=False):
 x=x.cuda().float()/255
 if augment:x=(x*(.85+.3*torch.rand(len(x),1,1,1,device='cuda'))+torch.randn_like(x)*.005).clamp(0,1)
 return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
@torch.inference_mode()
def evaluate(m,x):
 m.eval();emb=torch.cat([features(m,image(b)).cpu() for b in x.flatten(0,1).split(64)]).reshape(len(x),4,-1)
 scores=emb[:,1:].reshape(-1,576)@emb[:,0].T;rank=scores.argsort(1,descending=True);truth=torch.arange(len(x)).repeat_interleave(3)
 return dict(products=len(x),queries=len(truth),top1=int((rank[:,0]==truth).sum()),top5=int((rank[:,:5]==truth[:,None]).any(1).sum()))
def main():
 assert torch.cuda.is_available();assert not (OUT/'frozen.json').exists(),'Frozen experiment cannot be retuned'
 torch.set_num_threads(2);torch.manual_seed(4201);np.random.seed(4201)
 source=json.loads((ROOT/'multiview-acquisition.json').read_text());rows=source['rows'];hashgroups={}
 for r in rows:hashgroups.setdefault(r['sha256'],[]).append(r)
 excluded={r['product'] for rr in hashgroups.values() if len({r['split'] for r in rr})>1 for r in rr}
 data={}
 for split in ['train','dev','test']:
  groups={}
  for r in rows:
   if r['split']==split and r['product'] not in excluded:groups.setdefault(r['product'],[]).append(r)
  xs=[]
  for key,rr in sorted(groups.items()):
   views=[]
   for r in sorted(rr,key=lambda x:x['view']):
    p=ROOT/r['path'];assert sha(p)==r['sha256']
    with Image.open(p) as im:
     im=im.convert('RGBA');bg=Image.new('RGBA',im.size,(238,238,238,255));bg.alpha_composite(im)
     views.append(torch.from_numpy(np.array(bg.convert('RGB').resize((224,224)),copy=True)).permute(2,0,1))
   assert len(views)==4;xs.append(torch.stack(views))
  data[split]=torch.stack(xs)
 parent=ROOT.parent/'guide_v41/results/model.pt';ck=torch.load(parent,map_location='cpu',weights_only=True)
 base=mobilenet_v3_small(weights=None).features.cuda();base.load_state_dict({k.removeprefix('features.'):v for k,v in ck['state'].items() if k.startswith('features.')})
 m=copy.deepcopy(base);initial={k:v.cpu().clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=.001)
 write('plan.json',dict(parent_sha256=sha(parent),source_sha256=sha(Path(__file__)),protocol_sha256=sha(ROOT/'multiview-protocol.json'),epochs=24,seed=4201,lr=2e-5,temperature=.12,group_batch=16,excluded_duplicate_products=sorted(excluded),counts={k:list(v.shape[:2]) for k,v in data.items()},selection='dev top1 then top5, earliest tie',test_tuning=False,scope='synthetic_cross_view_retrieval_only'))
 before=evaluate(base,data['dev']);write('before-dev.json',before);best=(-1,-1);history=[];start=time.monotonic();steps=0
 for epoch in range(1,25):
  m.train()
  for layer in m.modules():
   if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
  losses=[]
  for ids in torch.randperm(len(data['train'])).split(16):
   x=data['train'][ids].flatten(0,1);z=features(m,image(x,True));labels=torch.arange(len(ids),device='cuda').repeat_interleave(4)
   logits=z@z.T/.12;diag=torch.eye(len(z),device='cuda',dtype=torch.bool);positive=(labels[:,None]==labels[None,:])&~diag
   logits=logits.masked_fill(diag,-1e4);logprob=logits-logits.logsumexp(1,keepdim=True);loss=-(logprob*positive).sum()/positive.sum()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();losses.append(float(loss.detach()));steps+=1
  metric=evaluate(m,data['dev']);history.append(dict(epoch=epoch,loss=float(np.mean(losses)),dev=metric));score=(metric['top1'],metric['top5'])
  if score>best:
   best=score;chosen=epoch;torch.save(dict(state={k:v.cpu().clone() for k,v in m.state_dict().items()},scope='retrieval_only'),OUT/'encoder.pt')
  print('retrieval epoch',epoch,'dev',metric['top1'],'/',metric['queries'],flush=True)
 write('history.json',history);write('frozen.json',dict(selected_epoch=chosen,model_sha256=sha(OUT/'encoder.pt'),plan_sha256=sha(OUT/'plan.json'),gpu_training=True,steps=steps,seconds=time.monotonic()-start,test_tuning=False,app_applied=False))
 m.load_state_dict(torch.load(OUT/'encoder.pt',weights_only=True)['state']);updated=sum(not torch.equal(initial[k],v.cpu()) for k,v in m.state_dict().items())
 # This is the first evaluation of held-out product answers; no later selection.
 baseline=evaluate(base,data['test']);candidate=evaluate(m,data['test'])
 imnet=mobilenet_v3_small(weights=None);imnet.load_state_dict(torch.load(ROOT.parent/'torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth',weights_only=True));imnet=imnet.features.cuda()
 write('comparison.json',dict(v41_encoder=baseline,v42_encoder=candidate,imagenet_encoder=evaluate(imnet,data['test']),updated_tensors=updated,real_photos=False,error_detection_measured=False,physical_ar_verified=False,app_applied=False))
 print(json.dumps(json.loads((OUT/'comparison.json').read_text())),flush=True)
if __name__=='__main__':main()
