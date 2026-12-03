"""Offline controlled real/synthetic comparison. Test labels used only in evaluate()."""
import os,sys,json,hashlib,time,random
os.environ.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
sys.excepthook=lambda t,v,b:print('Experiment failed:',t.__name__,str(v)[:160])
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small
ROOT=Path(__file__).resolve().parents[2];AREA=Path(__file__).resolve().parent;OUT=AREA/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup():
 torch.set_num_threads(2);torch.manual_seed(2701);np.random.seed(2701);random.seed(2701);torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available(),'CUDA required'
def prepare():
 if (AREA/'protocol.json').exists():raise ValueError('Existing protocol preserved')
 real=[]
 for r in read(ROOT/'research/image_v7/results/lego/records.json'):
  split='train' if r['category'] in ['Bird','Parrot','Scorpion'] else 'dev' if r['category']=='Unicorn' else 'test'
  if split=='test' and r['role']!='test':continue
  if split=='dev' and r['role']=='fit':continue
  if r['path']==r['reference']:continue
  row={'image':'research/'+r['path'].replace('\\','/'),'reference':'research/'+r['reference'].replace('\\','/'),
       'mask':'research/'+r['mask'].replace('\\','/') if r['mask'] else '', 'source':'public_real_MAD','split':split,'label':r['label'],'category':r['category']}
  assert sha(ROOT/row['image'])==r['sha256']
  real.append(row)
 syn=[]
 for line in (AREA/'synthetic/records.jsonl').read_text().splitlines():
  r=json.loads(line)
  for key in ['image','reference','mask']:
   if r[key]:r[key]='research/omr_error_v27/synthetic/'+r[key]
  r['category']='OMR21340-panel-'+Path(r['image']).name[1];syn.append(r)
 allrows=real+syn;seen={}
 for r in allrows:
  digest=sha(ROOT/r['image']);r['sha256']=digest
  if digest in seen and seen[digest]!=r['split']:raise ValueError('Cross-split duplicate image')
  seen[digest]=r['split']
 write(AREA/'records.json',allrows)
 write(AREA/'protocol.json',{'seed':2701,'epochs':20,'batch':16,'steps_per_epoch':20,'arms':['real','synthetic','mixed'],
  'real_train_categories':['Bird','Parrot','Scorpion'],'real_dev':['Unicorn'],'real_test':['Pig','Elephant'],
  'synthetic_train_panels':[0,1],'synthetic_dev_panels':[2],'synthetic_test_panels':[3],
  'selection':'real Unicorn development F2 under FPR <= 0.20; same rule for all arms; frozen before held evaluation',
  'reference_conditioned':True,'previous_test_reused':True,'automatic_approval':False,
  'counts':{source:{split:sum(r['source']==source and r['split']==split for r in allrows) for split in ['train','dev','test']} for source in ['public_real_MAD','synthetic_omr']},
  'records_sha256':sha(AREA/'records.json'),'training_source_sha256':sha(Path(__file__))})
 print(read(AREA/'protocol.json')['counts'],flush=True)
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.features=mobilenet_v3_small(weights=None).features
  self.segment=nn.Sequential(nn.Conv2d(72,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,1,1))
  self.classify=nn.Sequential(nn.Linear(1729,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,1))
 def maps(self,x):
  x=self.features[:4](x);low=x
  return low,self.features[4:](x)
 def forward(self,q,r):
  a,b=self.maps(q);c,d=self.maps(r)
  seg=self.segment(torch.cat([a,c,(a-c).abs()],1));high=torch.cat([b,d,(b-d).abs()],1).mean((2,3))
  top=seg.flatten(1).topk(8,dim=1).values.mean(1,keepdim=True)
  return self.classify(torch.cat([high,top],1)).squeeze(1),F.interpolate(seg,(40,40),mode='bilinear',align_corners=False)
def load(rows):
 cache={}
 def image(path,size):
  if path not in cache:
   with Image.open(ROOT/path) as im:cache[path]=np.array(ImageOps.exif_transpose(im).convert('RGB').resize((size,size)),copy=True)
  return cache[path]
 q=torch.stack([torch.from_numpy(image(r['image'],160)).permute(2,0,1) for r in rows]);ref=torch.stack([torch.from_numpy(image(r['reference'],160)).permute(2,0,1) for r in rows])
 masks=[]
 for r in rows:
  if not r['mask']:masks.append(torch.zeros(1,40,40));continue
  with Image.open(ROOT/r['mask']) as im:masks.append(torch.from_numpy((np.array(im.convert('L').resize((40,40),Image.Resampling.NEAREST))>0).astype('float32'))[None])
 return q,ref,torch.tensor([r['label'] for r in rows]).float(),torch.stack(masks)
def norm(x):return (x.float()/255-x.new_tensor([.485,.456,.406],dtype=torch.float32)[None,:,None,None])/x.new_tensor([.229,.224,.225],dtype=torch.float32)[None,:,None,None]
def inference(model,data):
 model.eval();scores=[];masks=[]
 with torch.no_grad():
  for i in range(0,len(data[0]),16):
   logit,mask=model(norm(data[0][i:i+16].cuda()),norm(data[1][i:i+16].cuda()));scores.extend(logit.sigmoid().cpu().tolist());masks.append(mask.sigmoid().cpu())
 return np.array(scores),torch.cat(masks)
def metrics(y,s,t):
 y=np.asarray(y).astype(bool);p=np.asarray(s)>=t;tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
 pos=np.asarray(s)[y];neg=np.asarray(s)[~y]
 auc=float(((pos[:,None]>neg).mean() + .5*(pos[:,None]==neg).mean())) if len(pos)*len(neg) else None
 return {'missing':tp+fn,'hits':tp,'normal':tn+fp,'false_alarms':fp,'recall':tp/max(1,tp+fn),'fpr':fp/max(1,fp+tn),'f2':5*tp/max(1,5*tp+4*fn+fp),'auc':auc}
def threshold(y,s):
 candidates=[]
 for t in [0.0,*sorted(set(s.tolist())),1.000001]:
  m=metrics(y,s,t)
  if m['fpr']<=.20:candidates.append(((m['f2'],-m['fpr'],t),t,m))
 return max(candidates)[1:]
def train():
 setup();protocol=read(AREA/'protocol.json');assert sha(Path(__file__))==protocol['training_source_sha256']
 assert sha(AREA/'records.json')==protocol['records_sha256']
 if (OUT/'frozen.json').exists():raise ValueError('Existing training preserved')
 rows=read(AREA/'records.json');pools={s:load([r for r in rows if r['split']=='train' and r['source']==s]) for s in ['public_real_MAD','synthetic_omr']}
 dev=load([r for r in rows if r['split']=='dev' and r['source']=='public_real_MAD'])
 weights=next((ROOT/'research/torch-cache').rglob('mobilenet_v3_small-047dcff4.pth'))
 pre=torch.load(weights,map_location='cpu',weights_only=True);initial=Net();initial.features.load_state_dict({k[len('features.'):]:v for k,v in pre.items() if k.startswith('features.')})
 init={k:v.detach().clone() for k,v in initial.state_dict().items()};proof={};OUT.mkdir(exist_ok=True)
 for arm in protocol['arms']:
  setup();model=Net().cuda();model.load_state_dict(init);opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01);best=None;history=[];start=time.monotonic();grad=False
  for epoch in range(20):
   model.train()
   for m in model.modules():
    if isinstance(m,nn.BatchNorm2d):m.eval()
   for step in range(20):
    selected=[]
    for source,count in ([('public_real_MAD',16)] if arm=='real' else [('synthetic_omr',16)] if arm=='synthetic' else [('public_real_MAD',8),('synthetic_omr',8)]):
     pool=pools[source];ids=[]
     for label in (0,1):
      choices=torch.where(pool[2]==label)[0];ids.extend(choices[torch.randint(len(choices),(count//2,))].tolist())
     selected.append(tuple(t[ids] for t in pool))
    q,r,y,mask=[torch.cat([d[k] for d in selected]).cuda() for k in range(4)]
    q=(q.float()*torch.empty(len(q),1,1,1,device='cuda').uniform_(.85,1.15)).clamp(0,255);r=(r.float()*torch.empty(len(r),1,1,1,device='cuda').uniform_(.85,1.15)).clamp(0,255)
    logit,pred=model(norm(q),norm(r));loss=F.binary_cross_entropy_with_logits(logit,y)+.4*F.binary_cross_entropy_with_logits(pred,mask,pos_weight=torch.tensor(20.,device='cuda'))
    opt.zero_grad();loss.backward();grad=grad or bool(model.features[0][0].weight.grad.abs().sum()>0);torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
   scores,_=inference(model,dev);t,metric=threshold(dev[2],scores);key=(metric['f2'],-metric['fpr'],metric['auc'])
   history.append({'epoch':epoch+1,'loss':float(loss),'threshold':float(t),'development':metric})
   if best is None or key>best:
    best=key;chosen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};saved={'epoch':epoch+1,'threshold':float(t),'development':metric}
   print(arm,epoch+1,round(float(loss),4),metric,flush=True)
  torch.save({'state':chosen,**saved},OUT/(arm+'.pt'))
  changed=sum(not torch.equal(init[k],v) for k,v in chosen.items() if k.startswith('features.'))
  proof[arm]={'cuda':True,'epochs_completed':20,'optimizer_steps':400,'parameters':sum(p.numel() for p in model.parameters()),'backbone_gradient_observed':grad,'changed_feature_tensors':changed,'seconds':round(time.monotonic()-start,2),**saved}
  write(OUT/(arm+'-history.json'),history)
 write(OUT/'training-proof.json',proof);write(OUT/'frozen.json',{'source':sha(Path(__file__)),'records':sha(AREA/'records.json'),'protocol':sha(AREA/'protocol.json'),'initial_weights':sha(weights),'checkpoints':{a:sha(OUT/(a+'.pt')) for a in protocol['arms']}})
def evaluate():
 setup();lock=read(OUT/'frozen.json');assert lock['source']==sha(Path(__file__)) and lock['records']==sha(AREA/'records.json')
 if (OUT/'comparison.json').exists():raise ValueError('Existing evaluation preserved')
 rows=read(AREA/'records.json');results={}
 for source in ['public_real_MAD','synthetic_omr']:
  subset=[r for r in rows if r['split']=='test' and r['source']==source];data=load(subset);results[source]={}
  for arm,digest in lock['checkpoints'].items():
   assert sha(OUT/(arm+'.pt'))==digest
   ck=torch.load(OUT/(arm+'.pt'),map_location='cpu',weights_only=True);model=Net().cuda();model.load_state_dict(ck['state']);scores,masks=inference(model,data)
   missing=data[2].bool();binary=masks>=.5;truth=data[3].bool();inter=(binary&truth).flatten(1).sum(1);union=(binary|truth).flatten(1).sum(1).clamp_min(1)
   m=metrics(data[2],scores,ck['threshold']);m['missing_mask_iou']=float((inter/union)[missing].mean());m['per_category']={c:metrics([r['label'] for r in subset if r['category']==c],[s for r,s in zip(subset,scores) if r['category']==c],ck['threshold']) for c in sorted({r['category'] for r in subset})};results[source][arm]=m
   write(OUT/(source+'-'+arm+'-predictions.json'),[{'image':r['image'],'score':float(s),'label':r['label'],'source':source,'threshold':ck['threshold'],'can_advance':False} for r,s in zip(subset,scores)])
 old=read(ROOT/'research/recall_v8/results/lego/comparison.json')['rows']['v8_retrained_development_threshold'];old=[r for r in old if r['category'] in ['Pig','Elephant']]
 results['historical_v8_same_real_images']={'missing':sum(r['label'] for r in old),'hits':sum(bool(r['label']) and r['raw_error'] for r in old),'normal':sum(not r['label'] for r in old),'false_alarms':sum(not r['label'] and r['raw_error'] for r in old),'warning':'Different training/fold/calibration design. Descriptive reference, not a controlled ablation.'}
 write(OUT/'comparison.json',results);print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':{'prepare':prepare,'train':train,'evaluate':evaluate}[sys.argv[1]]()
