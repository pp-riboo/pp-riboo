"""Development-only revision: preserve segmentation, use frozen CAD ranker separately."""
from common import *
from augment import batch,background
import time
sys.path.insert(0,str(RESEARCH/'alignment_v20'))
from detector20 import Detector
from train_detector20 import objective
from train import metrics
@torch.inference_mode()
def predict(m,x):
 m.eval();return torch.cat([m(b.cuda().float()).sigmoid().cpu() for b in x.split(16)])
def main():
 setup(4311);assert not(ROOT/'frozen.json').exists();assert not(ROOT/'foreground-start.json').exists()
 d=torch.load(ROOT/'data.pt',weights_only=True);tr=d['train'];dv=d['dev'];rng=np.random.default_rng(4311)
 comp=torch.load(ROOT/'dev-composites.pt',weights_only=True);er=np.random.default_rng(431201);empty=torch.stack([tensor(background(d,er)) for _ in range(80)])
 cx=torch.cat([comp['images'],empty]);cy=torch.cat([comp['all_masks'],torch.zeros(80,1,256,256,dtype=torch.uint8)])
 torch.save(dict(images=cx,masks=cy),ROOT/'foreground-dev.pt')
 m=Detector().cuda();parent=RESEARCH/'alignment_v24/results/detector.pt';m.load_state_dict(torch.load(parent,weights_only=True,map_location='cpu')['state']);initial=snap(m)
 opt=torch.optim.AdamW([dict(params=[p for n,p in m.named_parameters() if n.startswith(('stem','layer'))],lr=1e-5),dict(params=[p for n,p in m.named_parameters() if not n.startswith(('stem','layer'))],lr=5e-5)],weight_decay=1e-4)
 def evaluate():return metrics(predict(m,d['images'][dv]),d['masks'][dv]),metrics(predict(m,cx),cy)
 before_real,before_comp=evaluate();write(ROOT/'foreground-before.json',dict(real=before_real,composite=before_comp));best=-1;hist=[];steps=0;start=time.monotonic();torch.save(dict(state=initial,epoch=0),ROOT/'foreground.pt')
 write(ROOT/'foreground-start.json',dict(parent_sha256=sha(parent),recipe='16 epochs v24 warm start, 30% original /70% composites, 15% empty, auxiliary CAD selection remains frozen v22 ranker; train/dev only',selection='.6 real IoU+.4 composite IoU-.25 empty area, real >= initial-.03',train=len(tr),dev=len(dv),trainable_parameters=sum(p.numel() for p in m.parameters()),test_read=False,source_sha256=sha(Path(__file__))))
 for epoch in range(1,17):
  m.train()
  for l in m.modules():
   if isinstance(l,torch.nn.BatchNorm2d):l.eval()
  losses=[]
  for ids in tr[torch.randperm(len(tr))].split(16):
   x,_,y,_=batch(d,ids,tr,rng)
   for j in range(len(x)):
    if rng.random()<.15:x[j]=tensor(background(d,rng));y[j]=0
   loss=objective(m(x.cuda().float()),y.cuda().float());opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()));steps+=1
  real,comp=evaluate();eligible=real['iou']>=before_real['iou']-.03;score=.6*real['iou']+.4*comp['iou']-.25*comp['absent_area'];hist.append(dict(epoch=epoch,real=real,composite=comp,eligible=eligible,score=score,loss=float(np.mean(losses))));write(ROOT/'foreground-history.json',hist)
  if eligible and score>best:best=score;torch.save(dict(state=snap(m),epoch=epoch,real=real,composite=comp),ROOT/'foreground.pt')
  print('foreground',epoch,'real',round(real['iou'],4),'mixed',round(comp['iou'],4),'empty',round(comp['absent_area'],5),'eligible',eligible,flush=True)
 ck=torch.load(ROOT/'foreground.pt',weights_only=True);m.load_state_dict(ck['state']);real,comp=evaluate();write(ROOT/'foreground-training.json',dict(epochs=16,steps=steps,selected_epoch=ck['epoch'],seconds=time.monotonic()-start,changed_tensors=sum(not torch.equal(initial[k],v.cpu()) for k,v in m.state_dict().items()),real=real,composite=comp,model_sha256=sha(ROOT/'foreground.pt'),gpu=torch.cuda.get_device_name(),test_read=False));print('Foreground trained',ck['epoch'],flush=True)
if __name__=='__main__':main()
