"""Local GPU segmentation; never reads any evaluation source."""
from common import *
from model import TargetDetector
from augment import batch
import time
def loss(z,y):
 prob=z.sigmoid();bce=F.binary_cross_entropy_with_logits(z,y,reduction='none');valid=y.flatten(1).sum(1)>0
 dice=1-(2*(prob*y).sum((1,2,3))+1)/((prob+y).sum((1,2,3))+1)
 hard=(bce*(1-y)).flatten(1).topk(z.shape[-1]*z.shape[-2]//10,1).values.mean()
 return bce.mean()+.5*(dice[valid].mean() if valid.any() else dice.sum()*0)+.5*hard
@torch.inference_mode()
def predict(m,x,refs):
 m.eval();return torch.cat([m(x[i:i+16].cuda().float(),refs[i:i+16].cuda().float())[0].sigmoid().cpu() for i in range(0,len(x),16)])
def metrics(p,y,t=.5):
 mask=p>t;y=y.bool();positive=y.flatten(1).sum(1)>0;inter=(mask&y).sum((1,2,3));union=(mask|y).sum((1,2,3));iou=inter/union.clamp_min(1)
 return dict(iou=float(iou[positive].mean()),recall=float((inter/y.sum((1,2,3)).clamp_min(1))[positive].float().mean()),background_fp=float((mask&~y).float().mean()),absent_area=float(mask[~positive].float().mean()) if (~positive).any() else 0.,absent_false_positive=int((mask[~positive].flatten(1).sum(1)>=8).sum()),absent_count=int((~positive).sum()),count=len(p))
def main():
 setup();assert not(ROOT/'frozen.json').exists();assert not(ROOT/'training-start.json').exists()
 d=torch.load(ROOT/'data.pt',weights_only=True);tr=d['train'];dv=d['dev'];rng=np.random.default_rng(4301)
 fixed_ids=dv[torch.linspace(0,len(dv)-1,240).round().long()];cx,cy,ca,cr=batch(d,fixed_ids,dv,np.random.default_rng(430200),True)
 torch.save(dict(images=cx,masks=cy,all_masks=ca,references=cr),ROOT/'dev-composites.pt')
 realrefs=d['references'][d['labels'][dv]];m=TargetDetector().cuda();parent=RESEARCH/'alignment_v24/results/detector.pt';missing=m.load_state_dict(torch.load(parent,weights_only=True,map_location='cpu')['state'],strict=False);assert all(k.startswith('target_') for k in missing.missing_keys) and not missing.unexpected_keys
 init=snap(m);back=[p for n,p in m.named_parameters() if n.startswith(('stem','layer'))];heads=[p for n,p in m.named_parameters() if not n.startswith(('stem','layer'))];opt=torch.optim.AdamW([dict(params=back,lr=2e-5),dict(params=heads,lr=1e-4)],weight_decay=1e-4)
 def evaluate():
  a=predict(m,d['images'][dv],realrefs);b=predict(m,cx,cr);return a,b,metrics(a,d['masks'][dv]),metrics(b,cy)
 a,b,original,composite=evaluate();write(ROOT/'before-dev.json',dict(real=original,composite=composite));torch.save(dict(state=init,epoch=0),ROOT/'model.pt');best=.5*(original['iou']+composite['iou'])-.25*composite['absent_area'];chosen=0;history=[];steps=0;start=time.monotonic()
 write(ROOT/'training-start.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),data_manifest_sha256=sha(ROOT/'data-manifest.json'),parent_sha256=sha(parent),sources={p.name:sha(p) for p in [ROOT/'common.py',ROOT/'model.py',ROOT/'augment.py',Path(__file__)]},parameters=sum(p.numel() for p in m.parameters()),device=torch.cuda.get_device_name(),test_read=False))
 for epoch in range(1,21):
  m.train()
  for layer in m.modules():
   if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
  losses=[]
  for ids in tr[torch.randperm(len(tr))].split(16):
   x,y,anymask,ref=batch(d,ids,tr,rng);z,ordinary=m(x.cuda().float(),ref.cuda().float());objective=loss(z,y.cuda().float())+.25*loss(ordinary,anymask.cuda().float())
   assert torch.isfinite(objective);opt.zero_grad(set_to_none=True);objective.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();steps+=1;losses.append(float(objective.detach()))
  a,b,real,comp=evaluate();eligible=real['iou']>=original['iou']-.04;score=.5*(real['iou']+comp['iou'])-.25*comp['absent_area'];history.append(dict(epoch=epoch,loss=float(np.mean(losses)),real=real,composite=comp,score=score,eligible=eligible));write(ROOT/'history.json',history)
  if eligible and score>best:best=score;chosen=epoch;torch.save(dict(state=snap(m),epoch=epoch),ROOT/'model.pt')
  print('v43 epoch',epoch,'real IoU',round(real['iou'],4),'composite',round(comp['iou'],4),'absent',round(comp['absent_area'],4),'eligible',eligible,flush=True)
 m.load_state_dict(torch.load(ROOT/'model.pt',weights_only=True)['state']);a,b,_,_=evaluate();grid=[]
 for threshold in read(ROOT/'protocol.json')['mask_threshold_grid']:
  real=metrics(a,d['masks'][dv],threshold);comp=metrics(b,cy,threshold);score=.5*(real['iou']+comp['iou'])-.25*comp['absent_area'];grid.append(dict(threshold=threshold,real=real,composite=comp,score=score))
 winner=max(grid,key=lambda r:r['score']);write(ROOT/'development.json',dict(chosen=winner,grid=grid));write(ROOT/'frozen.json',dict(model_sha256=sha(ROOT/'model.pt'),protocol_sha256=sha(ROOT/'protocol.json'),development_sha256=sha(ROOT/'development.json'),sources={p.name:sha(p) for p in [ROOT/'common.py',ROOT/'model.py',ROOT/'augment.py',Path(__file__)]},selected_epoch=chosen,threshold=winner['threshold'],steps=steps,seconds=time.monotonic()-start,changed_tensors=sum(not torch.equal(init[k],v.cpu()) for k,v in m.state_dict().items()),test_tuning=False,app_applied=False));print('FROZEN v43',chosen,winner,flush=True)
if __name__=='__main__':main()
