"""Local CUDA deep fine-tuning. No external query labels are read by selection."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *

class PairClassifier(torch.nn.Module):
 def __init__(self,state=None):
  super().__init__();self.encoder=encoder(state);self.head=torch.nn.Sequential(torch.nn.Linear(1536,256),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(256,1))
 def forward(self,pair):
  a=self.encoder(normalize(pair[:,:3]));b=self.encoder(normalize(pair[:,3:]));return self.head(torch.cat((a,b,(a-b).abs()),1)).flatten()

def met(y,s,t):
 y=y.cpu().bool();p=s.cpu()>=t;tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
 return {'errors':tp+fn,'hits':tp,'normal':fp+tn,'false_alarms':fp,'recall':tp/max(1,tp+fn),'false_positive_rate':fp/max(1,fp+tn),'precision':tp/max(1,tp+fp),'error_f1':2*tp/max(1,2*tp+fp+fn),'balanced_accuracy':.5*(tp/max(1,tp+fn)+tn/max(1,tn+fp)),'threshold':float(t)}

def select_threshold(y,s):
 best=None
 for t in sorted(set(s.double().tolist()+[0.,1.000001])):
  m=met(y,s,t)
  if m['false_positive_rate']>.2+1e-9:continue
  key=(m['error_f1'],-m['false_positive_rate'],t)
  if best is None or key>best[0]:best=(key,m)
 return best[1]

@torch.inference_mode()
def infer(m,pairs):
 m.eval();return torch.cat([m(pairs[j:j+16].cuda().float()).cpu() for j in range(0,len(pairs),16)])

def main():
 setup();assert torch.cuda.is_available();assert not(ROOT/'results/training-start.json').exists();rows=read(ROOT/'records.json');cache=torch.load(ROOT/'cache/pairs.pt',weights_only=True);trainids=[i for i,r in enumerate(rows) if r['split']=='train'];devids=[i for i,r in enumerate(rows) if r['split']=='dev'];assert trainids and devids;tx=cache['pairs'][trainids];dx=cache['pairs'][devids];ty=torch.tensor([rows[i]['label'] for i in trainids]).float();dy=torch.tensor([rows[i]['label'] for i in devids]).float();del cache
 assert all(rows[i]['domain']=='LAD-real' for i in trainids+devids)
 dump(ROOT/'results/training-start.json',{'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(ROOT/'protocol.json'),'amendment_sha256':sha(ROOT/'protocol-amendment.json'),'records_sha256':sha(ROOT/'records.json'),'train_ids':trainids,'dev_ids':devids,'device':torch.cuda.get_device_name(),'external_rows_used':0,'epochs':30,'seeds':[20261129,20261130,20261131]});(ROOT/'results/training-source-at-start.py').write_bytes(Path(__file__).read_bytes())
 initialstate=torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True,map_location='cpu');classweight=torch.tensor([len(ty)/(2*int((ty==label).sum())) for label in [0,1]]).cuda();selected=[];devlogits=[]
 for s in [20261129,20261130,20261131]:
  torch.manual_seed(s);np.random.seed(s);m=PairClassifier(initialstate).cuda();initial=snapshot(m.encoder);opt=torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':1e-5},{'params':m.head.parameters(),'lr':1e-3}],weight_decay=1e-4);best=None;history=[];start=time.perf_counter()
  for epoch in range(1,31):
   mode(m);order=torch.randperm(len(tx));losses=[]
   for j in range(0,len(tx),16):
    ids=order[j:j+16];x=tx[ids].cuda().float();y=ty[ids].cuda();flip=torch.rand(len(x),device='cuda')<.5;x[flip]=x[flip].flip(-1);gain=.8+.4*torch.rand(len(x),1,1,1,device='cuda');x=(x*gain).clamp(0,255);opt.zero_grad(set_to_none=True);z=m(x);loss=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*classweight[y.long()]).mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
   dz=infer(m,dx);devloss=float(F.binary_cross_entropy_with_logits(dz,dy));metric=select_threshold(dy,dz.sigmoid());key=(metric['error_f1'],-devloss,-epoch);history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'dev_loss':devloss,'dev_metrics':metric})
   if best is None or key>best[0]:best=(key,snapshot(m),dz.clone(),metric,epoch,proof(initial,m.encoder))
   print('train',s,'epoch',epoch,'loss',round(float(np.mean(losses)),4),'dev F1',round(metric['error_f1'],4),flush=True)
  name=f'pair-{s}.pt';torch.save({'state':best[1],'seed':s,'epoch':best[4],'threshold':best[3]['threshold'],'architecture':'shared-resnet18-1536-256-1','can_advance':False},ROOT/'results'/name);record={'checkpoint':name,'sha256':sha(ROOT/'results'/name),'seed':s,'epoch':best[4],'dev_metrics':best[3],'encoder_update':best[5],'seconds':time.perf_counter()-start,'trainable_parameters':sum(p.numel() for p in m.parameters())};dump(ROOT/f'results/history-{s}.json',history);selected.append(record);devlogits.append(best[2]);del m,opt;torch.cuda.empty_cache()
 ensemble=torch.stack(devlogits).mean(0).sigmoid();selection={'members':selected,'ensemble_dev':select_threshold(dy,ensemble),'threshold_source':'LAD270 degree development only','protocol_sha256':sha(ROOT/'protocol.json'),'amendment_sha256':sha(ROOT/'protocol-amendment.json'),'external_test_used_for_selection':False,'can_advance':False};dump(ROOT/'results/selection-before-external.json',selection);dump(ROOT/'results/dev-predictions.json',[{'path':rows[i]['path'],'label':int(dy[j]),'member_logits':[float(z[j]) for z in devlogits],'ensemble_score':float(ensemble[j])} for j,i in enumerate(devids)]);print('training complete',selection['ensemble_dev'],flush=True)
if __name__=='__main__':main()
