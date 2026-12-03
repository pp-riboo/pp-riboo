from pipeline26 import *
from train_regions23 import assess
import time

def main():
 setup();assert not(ROOT/'results/region.pt').exists();data=torch.load(ROOT/'cache/region-data.pt',weights_only=True);rows=read(ROOT/'source/region-records.json');tr=[r for r in rows if r['split']=='train'];dv=[r for r in rows if r['split']=='dev'];assert len(tr)==400 and len(dv)==80;assert not({r['sequence'] for r in tr}&{r['sequence'] for r in dv});m=QualityHead(data['features'].shape[1]).cuda();m.load_state_dict(torch.load(V23/'results/region.pt',weights_only=True)['state']);initial=snapshot(m);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.01);best=-1;hist=[];t0=time.perf_counter();before,_=assess(m,data,dv);dump(ROOT/'results/region-before.json',before)
 for epoch in range(1,41):
  m.train();losses=[]
  for j in np.random.permutation(len(tr)):
   r=tr[j];sl=slice(r['start'],r['start']+r['count']);x=data['features'][sl].cuda();y=data['labels'][sl].cuda();logit=m(x);reg=F.binary_cross_entropy_with_logits(logit,y);scores=ranking(logit);weights=F.softmax(y[:,2]/.1,dim=0);rank=-(weights*F.log_softmax(scores/.15,dim=0)).sum();loss=reg+.5*rank;opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
  metric,details=assess(m,data,dv);hist.append({'epoch':epoch,'loss':float(np.mean(losses)),**metric});dump(ROOT/'results/region-history.json',hist)
  if metric['selected_iou']>best:
   best=metric['selected_iou'];state=snapshot(m);torch.save({'state':state,'dimension':data['features'].shape[1],'epoch':epoch,'development':metric,'changed_tensors':[k for k in state if not torch.equal(state[k],initial[k])]},ROOT/'results/region.pt');dump(ROOT/'results/region-development.json',details)
  if epoch%5==0:print('Replay region head',epoch,metric,flush=True)
 dump(ROOT/'results/region-training.json',{'epochs':40,'seconds':time.perf_counter()-t0,'gpu':torch.cuda.get_device_name(),'parameters':sum(p.numel() for p in m.parameters()),'visual_backbones_frozen_for_this_stage':True,'initial_checkpoint_sha256':sha(V23/'results/region.pt'),'checkpoint_sha256':sha(ROOT/'results/region.pt'),'training_source_sha256':sha(Path(__file__)),'train_photos':400,'dev_photos':80,'test_used':False})
if __name__=='__main__':main()
