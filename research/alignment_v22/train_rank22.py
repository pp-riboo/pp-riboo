from utils22 import *
from view20 import SpatialView
import time
@torch.inference_mode()
def assess(m,data,ids,labels):
 m.eval();q=torch.cat([m(data['query'][ii].cuda().float()).cpu() for ii in [ids[i:i+32] for i in range(0,len(ids),32)]]);r=torch.cat([m(data['reference'][ii].cuda().float()).cpu() for ii in [ids[i:i+32] for i in range(0,len(ids),32)]]);sim=q@r.T;pred=sim.argmax(1);correct=labels[ids][pred]==labels[ids];return {'target_top1':float(correct.float().mean()),'count':len(ids)}
def main():
 assert read(ROOT/'results/data-audit.json')['passed']
 setup();assert not(ROOT/'results/ranker.pt').exists();data=torch.load(ROOT/'cache/ranking-pairs.pt',weights_only=True);rows=read(ROOT/'source/development-records.json');seqs=sorted({r['sequence'] for r in rows});labels=torch.tensor([seqs.index(r['sequence']) for r in rows]);tr=[i for i,r in enumerate(rows) if r['split']=='train'];dv=[i for i,r in enumerate(rows) if r['split']=='dev'];m=SpatialView().cuda();m.load_state_dict(torch.load(V20/'results/view.pt',weights_only=True,map_location='cpu')['state']);initial=snapshot(m);opt=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=1e-4);hist=[];best=-1.;t0=time.perf_counter();dump(ROOT/'results/ranker-initial.json',assess(m,data,dv,labels))
 for epoch in range(1,17):
  train_mode(m);order=np.random.permutation(tr);losses=[]
  for start in range(0,len(order),32):
   ii=order[start:start+32].tolist();q=data['query'][ii].cuda().float();r=data['reference'][ii].cuda().float();q=(q*(.75+.5*torch.rand(len(ii),1,1,1,device='cuda'))+torch.randn_like(q)*2).clamp(0,255);qe=m(q);re=m(r);z=qe@re.T/.07;positive=(labels[ii,None]==labels[ii][None,:]).cuda();loss=.5*((torch.logsumexp(z,1)-torch.logsumexp(z.masked_fill(~positive,-1e4),1)).mean()+(torch.logsumexp(z,0)-torch.logsumexp(z.masked_fill(~positive,-1e4),0)).mean());opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
  metric=assess(m,data,dv,labels);hist.append({'epoch':epoch,'loss':float(np.mean(losses)),**metric});dump(ROOT/'results/ranker-history.json',hist)
  if metric['target_top1']>best:
   best=metric['target_top1'];state=snapshot(m);changed=[k for k,v in state.items() if v.is_floating_point() and not torch.equal(v,initial[k])];torch.save({'state':state,'epoch':epoch,'development':metric,'changed_tensors':changed},ROOT/'results/ranker.pt')
  print('Target rank epoch',epoch,metric,flush=True)
 dump(ROOT/'results/ranker-training.json',{'epochs':16,'train_pairs':len(tr),'dev_pairs':len(dv),'parameters':sum(p.numel() for p in m.parameters()),'seconds':time.perf_counter()-t0,'checkpoint_sha256':sha(ROOT/'results/ranker.pt'),'gpu':torch.cuda.get_device_name(),'source_sha256':sha(Path(__file__))})
if __name__=='__main__':main()
