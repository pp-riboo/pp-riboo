from utils26 import *
from model21 import LocalDescriptor,sample,correspondence_loss
from train21 import augment
import time

def dense_direction(a,b,axy,bxy,bmask):
 # Training sees all foreground positions, as inference does, not just 128 negatives.
 desc=F.normalize(sample(a,axy),dim=-1);logits=desc@b.flatten(2)/.07
 h,w=b.shape[-2:];yy,xx=torch.meshgrid(torch.arange(h,device=b.device),torch.arange(w,device=b.device),indexing='ij');grid=torch.stack([xx,yy],-1).reshape(-1,2)*223/(w-1)
 valid=F.interpolate(bmask[:,None].float(),(h,w),mode='nearest').flatten(2)>.5
 distance=torch.cdist(bxy,grid[None].expand(len(b),-1,-1));positive=(distance<=6)&valid;usable=positive.any(-1)
 if not usable.any():return logits.sum()*0
 # Multiple adjacent pixels can describe one surface patch at stride four.
 all_log=torch.logsumexp(logits.masked_fill(~valid,-1e4),-1)
 pos_log=torch.logsumexp(logits.masked_fill(~positive,-1e4),-1)
 return (all_log-pos_log)[usable].mean()

@torch.inference_mode()
def evaluate(model,data,records,ids):
 model.eval();details=[]
 for start in range(0,len(ids),12):
  ii=ids[start:start+12];q=model(data['query'][ii].cuda().float());r=model(data['reference'][ii].cuda().float());a=F.normalize(sample(q,data['query_xy'][ii].cuda()),dim=-1);scores=a@r.flatten(2);mask=F.interpolate(data['rmask'][ii,None].cuda().float(),r.shape[-2:],mode='nearest').flatten(2);scores=scores.masked_fill(mask<.5,-2);k=scores.argmax(2);pred=torch.stack([k%r.shape[-1],k//r.shape[-1]],-1)*223/(r.shape[-1]-1);dist=(pred-data['reference_xy'][ii].cuda()).norm(dim=-1).cpu().numpy()
  for j,i in enumerate(ii):details.append({'index':int(i),'sequence':records[i]['sequence'],'kind':records[i]['kind'],'pck5':float((dist[j]<=5).mean()),'pck8':float((dist[j]<=8).mean()),'median_px':float(np.median(dist[j]))})
 result={}
 for kind in ['near','exact']:
  rows=[r for r in details if r['kind']==kind];seqs=sorted({r['sequence'] for r in rows});result[kind]={'pairs':len(rows),'objects':len(seqs),'pck5':float(np.mean([r['pck5'] for r in rows])),'pck8':float(np.mean([r['pck8'] for r in rows])),'mean_pair_median_px':float(np.mean([r['median_px'] for r in rows])),'object_macro_pck8':float(np.mean([np.mean([r['pck8'] for r in rows if r['sequence']==s]) for s in seqs]))}
 return result,details

def main():
 setup();assert torch.cuda.is_available();assert not(ROOT/'results/local.pt').exists();data=torch.load(ROOT/'cache/pairs.pt',weights_only=True,mmap=True);records=read(ROOT/'source/pair-records.json');tr=[i for i,r in enumerate(records) if r['split']=='train'];dv=[i for i,r in enumerate(records) if r['split']=='dev']
 replay=torch.load(V21/'cache/pairs.pt',weights_only=True,mmap=True);replay_rows=read(V21/'source/pair-records.json');replay_ids=[i for i,r in enumerate(replay_rows) if r['split']=='train'];assert not({records[i]['sequence'] for i in tr}&{records[i]['sequence'] for i in dv})
 m=LocalDescriptor().cuda();m.load_state_dict(torch.load(V21/'results/local.pt',weights_only=True)['state']);initial=snapshot(m);opt=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=1e-4);rng=np.random.default_rng(20261129);hist=[];best=-1;t0=time.perf_counter();before,details=evaluate(m,data,records,dv);dump(ROOT/'results/local-before.json',{'metrics':before,'details':details});print('Frozen v21/v25 CNN on surface pairs',before,flush=True)
 for epoch in range(1,13):
  train_mode(m);losses=[];order=rng.permutation(tr)
  for step,start in enumerate(range(0,len(order),12)):
   old=step%4==3;ids=rng.choice(replay_ids,12,replace=False).tolist() if old else order[start:start+12].tolist();d=replay if old else data
   q=d['query'][ids].cuda().float();r=d['reference'][ids].cuda().float();qxy=d['query_xy'][ids].cuda();rxy=d['reference_xy'][ids].cuda();qm=d['qmask'][ids].cuda();rm=d['rmask'][ids].cuda()
   # Photometric variation does not invalidate physical surface coordinates.
   q=(q*(.7+.6*torch.rand(len(q),1,1,1,device='cuda'))+torch.randn_like(q)*3).clamp(0,255)
   choose=torch.randperm(qxy.shape[1],device='cuda')[:128];qxy=qxy[:,choose];rxy=rxy[:,choose];feat=m(torch.cat([q,r]));a,b=feat.chunk(2);pair=correspondence_loss(a,b,qxy,rxy)
   loss=pair if old else .25*pair+.5*(dense_direction(a,b,qxy,rxy,rm)+dense_direction(b,a,rxy,qxy,qm))
   assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach()))
  metric,details=evaluate(m,data,records,dv);score=metric['near']['object_macro_pck8'];hist.append({'epoch':epoch,'loss':float(np.mean(losses)),'development':metric,'elapsed_seconds':time.perf_counter()-t0});dump(ROOT/'results/local-history.json',hist)
  if score>best:
   best=score;state=snapshot(m);changed=[k for k in state if state[k].is_floating_point() and not torch.equal(state[k],initial[k])];torch.save({'state':state,'epoch':epoch,'development':metric,'changed_tensors':changed,'seed':20261129},ROOT/'results/local.pt');dump(ROOT/'results/local-development.json',{'metrics':metric,'details':details})
  print('CNN epoch',epoch,'loss',round(hist[-1]['loss'],4),'near PCK8',round(score,4),'exact PCK8',round(metric['exact']['pck8'],4),flush=True)
 ck=torch.load(ROOT/'results/local.pt',weights_only=True);dump(ROOT/'results/local-training.json',{'complete':True,'epochs':12,'selected_epoch':ck['epoch'],'train_pairs':len(tr),'dev_pairs':len(dv),'replay_train_pairs_available':len(replay_ids),'parameters':sum(p.numel() for p in m.parameters()),'changed_tensors':len(ck['changed_tensors']),'seconds':time.perf_counter()-t0,'device':torch.cuda.get_device_name(),'initial_sha256':sha(V21/'results/local.pt'),'checkpoint_sha256':sha(ROOT/'results/local.pt'),'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(ROOT/'protocol.json'),'test_used':False,'app_applied':False})
if __name__=='__main__':main()
