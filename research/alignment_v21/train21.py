from model21 import *
import time
def evaluate(model,data,records,ids):
 model.eval();totals={k:[] for k in ['near','exact']}
 with torch.inference_mode():
  for start in range(0,len(ids),12):
   ii=ids[start:start+12];q=model(data['query'][ii].cuda().float());r=model(data['reference'][ii].cuda().float());xy=data['query_xy'][ii].cuda();target=data['reference_xy'][ii].cuda();a=F.normalize(sample(q,xy),dim=-1);flat=r.flatten(2);sim=a@flat;mask=F.interpolate(data['rmask'][ii,None].cuda().float(),r.shape[-2:],mode='nearest').flatten(2);sim=sim.masked_fill(mask<.5,-2);k=sim.argmax(2);pred=torch.stack([k%r.shape[-1],k//r.shape[-1]],-1)*223/(r.shape[-1]-1);dist=(pred-target).norm(dim=-1).cpu().numpy()
   for j,i in enumerate(ii):totals[records[i]['kind']].extend(dist[j].tolist())
 return {k:{'pck5':float(np.mean(np.array(v)<=5)),'pck8':float(np.mean(np.array(v)<=8)),'median_pixel_error':float(np.median(v)),'points':len(v)} for k,v in totals.items()}
def augment(q,r,xy,rng):
 n=len(r);angles=(torch.rand(n,device='cuda')-.5)*.52;scale=.9+.2*torch.rand(n,device='cuda');c=angles.cos()*scale;s=angles.sin()*scale;A=torch.zeros(n,3,3,device='cuda');A[:,0,0]=c;A[:,0,1]=-s;A[:,1,0]=s;A[:,1,1]=c;A[:,2,2]=1;A[:,:2,2]=(torch.rand(n,2,device='cuda')-.5)*.08
 grid=F.affine_grid(torch.linalg.inv(A)[:,:2],r.shape,align_corners=True);r=F.grid_sample(r-238,grid,align_corners=True)+238;p=xy/223*2-1;p=torch.cat([p,torch.ones_like(p[:,:,:1])],2)@A.transpose(1,2);xy=(p[:,:,:2]+1)*223/2
 gain=.7+.6*torch.rand(n,1,1,1,device='cuda');q=(q*gain+torch.randn_like(q)*3).clamp(0,255)
 return q,r,xy
def main():
 setup();assert torch.cuda.is_available();assert not(ROOT/'results/local.pt').exists();data=torch.load(ROOT/'cache/pairs.pt',weights_only=True);records=read(ROOT/'source/pair-records.json');train=[i for i,r in enumerate(records) if r['split']=='train'];dev=[i for i,r in enumerate(records) if r['split']=='dev'];m=LocalDescriptor(True).cuda();before=snapshot(m);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4);rng=np.random.default_rng(20261129);hist=[];best=-1;t0=time.perf_counter();initial=evaluate(m,data,records,dev);dump(ROOT/'results/initial-local-metrics.json',initial);print('Initial',initial,flush=True)
 for epoch in range(1,25):
  train_mode(m);order=rng.permutation(train);losses=[]
  for start in range(0,len(order),16):
   ids=order[start:start+16].tolist();q=data['query'][ids].cuda().float();r=data['reference'][ids].cuda().float();qxy=data['query_xy'][ids].cuda();rxy=data['reference_xy'][ids].cuda();q,r,rxy=augment(q,r,rxy,rng);valid=(rxy>=0).all(2)&(rxy<=223).all(2);choices=[]
   for v in valid:
    idx=torch.where(v)[0];assert len(idx)>0;choices.append(idx[torch.randint(len(idx),(128,),device='cuda')])
   choose=torch.stack(choices)[:,:,None].expand(-1,-1,2);qxy=qxy.gather(1,choose);rxy=rxy.gather(1,choose);opt.zero_grad(set_to_none=True);feat=m(torch.cat([q,r]));a,b=feat.chunk(2);loss=correspondence_loss(a,b,qxy,rxy);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach()))
  metrics=evaluate(m,data,records,dev);score=metrics['near']['pck8'];rec={'epoch':epoch,'loss':float(np.mean(losses)),'development':metrics,'elapsed_seconds':time.perf_counter()-t0};hist.append(rec);dump(ROOT/'results/training-history.json',hist)
  if score>best:
   best=score;state=snapshot(m);changed=[k for k in state if k in before and state[k].is_floating_point() and not torch.equal(state[k],before[k])];torch.save({'state':state,'epoch':epoch,'development':metrics,'changed_tensors':changed,'seed':20261129},ROOT/'results/local.pt')
  print('Epoch',epoch,'loss',round(rec['loss'],4),'nearPCK8',round(score,4),'exactPCK8',round(metrics['exact']['pck8'],4),flush=True)
 dump(ROOT/'results/training-complete.json',{'epochs':24,'train_pairs':len(train),'dev_pairs':len(dev),'trainable_parameters':sum(p.numel() for p in m.parameters()),'seconds':time.perf_counter()-t0,'device':torch.cuda.get_device_name(),'checkpoint_sha256':sha(ROOT/'results/local.pt'),'selection':'highest development near-view PCK8','source_sha256':sha(Path(__file__))})
if __name__=='__main__':main()
