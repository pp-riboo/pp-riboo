from verifier22 import *
import time
@torch.inference_mode()
def assess(m,data,ids,rows):
 m.eval();scores=[];losses=[]
 for start in range(0,len(ids),16):
  ii=ids[start:start+16];mask=data['mask'][ii,None].cuda().float();z=m(data['query'][ii].cuda().float(),data['reference'][ii].cuda().float(),mask);t=F.interpolate(data['target'][ii,None].cuda().float(),z.shape[-2:],mode='bilinear',align_corners=False);valid=F.interpolate(mask,z.shape[-2:],mode='nearest');losses.append(float((F.binary_cross_entropy_with_logits(z,t,reduction='none')*valid).sum()/valid.sum().clamp_min(1)));scores.extend(quality(z,mask).cpu().tolist())
 pos=np.array([rows[i]['target_fraction']>=.9 for i in ids]);neg=np.array([rows[i]['target_fraction']<=.1 for i in ids]);s=np.array(scores);threshold=float(np.quantile(s[neg],.95));return {'loss':float(np.mean(losses)),'positive_recall_at_dev_negative95':float(np.mean(s[pos]>threshold)),'threshold':threshold,'positive_count':int(pos.sum()),'negative_count':int(neg.sum())},scores
def main():
 setup();assert not(ROOT/'results/verifier.pt').exists();data=torch.load(ROOT/'cache/verifier-pairs.pt',weights_only=True);rows=read(ROOT/'source/verifier-records.json');tr=[i for i,r in enumerate(rows) if r['split']=='train'];dv=[i for i,r in enumerate(rows) if r['split']=='dev'];m=WholeVerifier(True).cuda();initial=snapshot(m);opt=torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':1e-5},{'params':m.head.parameters(),'lr':3e-4}],weight_decay=1e-4);hist=[];best=-1;t0=time.perf_counter()
 for epoch in range(1,17):
  train_mode(m);order=np.random.permutation(tr);losses=[]
  for start in range(0,len(order),16):
   ii=order[start:start+16].tolist();q=data['query'][ii].cuda().float();r=data['reference'][ii].cuda().float();mask=data['mask'][ii,None].cuda().float();q=(q*(.8+.4*torch.rand(len(ii),1,1,1,device='cuda'))).clamp(0,255);z=m(q,r,mask);target=F.interpolate(data['target'][ii,None].cuda().float(),z.shape[-2:],mode='bilinear',align_corners=False);valid=F.interpolate(mask,z.shape[-2:],mode='nearest');loss=(F.binary_cross_entropy_with_logits(z,target,reduction='none',pos_weight=z.new_tensor(2.))*valid).sum()/valid.sum().clamp_min(1);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step();losses.append(float(loss.detach()))
  metric,scores=assess(m,data,dv,rows);hist.append({'epoch':epoch,'train_loss':float(np.mean(losses)),**metric});dump(ROOT/'results/verifier-history.json',hist);key=metric['positive_recall_at_dev_negative95']-.01*metric['loss']
  if key>best:
   best=key;state=snapshot(m);changed=[k for k,v in state.items() if v.is_floating_point() and not torch.equal(v,initial[k])];torch.save({'state':state,'epoch':epoch,'development':metric,'changed_tensors':changed},ROOT/'results/verifier.pt');dump(ROOT/'results/verifier-development-scores.json',[{'row':i,'score':s} for i,s in zip(dv,scores)])
  print('Whole verifier epoch',epoch,metric,flush=True)
 dump(ROOT/'results/verifier-training.json',{'epochs':16,'train_pairs':len(tr),'dev_pairs':len(dv),'parameters':sum(p.numel() for p in m.parameters()),'seconds':time.perf_counter()-t0,'checkpoint_sha256':sha(ROOT/'results/verifier.pt'),'gpu':torch.cuda.get_device_name(),'source_sha256':sha(Path(__file__))})
if __name__=='__main__':main()
