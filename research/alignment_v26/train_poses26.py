from pipeline26 import *
from region23 import QualityHead
import time
@torch.inference_mode()
def assess(m,data,rows):
 m.eval();sc=m(data['features'].cuda()).sigmoid()[:,0].cpu().numpy();choices=[];raws=[torch.load(ROOT/r['cache'],weights_only=True)['raw'] for r in rows]
 dev_ids=[i for r in rows for i in range(r['start'],r['start']+r['count'])];bad_scores=sc[np.array(dev_ids)[data['error'][dev_ids].numpy()>10]];wrong_pool_max=[]
 for r in rows:
  sl=slice(r['start'],r['start']+r['count']);bad=data['error'][sl].numpy()>10
  if bad.any():wrong_pool_max.append(float(sc[sl][bad].max()))
 # Counterfactual no-correct-candidate pools: development only, not real defect scenes.
 floor=float(np.quantile(wrong_pool_max,.95)) if wrong_pool_max else 0.
 for threshold in sorted(set([floor]+[float(x) for x in np.linspace(.05,.95,19) if x>=floor])):
  good=bad=ambiguous=accepted=0
  for r,raw in zip(rows,raws):
   sl=slice(r['start'],r['start']+r['count']);scores=sc[sl];errors=data['error'][sl];valid=[i for i,c in enumerate(raw['candidates']) if scores[i]>=threshold and c['frame_fraction']>=.75 and c['positive_fraction']>=.99]
   if valid:
    k=max(valid,key=lambda i:(scores[i],raw['candidates'][i]['rank_score']));err=float(errors[k]);accepted+=1;good+=err<=5;bad+=err>10;ambiguous+=5<err<=10
  choices.append({'threshold':float(threshold),'min_frame':.75,'good5':good,'bad10':bad,'ambiguous':ambiguous,'accepted':accepted,'count':len(rows),'utility':good-4*bad-ambiguous,'wrong_pool_max_score95':floor,'wrong_only_pool_accept_rate':float(np.mean(np.array(wrong_pool_max)>=threshold)) if wrong_pool_max else 0.,'wrong_only_pools':len(wrong_pool_max),'bad_candidate_accept_rate':float(np.mean(bad_scores>=threshold)) if len(bad_scores) else 0.,'development_bad_candidates':len(bad_scores)})
 return max(choices,key=lambda d:(d['utility'],d['good5'],-d['bad10'],d['threshold'])),choices
def main():
 assert read(V24/'results/replay-audit.json')['passed']
 producers=read(ROOT/'results/pose-input-producers.json');assert producers['region_checkpoint_sha256']==sha(ROOT/'results/region.pt');assert producers['geometry_sha256']==sha(ROOT/'geometry26.py');assert producers['surface_sha256']==sha(R/'geometry_core/surface.py');assert producers['pipeline_sha256']==sha(ROOT/'pipeline26.py')
 assert producers['feature_sampling_sha256']==sha(ROOT/'features26.py')
 assert producers['local_checkpoint_sha256']==sha(ROOT/'results/local.pt');assert producers['render_sha256']==sha(ROOT/'render26.py')
 setup();assert not(ROOT/'results/pose.pt').exists();data=torch.load(ROOT/'cache/pose-data.pt',weights_only=True);rows=read(ROOT/'source/pose-records.json');tr=[r for r in rows if r['split']=='train'];dv=[r for r in rows if r['split']=='dev'];ids=torch.tensor([i for r in tr for i in range(r['start'],r['start']+r['count'])]);x=data['features'][ids].cuda();y=((10-data['error'][ids])/5).clamp(0,1).cuda()[:,None];balance=torch.cat([torch.full((r['count'],),1/max(1,r['count'])) for r in tr]).cuda();balance/=balance.mean();m=QualityHead(data['features'].shape[1],1).cuda();m.load_state_dict(torch.load(V23/'results/pose.pt',weights_only=True)['state']);initial=snapshot(m);opt=torch.optim.AdamW(m.parameters(),lr=5e-4,weight_decay=.01);best=(-1e9,);history=[];t0=time.perf_counter()
 assert len(tr)==100 and len(dv)==80 and not ({r['sequence'] for r in tr}&{r['sequence'] for r in dv})
 assert torch.isfinite(data['features']).all() and torch.isfinite(data['error']).all() and (data['error']>=0).all()
 before,choices=assess(m,data,dv);dump(ROOT/'results/pose-before.json',{'policy':before,'candidates':choices,'scope':'Inherited v23 head on new v26 candidate features; development only'})
 for epoch in range(1,61):
  m.train();losses=[]
  for ii in torch.randperm(len(x),device='cuda').split(128):
   batch=x[ii].clone();drop=torch.rand(len(ii),device='cuda')<.3;batch[drop,12:21]=0;pred=m(batch);weights=torch.where(y[ii]>.5,1.,2.);loss=(F.binary_cross_entropy_with_logits(pred,y[ii],reduction='none')*weights*balance[ii,None]).mean();opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
  if epoch%5==0 or epoch==1:
   policy,choices=assess(m,data,dv);history.append({'epoch':epoch,'loss':float(np.mean(losses)),**policy});dump(ROOT/'results/pose-history.json',history);key=(policy['utility'],policy['good5'],-policy['bad10'])
   if key>best:
    best=key;state=snapshot(m);torch.save({'state':state,'dimension':data['features'].shape[1],'epoch':epoch,'policy':policy,'changed_tensors':[k for k in state if not torch.equal(state[k],initial[k])]},ROOT/'results/pose.pt');dump(ROOT/'results/development-policy.json',{'selected':policy,'candidates':choices})
   print('Whole support calibration',epoch,policy,flush=True)
 dump(ROOT/'results/pose-training.json',{'epochs':60,'seconds':time.perf_counter()-t0,'gpu':torch.cuda.get_device_name(),'parameters':sum(p.numel() for p in m.parameters()),'train_photos':len(tr),'dev_photos':len(dv),'train_photos_with_candidates':sum(r['count']>0 for r in tr),'dev_photos_with_candidates':sum(r['count']>0 for r in dv),'train_candidates':len(x),'train_good5':int((y>=1).sum()),'train_bad10':int((y<=0).sum()),'backbones_frozen':True,'checkpoint_sha256':sha(ROOT/'results/pose.pt'),'training_source_sha256':sha(Path(__file__)),'input_producers':producers,'initial_checkpoint_sha256':sha(V23/'results/pose.pt'),'test_used':False})
if __name__=='__main__':main()
