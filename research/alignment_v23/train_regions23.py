from region23 import *
import time
@torch.inference_mode()
def assess(m,data,records):
 m.eval();out=[]
 for r in records:
  sl=slice(r['start'],r['start']+r['count']);score=ranking(m(data['features'][sl].cuda()));k=int(score.argmax());old=int(data['old_scores'][sl].argmax());y=data['labels'][sl];out.append({'path':r['path'],'selected_iou':float(y[k,2]),'v22_rank_iou':float(y[old,2]),'baseline_iou':float(y[0,2]),'oracle_iou':float(y[:,2].max()),'selected':k,'v22_selected':old})
 return {'selected_iou':float(np.mean([r['selected_iou'] for r in out])),'v22_rank_iou':float(np.mean([r['v22_rank_iou'] for r in out])),'baseline_iou':float(np.mean([r['baseline_iou'] for r in out])),'iou_half':sum(r['selected_iou']>=.5 for r in out),'photos':len(out)},out
def main():
 assert read(ROOT/'results/data-audit.json')['passed']
 setup();assert not(ROOT/'results/region.pt').exists();data=torch.load(ROOT/'cache/region-data.pt',weights_only=True);records=read(ROOT/'source/region-records.json');tr=[r for r in records if r['split']=='train'];dv=[r for r in records if r['split']=='dev'];assert not({r['sequence'] for r in tr}&{r['sequence'] for r in dv});m=QualityHead(data['features'].shape[1]).cuda();initial=snapshot(m);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01);best=-1;hist=[];t0=time.perf_counter()
 for epoch in range(1,41):
  m.train();losses=[]
  for j in np.random.permutation(len(tr)):
   r=tr[j];sl=slice(r['start'],r['start']+r['count']);x=data['features'][sl].cuda();y=data['labels'][sl].cuda();logit=m(x);reg=F.binary_cross_entropy_with_logits(logit,y);scores=ranking(logit);weights=F.softmax(y[:,2]/.1,dim=0);rank=-(weights*F.log_softmax(scores/.15,dim=0)).sum();loss=reg+.5*rank;opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
  metric,rows=assess(m,data,dv);hist.append({'epoch':epoch,'loss':float(np.mean(losses)),**metric});dump(ROOT/'results/region-history.json',hist)
  if metric['selected_iou']>best:
   best=metric['selected_iou'];state=snapshot(m);torch.save({'state':state,'dimension':data['features'].shape[1],'epoch':epoch,'development':metric,'changed_tensors':[k for k in state if not torch.equal(state[k],initial[k])]},ROOT/'results/region.pt');dump(ROOT/'results/region-development.json',rows)
  if epoch%5==0:print('Region quality epoch',epoch,metric,flush=True)
 dump(ROOT/'results/region-training.json',{'epochs':40,'seconds':time.perf_counter()-t0,'gpu':torch.cuda.get_device_name(),'parameters':sum(p.numel() for p in m.parameters()),'backbones_frozen':True,'objective':'Actual proposal coverage/purity/IoU plus per-photo ranking','checkpoint_sha256':sha(ROOT/'results/region.pt'),'training_source_sha256':sha(Path(__file__))})
if __name__=='__main__':main()
