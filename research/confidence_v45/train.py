"""Train confidence without rank loss, class weighting, or evaluation answers."""
from confidence import *
import time

def measurements(rows,scores,gate):
 accepted=np.array([r['feature_index']>=0 for r in rows])&(scores>=gate);quality=np.array([r['quality'] for r in rows]);present=np.array([r['present'] for r in rows]);real=np.array([r['kind']=='real' for r in rows]);shifted=np.array([r['kind']=='shifted_composite' for r in rows]);wrong=accepted&(quality<.5)
 return dict(count=len(rows),accepted=int(accepted.sum()),correct=int((accepted&(quality>=.5)).sum()),wrong=int(wrong.sum()),absent_count=int((~present).sum()),absent_accepted=int((accepted&~present).sum()),real_iou=float((quality*accepted)[real].mean()),present_iou=float((quality*accepted)[present].mean()),shifted_iou=float((quality*accepted)[present&shifted].mean()),correct_top_rejected=int(((quality>=.5)&~accepted).sum()))

def main():
 setup(4502);assert not(HERE/'frozen.json').exists();protocol=read(HERE/'protocol.json');manifest=read(HERE/'manifest.json');rows=manifest['rows'];d=torch.load(HERE/'data.pt',weights_only=True);x=d['features'].cuda().float();train=[r for r in rows if r['role']=='train' and r['feature_index']>=0];dev=[r for r in rows if r['role']=='dev' and r['feature_index']>=0];all_dev=[r for r in rows if r['role']=='dev'];ti=torch.tensor([r['feature_index'] for r in train],device='cuda');di=torch.tensor([r['feature_index'] for r in dev],device='cuda');y=torch.zeros(len(x),device='cuda')
 for r in train+dev:y[r['feature_index']]=float(r['quality']>=.5)
 mean=x[ti].mean(0);std=x[ti].std(0).clamp(min=.05);outputs=[];records=[]
 baseline=measurements(all_dev,np.array([r['base_score'] for r in all_dev]),.2);write(HERE/'baseline-development.json',baseline)
 for seed in protocol['model_seeds']:
  setup(seed);m=Confidence(x.shape[1]).cuda();m.mean.copy_(mean);m.std.copy_(std);initial=snap(m);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.001);best=float('inf');history=[];steps=0;start=time.monotonic();path=HERE/f'model-{seed}.pt'
  for epoch in range(1,protocol['epochs']+1):
   m.train();losses=[]
   for idx in ti[torch.randperm(len(ti),device='cuda')].split(128):
    loss=F.binary_cross_entropy_with_logits(m(x[idx]),y[idx]);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();steps+=1;losses.append(float(loss.detach()))
   m.eval()
   with torch.inference_mode():z=m(x[di]);bce=float(F.binary_cross_entropy_with_logits(z,y[di]));brier=float((z.sigmoid()-y[di]).square().mean())
   history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),dev_bce=bce,dev_brier=brier))
   if bce<best:best=bce;torch.save(dict(state=snap(m),dimension=x.shape[1],epoch=epoch),path)
   if epoch%20==0:print('confidence train',seed,epoch,'dev BCE',round(bce,4),flush=True)
  ck=torch.load(path,weights_only=True);m.load_state_dict(ck['state']);m.eval()
  with torch.inference_mode():p=m(x[di]).sigmoid().cpu().numpy()
  score_by={r['feature_index']:p[i] for i,r in enumerate(dev)};outputs.append(np.array([score_by.get(r['feature_index'],0.) for r in all_dev]));write(HERE/f'history-{seed}.json',history);records.append(dict(seed=seed,path=path.name,sha256=sha(path),selected_epoch=ck['epoch'],epochs=protocol['epochs'],steps=steps,parameters=sum(p.numel() for p in m.parameters()),changed_tensors=sum(not torch.equal(initial[k],v.cpu()) for k,v in m.state_dict().items()),seconds=time.monotonic()-start))
 probs=np.mean(outputs,axis=0);grid=[]
 for gate in protocol['gate_grid']:
  stats=measurements(all_dev,probs,gate);stats.update(gate=gate,eligible=stats['absent_accepted']<=baseline['absent_accepted'] and stats['wrong']<=baseline['wrong'] and stats['real_iou']>=baseline['real_iou']-.03);grid.append(stats)
 eligible=[r for r in grid if r['eligible']]
 # If constraints fail, keep the result as a failed research candidate, never relax using test answers.
 winner=max(eligible or grid,key=lambda r:r['present_iou']);labels=np.array([r['quality']>=.5 for r in all_dev]);base_scores=np.array([r['base_score'] for r in all_dev]);report=dict(chosen=winner,baseline=baseline,grid=grid,constraints_satisfied=bool(eligible),baseline_brier=float(np.mean((base_scores-labels)**2)),ensemble_brier=float(np.mean((probs-labels)**2)),ensemble_seed_std_mean=float(np.std(outputs,axis=0).mean()),dev_rows=[dict(r,confidence=float(s)) for r,s in zip(all_dev,probs)])
 write(HERE/'development.json',report);write(HERE/'training.json',dict(models=records,gpu=torch.cuda.get_device_name(),train_scenes=len(train),dev_scenes=len(dev),empty_train_scenes=sum(r['role']=='train' and r['feature_index']<0 for r in rows),frozen_backbone=True,ranking_changed=False,test_read=False))
 write(HERE/'frozen.json',dict(models=records,policy=winner,constraints_satisfied=bool(eligible),parents_sha256=sha(HERE/'parents.json'),v44_selected_sha256=sha(OUT/'selected.json'),sources={p.name:sha(p) for p in [HERE/'confidence.py',HERE/'prepare.py',Path(__file__)]},directions_sha256=sha(HERE/'reference-directions.json'),development_sha256=sha(HERE/'development.json'),protocol_sha256=sha(HERE/'protocol.json'),eval_selection_sha256=sha(HERE/'evaluation-selection.json'),test_images_read=False,app_applied=False));print('FROZEN',json.dumps(dict(policy=winner,baseline=baseline,constraints_satisfied=bool(eligible),brier=[report['baseline_brier'],report['ensemble_brier']])),flush=True)
if __name__=='__main__':main()
