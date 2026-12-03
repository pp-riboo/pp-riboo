"""Train only the candidate scorer; select using public development groups."""
from spatial import *
import time
BASE=OUT;OUT=BASE/"scene_balanced";OUT.mkdir(exist_ok=True)

def group_metrics(scores,quality,groups,manifest,gate):
 by={}
 for i,g in enumerate(groups):
  if scores[i]>=gate and (g not in by or scores[i]>by[g][0]):by[g]=(scores[i],quality[i])
 real=[];mixed=[];absent=[];correct=[];available=[]
 for g,r in enumerate(manifest):
  if r['role']!='dev':continue
  val=by.get(g);pred=0 if val is None else val[1]
  if r['present']:
   (real if r['kind']=='real' else mixed).append(pred);correct.append(pred>=.5)
  else:absent.append(val is not None)
 return dict(real_iou=float(np.mean(real)),mixed_iou=float(np.mean(mixed)),absent_acceptance=float(np.mean(absent)),target_detection_rate=float(np.mean(correct)))

def main():
 setup(4402);assert not(OUT/'frozen.json').exists();assert not(OUT/'scorer.pt').exists();d=torch.load(BASE/'candidates.pt',weights_only=True);manifest=read(BASE/'candidate-manifest.json')['groups'];x=d['features'].cuda().float();y=d['quality'].cuda();tr=d['train'];dv=d['dev'];head=Scorer(x.shape[2]).cuda();mean=x[tr].mean((0,1));std=x[tr].std((0,1)).clamp(min=.05);head.mean.copy_(mean);head.std.copy_(std);initial=snap(head);opt=torch.optim.AdamW(head.parameters(),lr=5e-4,weight_decay=1e-3);gids=d['groups'][dv].tolist();qy=d['quality'][dv].tolist();best=-1e9;history=[];start=time.monotonic();steps=0
 # Continuous overlap rewards complete support rather than any overlapping fragment.
 positive=(y[tr]>=.5).float().mean();pw=float((1-positive)/positive.clamp(min=.05));pw=min(pw,8.)
 @torch.inference_mode()
 def assess():
  head.eval();scores=torch.cat([head(x[b]).sigmoid().cpu() for b in dv.split(256)]).tolist();grid=[]
  for gate in read(BASE/'protocol.json')['gate_grid']:
   m=group_metrics(scores,qy,gids,manifest,gate);m.update(gate=gate,eligible=m['real_iou']>=.70 and m['absent_acceptance']<=110/216);m['selection_score']=.5*(m['real_iou']+m['mixed_iou'])-.2*m['absent_acceptance'];grid.append(m)
  eligible=[r for r in grid if r['eligible']];return max(eligible or grid,key=lambda r:r['selection_score']),grid
 before,grid=assess();write(OUT/'before-development.json',dict(chosen=before,grid=grid));write(OUT/'training-start.json',dict(epochs=40,parameters=sum(p.numel() for p in head.parameters()),encoder_frozen=True,optimizer='AdamW lr=0.0003 weight_decay=0.001',positive_weight=pw,source_sha256=sha(Path(__file__)),cache_sha256=sha(BASE/'candidates.pt'),test_read=False))
 kinds=[manifest[int(g)]['kind'] for g in d['groups']];counts={k:sum(kinds[i]==k for i in tr.tolist()) for k in set(kinds)};weights=torch.tensor([len(tr)/max(1,counts[kinds[i]])/len(counts) for i in range(len(kinds))],device='cuda');groupids=d['groups'].cuda();write(OUT/'recipe.json',dict(equal_weight_per_group_kind=True,within_scene_pairwise_margin=.5,gate_and_epoch_constraint='real IoU>=.70 and combined absent acceptance<=110/216 from identical v43 dev requests',test_read=False))
 for epoch in range(1,41):
  head.train();losses=[]
  for ids in tr[torch.randperm(len(tr))].split(128):
   logits=head(x[ids]);target=(y[ids]>=.5).float();loss=(F.binary_cross_entropy_with_logits(logits,target,pos_weight=logits.new_tensor(pw),reduction='none')*weights[ids]).mean()+.5*F.smooth_l1_loss(logits.sigmoid(),y[ids]);same=groupids[ids,None]==groupids[ids][None,:];pairs=same & (target[:,None]>target[None,:]);ranking=F.relu(.5-logits[:,None]+logits[None,:]);loss=loss+(ranking[pairs].mean() if pairs.any() else 0.);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2);opt.step();steps+=1;losses.append(float(loss.detach()))
  chosen,grid=assess();history.append(dict(epoch=epoch,loss=float(np.mean(losses)),development=chosen));write(OUT/'history.json',history)
  score=chosen['selection_score']+(1 if chosen['eligible'] else 0)
  if score>best:
   best=score;torch.save(dict(state=snap(head),epoch=epoch,dimension=x.shape[2]),OUT/'scorer.pt');write(OUT/'development.json',dict(chosen=chosen,grid=grid,epoch=epoch))
  if epoch%5==0:print('scorer',epoch,'dev',chosen,flush=True)
 ck=torch.load(OUT/'scorer.pt',weights_only=True);head.load_state_dict(ck['state']);dev=read(OUT/'development.json');sources=[BASE/'spatial.py',BASE/'prepare.py',BASE/'train_scene.py'];parents=read(BASE/'lineage.json')
 write(OUT/'training.json',dict(epochs=40,steps=steps,selected_epoch=ck['epoch'],parameters=sum(p.numel() for p in head.parameters()),changed_tensors=sum(not torch.equal(initial[k],v.cpu()) for k,v in head.state_dict().items()),seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),train_candidates=len(tr),dev_candidates=len(dv),test_read=False))
 write(OUT/'frozen.json',dict(scorer_sha256=sha(OUT/'scorer.pt'),policy=dev['chosen'],sources={p.name:sha(p) for p in sources},parents=parents['parents'],protocol_sha256=sha(BASE/'protocol.json'),development_sha256=sha(OUT/'development.json'),test_answers_read=False,app_applied=False));print('FROZEN',dev['chosen'],flush=True)
if __name__=='__main__':main()
