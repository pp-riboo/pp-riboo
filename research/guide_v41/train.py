import time
from data import *
from baseline import Net as Base
from model import Net
assert torch.cuda.is_available() and not (OUT/'frozen.json').exists()
plan=read(OUT/'precommit.json');parent=ROOT/'research/guide_v40/results/model.pt';assert sha(parent)==plan['parent_sha256']
ck=torch.load(parent,weights_only=True);keys=ck['keys'];tr=torch.load(AREA/'cache/train.pt',weights_only=True);dv=torch.load(AREA/'cache/dev.pt',weights_only=True)
teacher=Base(len(keys)).cuda();teacher.load_state_dict(ck['state']);teacher.eval();tp=predict(teacher,tr);bp=predict(teacher,dv);baseline=metrics(dv['y'],bp)
oldkeys=torch.load(ROOT/'research/guide_v39/results/model.pt',weights_only=True)['keys'];shared=torch.tensor([i for i,c in enumerate(dv['context']) if keys[c] in oldkeys]);shared_base=metrics(dv['y'][shared],bp[shared])
initial={k:v.clone() for k,v in ck['state'].items()};hist=[];proof=[];start=time.monotonic();best=baseline['missing_recall']+.15*baseline['other_recall'];winner='v40_baseline';selected_epoch=0
# A zero residual produces the exact v40 starting model, so fallback is real.
m=Net(len(keys)).cuda();m.load_state_dict(ck['state'],strict=False);torch.save(dict(state={k:v.cpu().clone() for k,v in m.state_dict().items()},keys=keys,labels=LABELS),OUT/'model.pt');del m
for run,epochs in [('balanced_global',12),('local_joint',24)]:
 torch.manual_seed(4101);np.random.seed(4101);m=(Base(len(keys)) if run=='balanced_global' else Net(len(keys))).cuda();m.load_state_dict(ck['state'],strict=False)
 opt=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=.001);counts=torch.bincount(tr['y'],minlength=7).float();weights=1/counts[tr['y']].clamp_min(1);weights[(tr['y']==0)|(tr['y']==1)]*=3
 steps=0;run_start=time.monotonic()
 for epoch in range(1,epochs+1):
  m.train()
  for layer in m.modules():
   if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
  losses=[]
  for ix in torch.multinomial(weights,len(weights),replacement=True).split(48):
   y=tr['y'][ix].cuda();out,mask,_=m(image(tr['x'][ix],True),tr['context'][ix].cuda());target=tr['mask'][ix].cuda();pixel=torch.nn.functional.binary_cross_entropy_with_logits(mask,target,reduction='none');loss=torch.nn.functional.cross_entropy(out,y)+.18*((pixel*target).sum()/target.sum().clamp_min(1)+(pixel*(1-target)).mean())
   if run=='local_joint':
    binary=out[:,1]-torch.logsumexp(torch.cat([out[:,:1],out[:,2:]],1),1);loss+=.45*torch.nn.functional.binary_cross_entropy_with_logits(binary,(y==1).float())
    keep=(y==0)&(tp[ix].argmax(1).cuda()==0)
    if keep.any():loss+=.5*torch.nn.functional.kl_div(out[keep].log_softmax(1),tp[ix].cuda()[keep],reduction='batchmean')
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1;losses.append(float(loss.detach()))
  pred=predict(m,dv);met=metrics(dv['y'],pred);shared_metric=metrics(dv['y'][shared],pred[shared]);eligible=met['normal_fp']<=baseline['normal_fp'] and shared_metric['normal_fp']<=shared_base['normal_fp'] and met['macro']>=baseline['macro']-.02 and met['other_recall']>=baseline['other_recall']-.08;score=met['missing_recall']+.15*met['other_recall']
  hist.append(dict(run=run,epoch=epoch,loss=float(np.mean(losses)),development=met,eligible=eligible));write('history.json',hist)
  if eligible and score>best:
   best=score;winner=run;selected_epoch=epoch;state={k:v.cpu().clone() for k,v in m.state_dict().items()};torch.save(dict(state=state,keys=keys,labels=LABELS,architecture=run),OUT/'model.pt')
  print(run,epoch,'missing',round(met['missing_recall'],3),'normalFP',met['normal_fp'],'eligible',eligible,flush=True)
 proof.append(dict(run=run,epochs=epochs,optimizer_steps=steps,seconds=round(time.monotonic()-run_start,2),parameters=sum(p.numel() for p in m.parameters()),changed_parent_tensors=sum(v.is_floating_point() and not torch.equal(v.detach().cpu(),initial[k]) for k,v in m.state_dict().items() if k in initial)))
 del m
selected=torch.load(OUT/'model.pt',weights_only=True);cls=Base if winner=='balanced_global' else Net;m=cls(len(keys)).cuda();m.load_state_dict(selected['state']);final=metrics(dv['y'],predict(m,dv))
write('training-proof.json',dict(device=torch.cuda.get_device_name(),runs=proof,train_images=len(tr['y']),dev_images=len(dv['y']),parent='v40',parent_sha256=sha(parent),personal_data=False,external_training=False,seconds=round(time.monotonic()-start,2)))
write('frozen.json',dict(winner=winner,selected_epoch=selected_epoch,model_sha256=sha(OUT/'model.pt'),model_source_sha256=sha(AREA/'model.py'),baseline_source_sha256=sha(AREA/'baseline.py'),train_source_sha256=sha(Path(__file__)),data_source_sha256=sha(AREA/'data.py'),plan_sha256=sha(OUT/'precommit.json'),development=final,baseline_development=baseline,decision='argmax; no tuned test threshold',automatic_approval=False,app_applied=False))
print('FROZEN',winner,selected_epoch,json.dumps(final),flush=True)
