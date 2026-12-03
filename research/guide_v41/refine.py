import time,math,shutil
from data import *
from baseline import Net as Base
from model import Net
assert not (OUT/'comparison.json').exists()
for name in ['frozen.json','model.pt']:
 shutil.copy2(OUT/name,OUT/('attempt-a-'+name))
write('refinement-plan.json',dict(reason='Training/development trials recovered missing but failed other-error constraint; no holdout examined',epochs=24,seed=4111,alphas=[.2,.4,.6,.8,1.],missing_bias=[-.5,0,.5],selection='Same normal-FP/shared-FP/macro/other constraints as attempt A',changes='Distill all correctly classified nonmissing cases; preserve v40 via validation-selected blend; save final and selected weights'))
ck=torch.load(ROOT/'research/guide_v40/results/model.pt',weights_only=True);keys=ck['keys'];tr=torch.load(AREA/'cache/train.pt',weights_only=True);dv=torch.load(AREA/'cache/dev.pt',weights_only=True)
teacher=Base(len(keys)).cuda();teacher.load_state_dict(ck['state']);tp=predict(teacher,tr);bp=predict(teacher,dv);base=metrics(dv['y'],bp);oldkeys=torch.load(ROOT/'research/guide_v39/results/model.pt',weights_only=True)['keys'];shared=torch.tensor([i for i,c in enumerate(dv['context']) if keys[c] in oldkeys]);bs=metrics(dv['y'][shared],bp[shared])
torch.manual_seed(4111);m=Net(len(keys)).cuda();m.load_state_dict(ck['state'],strict=False);opt=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=.001);counts=torch.bincount(tr['y'],minlength=7).float();w=1/counts[tr['y']].clamp_min(1);w[(tr['y']==0)|(tr['y']==1)]*=2
best=base['missing_recall']+.15*base['other_recall'];history=[];steps=0;start=time.monotonic();selected=False
for epoch in range(1,25):
 m.train()
 for layer in m.modules():
  if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
 for ix in torch.multinomial(w,len(w),replacement=True).split(48):
  y=tr['y'][ix].cuda();out,mask,_=m(image(tr['x'][ix],True),tr['context'][ix].cuda());target=tr['mask'][ix].cuda();px=torch.nn.functional.binary_cross_entropy_with_logits(mask,target,reduction='none');loss=torch.nn.functional.cross_entropy(out,y)+.18*((px*target).sum()/target.sum().clamp_min(1)+(px*(1-target)).mean());keep=(y!=1)&(tp[ix].argmax(1).cuda()==y)
  if keep.any():loss+=1.0*torch.nn.functional.kl_div(out[keep].log_softmax(1),tp[ix].cuda()[keep],reduction='batchmean')
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1
 pred=predict(m,dv);epoch_best=None
 for alpha in [.2,.4,.6,.8,1.]:
  for bias in [-.5,0,.5]:
   p=(1-alpha)*bp+alpha*pred;p[:,1]*=math.exp(bias);p/=p.sum(1,keepdim=True);met=metrics(dv['y'],p);sm=metrics(dv['y'][shared],p[shared]);ok=met['normal_fp']<=base['normal_fp'] and sm['normal_fp']<=bs['normal_fp'] and met['macro']>=base['macro']-.02 and met['other_recall']>=base['other_recall']-.08;score=met['missing_recall']+.15*met['other_recall']
   if ok and score>best:
    best=score;selected=True;epoch_best=dict(epoch=epoch,alpha=alpha,missing_bias=bias,development=met,shared=sm);torch.save(dict(state={k:v.cpu().clone() for k,v in m.state_dict().items()},keys=keys,labels=LABELS,architecture='blended_local',**epoch_best),OUT/'model.pt');write('selected-development.json',epoch_best)
 history.append(dict(epoch=epoch,raw=metrics(dv['y'],pred),selected=epoch_best));write('refinement-history.json',history);print('refine',epoch,'selected',epoch_best,flush=True)
torch.save(dict(state={k:v.cpu().clone() for k,v in m.state_dict().items()},keys=keys),OUT/'refinement-last.pt')
proof=read(OUT/'training-proof.json');proof['refinement']=dict(epochs=24,optimizer_steps=steps,parameters=sum(x.numel() for x in m.parameters()),seconds=round(time.monotonic()-start,2),changed_parent_tensors=sum(v.is_floating_point() and not torch.equal(v.detach().cpu(),ck['state'][k]) for k,v in m.state_dict().items() if k in ck['state']));write('training-proof.json',proof)
lock=read(OUT/'attempt-a-frozen.json');lock.update(model_sha256=sha(OUT/'model.pt'),refinement_source_sha256=sha(Path(__file__)),refinement_plan_sha256=sha(OUT/'refinement-plan.json'),refinement_selected=selected)
if selected:
 sel=read(OUT/'selected-development.json');lock.update(winner='blended_local',selected_epoch=sel['epoch'],development=sel['development'],alpha=sel['alpha'],missing_bias=sel['missing_bias'],decision='Development-selected blend and missing bias; frozen before fresh render evaluation')
write('frozen.json',lock);print('FROZEN',lock['winner'])
