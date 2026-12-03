"""Public part-ID photo/render auxiliary learning with assembly replay and distillation."""
from common47 import *
import time

def main():
 setup(4701);assert not(HERE/'frozen.json').exists();records=samples('train')+samples('dev');assert records;data=load_images(records);part_ids=[identity(r) for r in records];roles=[r['split'] for r in records];domains=[r['domain'] for r in records];families=sorted({identity(r) for r in records if r['split']=='train'});photo={k:[i for i,r in enumerate(records) if r['split']=='train' and r['domain']=='photo' and identity(r)==k] for k in families};render={k:[i for i,r in enumerate(records) if r['split']=='train' and r['domain']=='render' and identity(r)==k] for k in families};assert min(len(v) for v in photo.values())>=2 and min(len(v) for v in render.values())>=2
 assert {r['domain'] for r in records}=={'photo','render'};assert not {identity(r) for r in records if r['split']=='train'}&{identity(r) for r in records if r['split']=='dev'}
 assembly=torch.load(RESEARCH/'vision_v46/data.pt',weights_only=True);model=cnn46.load_model();teacher=cnn46.load_model();initial=snap(model)
 for name,p in model.named_parameters():p.requires_grad_(name.startswith(('backbone.encoder.layer4','backbone.spatial','backbone.projector')))
 with torch.inference_mode():tq=embeddings(teacher,assembly['query'],'query');tr=embeddings(teacher,assembly['near'],'reference')
 del teacher
 baseline_part=part_assess(model,data,part_ids,roles,domains,'dev');baseline_assembly=assembly_assess(model,assembly);write(HERE/'baseline-development.json',dict(parts=baseline_part,assembly=baseline_assembly));backbone=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.encoder')];heads=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.encoder')];optimizer=torch.optim.AdamW([dict(params=backbone,lr=1e-6),dict(params=heads,lr=3e-6)],weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda');rng=np.random.default_rng(4701);history=[];best=None;steps=0;start=time.monotonic()
 protocol=dict(seed=4701,epochs=10,train_family_count=len(families),train_new_photos=sum(r['split']=='train' and r['domain']=='photo' for r in records),train_new_renders=sum(r['split']=='train' and r['domain']=='render' for r in records),parent_sha256=sha(RESEARCH/'vision_v46/model.pt'),data_manifest_sha256=sha(DATA/'manifest.json'),objective='assembly symmetric multipositive +0.25 part identity symmetric multipositive +2 assembly role-correct distillation; separate label spaces',trainable_prefixes=['backbone.encoder.layer4','backbone.spatial','backbone.projector'],learning_rates=[1e-6,3e-6],metric_heads_frozen=True,BN_frozen=True,selection='part dev macro accuracy with assembly dev top1>=parent-.02; save actually trained candidate even if no eligible improvement, do not apply',test_pixels_read=False,app_applied=False);write(HERE/'protocol.json',protocol)
 for epoch in range(1,11):
  model.train()
  for layer in model.modules():
   if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
  losses=[]
  for ids in assembly['train'][torch.randperm(len(assembly['train']))].split(16):
   chosen=rng.choice(families,size=min(8,len(families)),replace=False);qi=[];ri=[];labs=[]
   for j,label in enumerate(chosen):qi.extend(rng.choice(photo[label],2,replace=False).tolist());ri.extend(rng.choice(render[label],2,replace=False).tolist());labs.extend([j,j])
   q=assembly['query'][ids].cuda().float();r=assembly['near'][ids].cuda().float();pq=data[qi].cuda().float();pr=data[ri].cuda().float();pq=(pq*torch.empty(len(pq),3,1,1,device='cuda').uniform_(.9,1.1)).clamp(0,255)
   # Match real-photo resolution to small public render crops without inventing pose labels.
   if rng.random()<.5:
    side=int(rng.choice([48,64,96,128]));pq=F.interpolate(F.interpolate(pq,(side,side),mode='bilinear',align_corners=False),(224,224),mode='bilinear',align_corners=False)
   a_labels=assembly['labels'][ids];apos=(a_labels[:,None]==a_labels[None,:]).cuda();p_labels=torch.tensor(labs,device='cuda');ppos=p_labels[:,None]==p_labels[None,:];optimizer.zero_grad(set_to_none=True)
   with torch.amp.autocast('cuda',dtype=torch.float16):
    qe=model(q,'query').float();re=model(r,'reference').float();pqe=model(pq,'query').float();pre=model(pr,'reference').float();a_loss=contrastive(qe@re.T/.07,apos);p_loss=contrastive(pqe@pre.T/.07,ppos);distill=(1-(qe*tq[ids].cuda()).sum(1)).mean()+(1-(re*tr[ids].cuda()).sum(1)).mean();loss=a_loss+.25*p_loss+2*distill
   scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update();steps+=1;losses.append(float(loss.detach()))
  pm=part_assess(model,data,part_ids,roles,domains,'dev');am=assembly_assess(model,assembly);eligible=am['target_top1']>=baseline_assembly['target_top1']-.02;key=(int(eligible),pm['macro_accuracy'],am['target_top1']);history.append(dict(epoch=epoch,loss=float(np.mean(losses)),parts=pm,assembly=am,eligible=eligible));write(HERE/'history.json',history)
  if best is None or key>best:best=key;torch.save(dict(state=snap(model),epoch=epoch,parts=pm,assembly=am,eligible=eligible),HERE/'model.pt')
  print('new public-data CNN',epoch,'part macro',round(pm['macro_accuracy'],4),'assembly',round(am['target_top1'],4),'eligible',eligible,flush=True)
 ck=torch.load(HERE/'model.pt',weights_only=True);model.load_state_dict(ck['state']);changed=[k for k,v in model.state_dict().items() if not torch.equal(initial[k],v.cpu())];write(HERE/'training.json',dict(epochs=10,steps=steps,selected_epoch=ck['epoch'],parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),changed_tensors=changed,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),development_parts=ck['parts'],development_assembly=ck['assembly'],eligible=ck['eligible'],part_dev_improved=ck['parts']['macro_accuracy']>baseline_part['macro_accuracy'],test_pixels_read=False,app_applied=False))
 write(HERE/'frozen.json',dict(model_sha256=sha(HERE/'model.pt'),parent_sha256=sha(RESEARCH/'vision_v46/model.pt'),manifest_sha256=sha(DATA/'manifest.json'),protocol_sha256=sha(HERE/'protocol.json'),sources={p.name:sha(p) for p in [HERE/'common47.py',Path(__file__)]},test_pixels_read=False,app_applied=False));print('V47 FROZEN',flush=True)
if __name__=='__main__':main()
