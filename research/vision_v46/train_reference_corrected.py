"""Development-only revision after aggressive objectives caused forgetting."""
from model import *
import importlib.util
spec=importlib.util.spec_from_file_location('vision46_training',V46/'train.py');training=importlib.util.module_from_spec(spec);spec.loader.exec_module(training);assess=training.assess;contrastive=training.contrastive
import time

def main():
 setup(4612);assert (V46/'attempt_a/archive.json').exists();assert not(V46/'corrected-training.json').exists();d=torch.load(V46/'data.pt',weights_only=True);model=MatchingCNN().initialize().cuda();initial=snap(model);tr=d['train'];labels=d['labels'];baseline=read(V46/'baseline-development.json')
 for n,p in model.named_parameters():p.requires_grad_(n.startswith(('backbone.encoder.layer3','backbone.encoder.layer4','backbone.spatial','backbone.projector')))
 with torch.inference_mode():
  model.eval();teacher_q=embeddings(model,d['query'],'query');teacher_r=embeddings(model,d['near'],'reference')
 torch.save(dict(query=teacher_q,reference=teacher_r),V46/'corrected-teacher-features.pt');backbone=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.encoder')];heads=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.encoder')];opt=torch.optim.AdamW([dict(params=backbone,lr=1e-6),dict(params=heads,lr=5e-6)],weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda');history=[];best=(-1.,-1.);steps=0;start=time.monotonic()
 protocol=dict(teacher_query_role='query',teacher_reference_role='reference',corrects_attempt_b=True,epochs=10,seed=4612,train_queries=len(tr),dev_queries=len(d['dev']),source='native-aspect public MobileBrick train/dev',objective='paired near-CAD symmetric contrastive + 2x cosine embedding distillation from unchanged parent on same images; frozen metric heads, no marker clamp, no forced far-view positive, mild photo brightness/noise',selection='best actually trained epoch by dev top1 then AUROC; parent recommendation kept separate',learning_rates=[1e-6,5e-6],test_read=False,attempt_a_sha256=sha(V46/'attempt_a/archive.json'));write(V46/'corrected-protocol.json',protocol);print('CONSERVATIVE CNN START',baseline,flush=True)
 for epoch in range(1,11):
  model.train()
  for layer in model.modules():
   if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
  losses=[]
  for ids in tr[torch.randperm(len(tr))].split(32):
   q=d['query'][ids].cuda().float();q=(q*torch.empty(len(ids),3,1,1,device='cuda').uniform_(.9,1.1)+torch.randn_like(q)).clamp(0,255);r=d['near'][ids].cuda().float();positive=(labels[ids,None]==labels[ids][None,:]).cuda();opt.zero_grad(set_to_none=True)
   with torch.amp.autocast('cuda',dtype=torch.float16):
    qe=model(q,'query').float();re=model(r,'reference').float();matching=contrastive(qe@re.T/.07,positive);distillation=(1-(qe*teacher_q[ids].cuda()).sum(1)).mean()+(1-(re*teacher_r[ids].cuda()).sum(1)).mean();loss=matching+2*distillation
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(opt);scaler.update();steps+=1;losses.append(float(loss.detach()))
  metric=assess(model,d);history.append(dict(epoch=epoch,loss=float(np.mean(losses)),**metric));write(V46/'corrected-history.json',history);key=(metric['target_top1'],metric['wrong_cad_auroc'])
  if key>best:best=key;torch.save(dict(state=snap(model),epoch=epoch,development=metric),V46/'model.pt')
  print('conservative CNN',epoch,metric,flush=True)
 torch.save(dict(state=snap(model),epoch=10,development=metric),V46/'corrected-last-trained.pt');ck=torch.load(V46/'model.pt',weights_only=True);model.load_state_dict(ck['state']);changed=[k for k,v in model.state_dict().items() if not torch.equal(initial[k],v.cpu())];improved=ck['development']['target_top1']>baseline['target_top1'];report=dict(epochs=10,steps=steps,selected_epoch=ck['epoch'],selected_is_trained=True,improved_dev_top1=improved,selected_development=ck['development'],baseline_development=baseline,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),changed_tensors=changed,changed_backbone_tensors=sum(k.startswith('backbone.encoder') for k in changed),seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),test_read=False);write(V46/'corrected-training.json',report)
 write(V46/'frozen.json',dict(model_sha256=sha(V46/'model.pt'),last_trained_sha256=sha(V46/'corrected-last-trained.pt'),protocol_sha256=sha(V46/'corrected-protocol.json'),data_manifest_sha256=sha(V46/'data-manifest.json'),sources={p.name:sha(p) for p in [V46/'model.py',V46/'prepare.py',V46/'train.py',Path(__file__)]},selected_epoch=ck['epoch'],selected_is_trained=True,development=ck['development'],baseline_development=baseline,recommendation='finetuned_research_candidate' if improved else 'keep_parent',test_read=False,app_applied=False));print('CONSERVATIVE FROZEN',report,flush=True)
if __name__=='__main__':main()
