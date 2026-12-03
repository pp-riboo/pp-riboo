"""Actual CNN gradients on public train only; paired and multi-view contrastive loss."""
from model import *
import time

def augment(images):
 x=images.float().clone()
 for k in range(len(x)):x[k]=torch.rot90(x[k],int(torch.randint(4,())),(-2,-1))
 x=(x/255).clamp(min=1e-4).pow(torch.empty(len(x),1,1,1,device=x.device).uniform_(.75,1.35))*255;x=x*torch.empty(len(x),3,1,1,device=x.device).uniform_(.8,1.2)
 if torch.rand(())<.5:x=F.avg_pool2d(x,3,stride=1,padding=1)
 return (x+torch.randn_like(x)*1.5).clamp(0,255)

def contrastive(scores,positive):
 return .5*((torch.logsumexp(scores,1)-torch.logsumexp(scores.masked_fill(~positive,-1e4),1)).mean()+(torch.logsumexp(scores,0)-torch.logsumexp(scores.masked_fill(~positive,-1e4),0)).mean())

def marker_negatives(count,device):
 # Procedural, never taken from evaluation photos or their marker dictionary.
 pattern=torch.randint(2,(count,1,7,7),device=device).float()*230;pattern[:,:,0]=0;pattern[:,:,-1]=0;pattern[:,:,:,0]=0;pattern[:,:,:,-1]=0
 x=F.interpolate(pattern,(224,224),mode='nearest').repeat(1,3,1,1)
 x=x*torch.empty(count,3,1,1,device=device).uniform_(.7,1.)+torch.empty(count,3,1,1,device=device).uniform_(0,20)
 return x.clamp(0,255)

@torch.inference_mode()
def assess(model,d):
 model.eval();ids=d['dev'];ql=embeddings(model,d['query'][ids]);objects=sorted(set(d['labels'][ids].tolist()));gallery=[];ref_labels=[]
 for label in objects:
  refs=d['references'][label];refs=torch.cat([torch.rot90(refs,k,(-2,-1)) for k in range(4)]);gallery.append(embeddings(model,refs,'reference'));ref_labels.extend([label]*len(refs))
 gallery=torch.cat(gallery);ref_labels=torch.tensor(ref_labels);sim=ql@gallery.T;scores=torch.stack([sim[:,ref_labels==label].max(1).values for label in objects],1);truth=d['labels'][ids];pred=torch.tensor(objects)[scores.argmax(1)];correct=pred==truth;positive=torch.stack([scores[i,objects.index(int(label))] for i,label in enumerate(truth)]);negative=torch.stack([scores[i,torch.tensor(objects)!=label].max() for i,label in enumerate(truth)]);auc=((positive[:,None]>negative[None,:]).float().mean());return dict(target_top1=float(correct.float().mean()),count=len(ids),wrong_cad_auroc=float(auc),positive_cosine_mean=float(positive.mean()),hardest_wrong_cosine_mean=float(negative.mean()),positive_minus_wrong=float((positive-negative).mean()))

def main():
 setup(4602);assert not(V46/'frozen.json').exists();assert not(V46/'training-start.json').exists();d=torch.load(V46/'data.pt',weights_only=True);model=MatchingCNN().initialize().cuda();initial=snap(model)
 for n,p in model.named_parameters():p.requires_grad_(n.startswith(('backbone.encoder.layer3','backbone.encoder.layer4','backbone.spatial','backbone.projector','metric.')))
 backbone=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.encoder')];heads=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.encoder')];optimizer=torch.optim.AdamW([dict(params=backbone,lr=1e-5),dict(params=heads,lr=5e-5)],weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda');tr=d['train'];labels=d['labels'];baseline=assess(model,d);write(V46/'baseline-development.json',baseline)
 protocol=dict(epochs=10,seed=4602,train_photos=len(tr),dev_photos=len(d['dev']),native_crop_margin=1.2,roll_augmentation=[0,90,180,270],gallery_views_per_object=288,objective='symmetric multi-positive photo-to-paired-and-random-CAD contrastive plus bidirectional local-set identity contrastive; no same-cell alignment assumption',procedural_negatives_per_step=8,negative_cosine_margin=.2,negative_loss_weight=.1,trainable_prefixes=['encoder.layer3','encoder.layer4','spatial','projector','metric'],fixed_batch_norm=True,learning_rates=[1e-5,5e-5],selection='highest dev target top1; tie-break dev wrong-CAD AUROC; no test input',parents={'ranker':sha(RESEARCH/'alignment_v22/results/ranker.pt'),'metric':sha(ROOT/'target_metric/model.pt')},test_read=False);write(V46/'protocol.json',protocol);write(V46/'training-start.json',dict(gpu=torch.cuda.get_device_name(),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),all_parameters=sum(p.numel() for p in model.parameters()),baseline=baseline,source_sha256=sha(Path(__file__))));print('CNN START',baseline,flush=True)
 best=(baseline['target_top1'],baseline['wrong_cad_auroc']);torch.save(dict(state=initial,epoch=0,development=baseline),V46/'model.pt');history=[];steps=0;start=time.monotonic()
 for epoch in range(1,11):
  model.train()
  for layer in model.modules():
   if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
  losses=[]
  for ids in tr[torch.randperm(len(tr))].split(24):
   lab=labels[ids];q=augment(d['query'][ids].cuda());paired=d['near'][ids].cuda().float();random=d['references'][lab,torch.randint(72,(len(ids),))].cuda().float()
   for k in range(len(random)):random[k]=torch.rot90(random[k],int(torch.randint(4,())),(-2,-1))
   reference=torch.cat([paired,random]);reference_labels=torch.cat([lab,lab]);positive=(lab[:,None]==reference_labels[None]).cuda();optimizer.zero_grad(set_to_none=True)
   with torch.amp.autocast('cuda',dtype=torch.float16):
    qe,qt=model.encode(q,'query',True);re,rt=model.encode(reference,'reference',True);global_loss=contrastive(qe.float()@re.float().T/.07,positive)
    local=torch.einsum('iqc,jrc->ijqr',qt.float(),rt.float());support=.5*(local.max(3).values.mean(2)+local.max(2).values.mean(2));local_loss=contrastive(support/.1,positive);neg=model(marker_negatives(8,'cuda'),'query');negative_loss=F.softplus(((neg.float()@re.float().T).max(1).values-.2)/.1).mean();loss=global_loss+.2*local_loss+.1*negative_loss
   scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(optimizer);scaler.update();steps+=1;losses.append(float(loss.detach()))
  metric=assess(model,d);history.append(dict(epoch=epoch,loss=float(np.mean(losses)),**metric));write(V46/'history.json',history);key=(metric['target_top1'],metric['wrong_cad_auroc'])
  if key>best:best=key;torch.save(dict(state=snap(model),epoch=epoch,development=metric),V46/'model.pt')
  print('CNN epoch',epoch,metric,flush=True)
 torch.save(dict(state=snap(model),epoch=10,development=metric),V46/'last-trained.pt');ck=torch.load(V46/'model.pt',weights_only=True);model.load_state_dict(ck['state']);changed=[k for k,v in model.state_dict().items() if not torch.equal(initial[k],v.cpu())];write(V46/'training.json',dict(epochs=10,steps=steps,selected_epoch=ck['epoch'],selected_development=ck['development'],before_development=baseline,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),changed_tensors=changed,changed_backbone_tensors=sum(k.startswith('backbone.encoder') for k in changed),last_trained_saved=True,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),test_read=False));write(V46/'frozen.json',dict(model_sha256=sha(V46/'model.pt'),last_trained_sha256=sha(V46/'last-trained.pt'),protocol_sha256=sha(V46/'protocol.json'),data_manifest_sha256=sha(V46/'data-manifest.json'),sources={p.name:sha(p) for p in [V46/'model.py',V46/'prepare.py',Path(__file__)]},selected_epoch=ck['epoch'],development=ck['development'],test_read=False,app_applied=False));print('CNN FROZEN',ck['epoch'],ck['development'],flush=True)
if __name__=='__main__':main()
