"""Train CAD identity matching on public TRAIN features; dev selection only."""
from regions import *
class Metric(torch.nn.Module):
 def __init__(self):
  super().__init__();self.q=torch.nn.Sequential(torch.nn.Linear(256,128),torch.nn.SiLU(),torch.nn.Linear(128,256));self.r=torch.nn.Sequential(torch.nn.Linear(256,128),torch.nn.SiLU(),torch.nn.Linear(128,256))
  for head in [self.q,self.r]:torch.nn.init.zeros_(head[-1].weight);torch.nn.init.zeros_(head[-1].bias)
 def query(self,x):return F.normalize(x+self.q(x),dim=1)
 def reference(self,x):return F.normalize(x+self.r(x),dim=1)
def main():
 setup(4321);out=ROOT/'target_metric';out.mkdir(exist_ok=True);assert not(out/'frozen.json').exists()
 rows=read(RESEARCH/'alignment_v24/source/real-records.json');source=read(RESEARCH/'alignment_v22/source/development-records.json');assert len(rows)==len(source) and all(a['sequence']==b['sequence'] and a['split']==b['split'] for a,b in zip(rows,source))
 pairs=torch.load(RESEARCH/'alignment_v22/cache/ranking-pairs.pt',weights_only=True);seqs=sorted({r['sequence'] for r in rows});labels=torch.tensor([seqs.index(r['sequence']) for r in rows]);m=Regions()
 with torch.inference_mode():
  query=torch.cat([m.ranker(x.cuda().float()).cpu() for x in pairs['query'].split(32)]);reference=[];ref_labels=[]
  for seq in seqs:
   reference.append(m.bank(seq,development_paths(seq)).cpu());ref_labels.extend([seqs.index(seq)]*len(reference[-1]))
  reference=torch.cat(reference);ref_labels=torch.tensor(ref_labels)
 train=torch.tensor([i for i,r in enumerate(rows) if r['split']=='train']);dev=torch.tensor([i for i,r in enumerate(rows) if r['split']=='dev']);train_objects=set(labels[train].tolist());dev_objects=set(labels[dev].tolist());assert not train_objects&dev_objects
 rt=torch.tensor([i for i,l in enumerate(ref_labels) if int(l) in train_objects]);rd=torch.tensor([i for i,l in enumerate(ref_labels) if int(l) in dev_objects]);write(out/'plan.json',dict(train_queries=len(train),dev_queries=len(dev),train_objects=len(train_objects),dev_objects=len(dev_objects),cad_views_per_object=72,epochs=40,seed=4321,objective='multi-positive CAD view contrastive matching; separate residual query/render heads',encoder_frozen=True,foreground_already_finetuned=True,test_images_read=False,ranker_sha256=sha(RESEARCH/'alignment_v22/results/ranker.pt'),source_sha256=sha(Path(__file__))))
 head=Metric().cuda();initial=snap(head);q=query.cuda();r=reference.cuda();y=labels.cuda();ry=ref_labels.cuda();optimizer=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=1e-4)
 @torch.inference_mode()
 def assess():
  head.eval();scores=head.query(q[dev])@head.reference(r[rd]).T;pred=ry[rd][scores.argmax(1)];return float((pred==y[dev]).float().mean())
 before=assess();best=before;chosen=0;torch.save(dict(state=snap(head),epoch=0),out/'model.pt');history=[];steps=0
 for epoch in range(1,41):
  head.train();losses=[]
  for ids in train[torch.randperm(len(train))].split(128):
   score=head.query(q[ids])@head.reference(r[rt]).T/.07;positive=y[ids,None]==ry[rt][None,:];loss=(torch.logsumexp(score,1)-torch.logsumexp(score.masked_fill(~positive,-1e4),1)).mean();optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2);optimizer.step();steps+=1;losses.append(float(loss.detach()))
  accuracy=assess();history.append(dict(epoch=epoch,loss=float(np.mean(losses)),dev_target_accuracy=accuracy))
  if accuracy>best:best=accuracy;chosen=epoch;torch.save(dict(state=snap(head),epoch=epoch),out/'model.pt')
  if epoch%5==0:print('CAD metric epoch',epoch,'dev target top1',round(accuracy,4),flush=True)
 write(out/'history.json',history);head.load_state_dict(torch.load(out/'model.pt',weights_only=True)['state']);write(out/'frozen.json',dict(before_dev=before,after_dev=best,selected_epoch=chosen,steps=steps,parameters=sum(p.numel() for p in head.parameters()),changed_tensors=sum(not torch.equal(initial[k],v.cpu()) for k,v in head.state_dict().items()),model_sha256=sha(out/'model.pt'),plan_sha256=sha(out/'plan.json'),source_sha256=sha(Path(__file__)),test_answers_read=False));print('CAD metric frozen',before,best,chosen)
if __name__=='__main__':main()
