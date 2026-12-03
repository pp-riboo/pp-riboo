from data import *
from baseline import Net
ck=torch.load(ROOT/'research/guide_v40/results/model.pt',weights_only=True);keys=ck['keys'];records=read(ROOT/'research/guide_v40/records.json')['records'];area=ROOT/'research/guide_v40'
cache=AREA/'cache';cache.mkdir(exist_ok=True)
for split in ['train','dev']:
 d=load(split,records,area,keys);torch.save(d,cache/(split+'.pt'));print(split,len(d['y']),flush=True)
d=torch.load(cache/'dev.pt',weights_only=True);m=Net(len(keys)).cuda();m.load_state_dict(ck['state']);p=predict(m,d);report={'v40_all_development':metrics(d['y'],p),'missing_by_visible_area':{}}
for label,lo,hi in [('small',.001,.01),('medium',.01,.05),('large',.05,2)]:
 ix=torch.where((d['y']==1)&(d['sizes']>=lo)&(d['sizes']<hi))[0];pred=p[ix].argmax(1);report['missing_by_visible_area'][label]=dict(total=len(ix),missing=int((pred==1).sum()),normal=int((pred==0).sum()),position=int((pred==2).sum()),orientation=int((pred==3).sum()))
old=torch.load(ROOT/'research/guide_v39/results/model.pt',weights_only=True);ix=torch.tensor([i for i,c in enumerate(d['context']) if keys[c] in old['keys']]);shared=subset(d,ix);report['v40_shared_development']=metrics(shared['y'],p[ix]);shared['context']=torch.tensor([old['keys'].index(keys[c]) for c in shared['context']]);m=Net(len(old['keys'])).cuda();m.load_state_dict(old['state']);report['v39_shared_development']=metrics(shared['y'],predict(m,shared));write('cause-analysis.json',report)
write('precommit.json',dict(parent_sha256=sha(ROOT/'research/guide_v40/results/model.pt'),records_sha256=sha(area/'records.json'),train_dev_only=True,selection='Max missing recall + .15 other recall, subject to normal FP <= v40 dev and macro >= v40-.02; otherwise retain baseline',runs=['balanced_global_12epochs','local_joint_24epochs'],test='Fresh seed 4103 render views after freeze; no test thresholds'))
print(json.dumps(report))
