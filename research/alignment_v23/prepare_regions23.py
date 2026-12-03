from utils23 import *
from pipeline22 import Pipeline22
from region23 import region_features,labels_for
import time

def selection():
 rows=read(V22/'source/development-records.json');groups={}
 for r in rows:groups.setdefault(r['sequence'],[]).append(r)
 selected=[]
 for seq,items in sorted(groups.items()):
  n=2 if items[0]['split']=='train' else 4
  selected.extend(sorted(items,key=lambda r:hashlib.sha256(('proposal23/'+r['path']).encode()).hexdigest())[:n])
 return selected

def main():
 setup();assert not(ROOT/'cache/region-data.pt').exists();selected=selection();dump(ROOT/'source/selected.json',selected);p=Pipeline22();bank=[];records=[];start=time.perf_counter()
 for i,r in enumerate(selected):
  outpath=ROOT/'cache'/('region-'+hashlib.sha256(r['path'].encode()).hexdigest()[:20]+'.pt')
  if outpath.exists():entry=torch.load(outpath,weights_only=True)
  else:
   photo=rgb(R/r['path']);p.reference_bank=p.reference(r['sequence'],R/r['mesh'],refs_for(r['sequence']));fg=p.base.old.detector(tensor(cv2.resize(photo,(320,320)))[None].cuda().float()).sigmoid()[0,0].detach().cpu().numpy();fg=cv2.resize(fg,(256,256));masks=p.proposals.generate(R/r['path'],photo,fg);features,crops,scores=region_features(p,photo,masks,fg);gt=np.array(Image.open(R/r['mask']).convert('L').resize((256,256),Image.Resampling.NEAREST))>0;entry={'features':features,'labels':labels_for(masks,gt),'old_scores':torch.tensor(scores),'masks':torch.tensor(masks),'foreground':torch.tensor(fg)};torch.save(entry,outpath)
  first=sum(len(x['features']) for x in bank);bank.append({k:entry[k] for k in ['features','labels','old_scores']});records.append({'path':r['path'],'sequence':r['sequence'],'split':r['split'],'start':first,'count':len(entry['features']),'cache':outpath.relative_to(ROOT).as_posix(),'sha256':sha(R/r['path'])});print('Actual candidate training data',i+1,'/',len(selected),flush=True)
 torch.save({k:torch.cat([b[k] for b in bank]) for k in bank[0]},ROOT/'cache/region-data.pt');dump(ROOT/'source/region-records.json',records);dump(ROOT/'results/preparation.json',{'photos':len(selected),'proposals':sum(r['count'] for r in records),'seconds':time.perf_counter()-start,'new_raw_downloads':0,'labels':'Observed public mask coverage/purity/IoU for actual inference candidates; no actual assembly-error labels.'})
if __name__=='__main__':main()
