from pipeline26 import *
from region23 import labels_for
import time

def selection():
 rows=read(V22/'source/development-records.json');groups={}
 for r in rows:groups.setdefault(r['sequence'],[]).append(r)
 selected=[]
 for seq,items in sorted(groups.items()):selected.extend(sorted(items,key=lambda r:hashlib.sha256(('proposal23/'+r['path']).encode()).hexdigest())[:4])
 return selected

def main():
 setup();assert read(V24/'results/replay-audit.json')['passed'];assert not(ROOT/'cache/region-data.pt').exists();selected=selection();old=read(V23/'source/selected.json');assert {r['path'] for r in old}<={r['path'] for r in selected};assert [r['path'] for r in selected if r['split']=='dev']==[r['path'] for r in old if r['split']=='dev'];dump(ROOT/'source/selected.json',selected);p=Pipeline26(False,False);bank=[];records=[];start=time.perf_counter()
 for i,r in enumerate(selected):
  outpath=ROOT/'cache'/('region-'+hashlib.sha256(r['path'].encode()).hexdigest()[:20]+'.pt')
  if outpath.exists():entry=torch.load(outpath,weights_only=True)
  else:
   photo=rgb(R/r['path']);p.reference_bank=p.reference(r['sequence'],R/r['mesh'],refs_for(r['sequence']));masks,fg,nold=p.proposals24(R/r['path'],photo);features,crops,scores=region_features(p,photo,masks,fg);gt=np.array(Image.open(R/r['mask']).convert('L').resize((256,256),Image.Resampling.NEAREST))>0;entry={'features':features,'labels':labels_for(masks,gt),'old_scores':torch.tensor(scores),'old_count':nold,'masks':torch.tensor(masks)};torch.save(entry,outpath)
  first=sum(len(x['features']) for x in bank);bank.append({k:entry[k] for k in ['features','labels','old_scores']});records.append({'path':r['path'],'sequence':r['sequence'],'split':r['split'],'start':first,'count':len(entry['features']),'old_count':entry['old_count'],'cache':outpath.relative_to(ROOT).as_posix(),'sha256':sha(R/r['path'])})
  if i%10==0:print('Expanded region data',i+1,'/',len(selected),flush=True)
 torch.save({k:torch.cat([b[k] for b in bank]) for k in bank[0]},ROOT/'cache/region-data.pt');dump(ROOT/'source/region-records.json',records);dump(ROOT/'results/region-preparation.json',{'train_photos':sum(r['split']=='train' for r in selected),'dev_photos':sum(r['split']=='dev' for r in selected),'proposals':sum(r['count'] for r in records),'seconds':time.perf_counter()-start,'extra_train_photos_relative_v23':200,'extra_train_photos_relative_v24':0,'new_downloads':0,'labels':'Normal-object foreground only; not assembly-error labels.'})
if __name__=='__main__':main()
