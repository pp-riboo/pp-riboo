from pipeline26 import *
from pipeline23 import pose_output
from metrics22 import assess_pose

def main():
 setup();assert not(ROOT/'cache/pose-data.pt').exists();allrows=read(ROOT/'source/selected.json');seen=set();rows=[]
 for r in allrows:
  if r['split']=='dev' or r['sequence'] not in seen:rows.append(r)
  seen.add(r['sequence'])
 producer={'feature_sampling_sha256':sha(ROOT/'features26.py'),'local_checkpoint_sha256':sha(ROOT/'results/local.pt'),'render_sha256':sha(ROOT/'render26.py'),'region_checkpoint_sha256':sha(ROOT/'results/region.pt'),'geometry_sha256':sha(ROOT/'geometry26.py'),'surface_sha256':sha(R/'geometry_core/surface.py'),'pipeline_sha256':sha(ROOT/'pipeline26.py')};dump(ROOT/'results/pose-input-producers.json',producer)
 p=Pipeline26(True,False);data=[];records=[]
 for i,r in enumerate(rows):
  target=ROOT/'cache'/('poses-'+hashlib.sha256(r['path'].encode()).hexdigest()[:20]+'.pt')
  if target.exists():
   entry=torch.load(target,weights_only=True);assert entry['producers']==producer
  else:
   raw=p.predict24(R/r['path'],r['sequence'],R/r['mesh'],refs_for(r['sequence']),None);m=p.reference_bank['mesh'];errors=[]
   for c in raw['candidates']:errors.append(assess_pose(pose_output(raw['baseline'],c),r,m)['object_error_px224'])
   pf=raw.pop('pose_features');masks=raw.pop('masks');entry={'features':pf,'error':torch.tensor(errors),'raw':raw,'masks':torch.tensor(masks),'producers':producer};torch.save(entry,target)
  start=sum(len(v['features']) for v in data);data.append({k:entry[k] for k in ['features','error']});records.append({'path':r['path'],'sequence':r['sequence'],'split':r['split'],'start':start,'count':len(entry['features']),'cache':target.relative_to(ROOT).as_posix()});print('Actual fitted pose data',i+1,'/',len(rows),flush=True)
 torch.save({k:torch.cat([x[k] for x in data]) for k in data[0]},ROOT/'cache/pose-data.pt');dump(ROOT/'source/pose-records.json',records)
if __name__=='__main__':main()
