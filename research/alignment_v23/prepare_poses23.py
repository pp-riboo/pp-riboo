from pipeline23 import *
from metrics22 import assess_pose

def main():
 setup();assert not(ROOT/'cache/pose-data.pt').exists();allrows=read(ROOT/'source/selected.json');seen=set();rows=[]
 for r in allrows:
  if r['split']=='dev' or r['sequence'] not in seen:rows.append(r)
  seen.add(r['sequence'])
 p=Pipeline23(False);data=[];records=[];old={str((V20/r['path']).resolve()):r for r in read(V21/'results/development-predictions.json')}
 for i,r in enumerate(rows):
  target=ROOT/'cache'/('poses-'+hashlib.sha256(r['path'].encode()).hexdigest()[:20]+'.pt')
  if target.exists():entry=torch.load(target,weights_only=True)
  else:
   raw=p.predict23(R/r['path'],r['sequence'],R/r['mesh'],refs_for(r['sequence']),old.get(str((R/r['path']).resolve())));m=p.reference_bank['mesh'];errors=[]
   for c in raw['candidates']:errors.append(assess_pose(pose_output(raw['baseline'],c),r,m)['object_error_px224'])
   pf=raw.pop('pose_features');masks=raw.pop('masks');entry={'features':pf,'error':torch.tensor(errors),'raw':raw,'masks':torch.tensor(masks)};torch.save(entry,target)
  start=sum(len(v['features']) for v in data);data.append({k:entry[k] for k in ['features','error']});records.append({'path':r['path'],'sequence':r['sequence'],'split':r['split'],'start':start,'count':len(entry['features']),'cache':target.relative_to(ROOT).as_posix()});print('Actual fitted pose data',i+1,'/',len(rows),flush=True)
 torch.save({k:torch.cat([x[k] for x in data]) for k in data[0]},ROOT/'cache/pose-data.pt');dump(ROOT/'source/pose-records.json',records)
if __name__=='__main__':main()
