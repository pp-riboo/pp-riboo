from pipeline24 import *
from metrics22 import assess_pose,summary

def main():
 setup();assert not(ROOT/'results/development-policy.json').exists();rows=[r for r in read(ROOT/'source/selected.json') if r['split']=='dev'];p=Pipeline24();old={str((V20/r['path']).resolve()):r for r in read(V21/'results/development-predictions.json')};records=[];raws=[];all_errors=[]
 for i,r in enumerate(rows):
  target=ROOT/'cache'/('devpose-'+hashlib.sha256(r['path'].encode()).hexdigest()[:20]+'.pt')
  if target.exists():entry=torch.load(target,weights_only=True)
  else:
   raw=p.predict24(R/r['path'],r['sequence'],R/r['mesh'],refs_for(r['sequence']),old.get(str((R/r['path']).resolve())));errors=[assess_pose(pose_output(raw['baseline'],c),r,p.reference_bank['mesh'])['object_error_px224'] for c in raw['candidates']];raw.pop('pose_features');masks=raw.pop('masks');entry={'raw':raw,'masks':torch.tensor(masks),'errors':errors};torch.save(entry,target)
  raws.append(entry['raw']);all_errors.append(entry['errors']);records.append({'path':r['path'],'sequence':r['sequence'],'cache':target.relative_to(ROOT).as_posix()});print('Development pose',i+1,'/',len(rows),flush=True)
 maxima=[max(c['support_score'] for c,e in zip(raw['candidates'],errors) if e>10) for raw,errors in zip(raws,all_errors) if any(e>10 for e in errors)];floor=float(np.quantile(maxima,.95)) if maxima else 0.;choices=[]
 for threshold in sorted(set([floor]+[float(x) for x in np.linspace(.05,.95,19) if x>=floor])):
  for margin in [0.,.01,.03,.05]:
   policy={'threshold':threshold,'min_frame':.75,'ambiguity_margin':margin};good=bad=ambiguous=accepted=0
   for raw,errors in zip(raws,all_errors):
    result=decide24(raw,policy)
    if result['registration']['accepted']:
     i=next(i for i,c in enumerate(raw['candidates']) if c==result['registration']);error=errors[i];good+=error<=5;bad+=error>10;ambiguous+=5<error<=10;accepted+=1
   choices.append({**policy,'good5':good,'bad10':bad,'ambiguous':ambiguous,'accepted':accepted,'count':len(rows),'utility':good-4*bad-ambiguous,'wrong_pool_score95':floor})
 selected=max(choices,key=lambda d:(d['utility'],d['good5'],-d['bad10'],-d['ambiguity_margin'],d['threshold']));dump(ROOT/'source/development-pose-records.json',records);dump(ROOT/'results/development-policy.json',{'selected':selected,'choices':choices,'selection_data':'80 development images only','no_external_labels':True});print('Selected development-only policy',selected,flush=True)
if __name__=='__main__':main()
