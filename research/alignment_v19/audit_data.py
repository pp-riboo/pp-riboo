"""Source/file separation audit; no need to open held-out mask/pose contents."""
from utils19 import *
from collections import Counter
def main():
 source=read(ROOT/'source/acquisition.json');selection=read(ROOT/'source/selection.json');groups={s:{k for k,v in selection['sequences'].items() if v==s} for s in ['train','dev','external']};assert all(not groups[a]&groups[b] for a,b in [('train','dev'),('train','external'),('dev','external')]);counts=Counter();imagehashes={s:set() for s in groups};seen={};exactduplicates=[]
 for item in source['records']:
  p=ROOT/item['path'];assert sha(p)==item['sha256']
  if '/image/' not in item['name']:continue
  counts[item['split']]+=1;imagehashes[item['split']].add(item['sha256']);seen.setdefault(item['sha256'],[]).append(item['path'])
 assert all(not imagehashes[a]&imagehashes[b] for a,b in [('train','dev'),('train','external'),('dev','external')])
 # v18 acquisition and older recorded examples only; no unrelated project paths.
 previous=set();scanned=[]
 def visit(value):
  if isinstance(value,dict):
   for key,v in value.items():
    if 'sha256' in key and isinstance(v,str):previous.add(v)
    elif isinstance(v,(dict,list)):visit(v)
  elif isinstance(value,list):
   for v in value:visit(v)
 for folder in R.iterdir():
  if not folder.is_dir() or folder==ROOT:continue
  paths=set(folder.glob('*records.json'))|set(folder.glob('*acquisition.json'))|set(folder.glob('source/*acquisition.json'))|set(folder.glob('prepared/*records.json'))|set(folder.glob('results/manifest.json'))
  for p in paths:
   try:visit(read(p));scanned.append(p.relative_to(R).as_posix())
   except (UnicodeError,json.JSONDecodeError):pass
 overlap={s:len(h&previous) for s,h in imagehashes.items()};assert not any(overlap.values())
 report={'source':'MobileBrick official March2023 ZIP','sequences':{s:len(g) for s,g in groups.items()},'photos':dict(counts),'selected_files':len(source['records']),'selected_bytes':source['bytes'],'cross_split_exact_photo_duplicates':0,'sequence_overlap':0,'prior_manifest_exact_photo_overlap':overlap,'prior_hashes_compared':len(previous),'prior_manifests_scanned':scanned,'same_source_limitation':'Training/development/test are from the same MobileBrick collection. Test is object/sequence-disjoint, not independent institution/camera source for v19. It is a new source relative to v18 training.','prior_exposure_limitation':'No claim about undocumented use or foundation pretraining.','synthetic_training_templates':40*288,'template_note':'Normal renders of training geometry only; not real error data.','test_gt_mask_pose_opened_for_audit':False,'user_data_used':False,'external_uploads':False};dump(ROOT/'results/data-audit.json',report);print('Data separation audit passed',report['sequences'],report['photos'],flush=True)
if __name__=='__main__':main()
