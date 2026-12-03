"""Freeze metadata-only PIXIE evaluation selection before model/image access."""
from pathlib import Path
import hashlib,json,re,collections
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent
TREE=RESEARCH/'external_v18/source/PIXIE-dataset-tree.json'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
def strings(value):
 if isinstance(value,str):yield value
 elif isinstance(value,list):
  for child in value:yield from strings(child)
 elif isinstance(value,dict):
  for child in value.values():yield from strings(child)

def main():
 assert not (HERE/'selection-frozen.json').exists()
 tree=read(TREE);used=set();evidence=[]
 # Only top-level experiment metadata. Exclude the upstream full source tree,
 # answers, predictions' numerical contents and any dependency directories.
 folders=['external_v18','alignment_v19','alignment_v20','alignment_v21',
          'alignment_v22','alignment_v23','alignment_v24','alignment_v25',
          'resources_v42','region_v43','region_v44','confidence_v45',
          'vision_v46_eval','parts_v47_scene']
 pattern=re.compile(r'dataset/model[1-4]/data/[^/\s"\\]+/[^/\s"\\]+\.(?:JPG|jpg|png)')
 for folder in folders:
  for path in sorted((RESEARCH/folder).glob('*.json')):
   found=set()
   for value in strings(read(path)):
    found.update(pattern.findall(value.replace('\\','/')))
   if found:
    used.update(found);evidence.append(dict(path=path.relative_to(RESEARCH).as_posix(),sha256=sha(path),rgb_paths=len(found)))
 public=RESEARCH/'external_v18/public/pixie'
 local={p.relative_to(public).as_posix() for p in (public/'dataset').rglob('*') if p.is_file() and p.suffix.lower() in ['.jpg','.png'] and '/data/' in p.as_posix()}
 used.update(local)
 rows=[r for r in tree['tree'] if r.get('type')=='blob' and pattern.fullmatch(r['path'])]
 index={r['path']:r for r in rows};used_sha={index[p]['sha'] for p in used if p in index}
 categories=['color','clutter','assembly_mistake','assembly_mistake_with_clutter'];bins={}
 for model in ['model1','model2','model3','model4']:
  for category in categories:
   candidates=[]
   for row in rows:
    p=row['path'];parts=p.split('/');cat=re.sub(r'_?\d+$','',parts[3])
    if parts[1]==model and cat==category and p not in used and row['sha'] not in used_sha:
     candidates.append(row)
   assert candidates,(model,category)
   bins[(model,category)]=sorted(candidates,key=lambda r:hashlib.sha256(('v48-blind-'+r['path']).encode()).hexdigest())
 # Deterministic metadata-only salt search under the declared transfer cap.
 # It changes no image or accuracy selection criteria.
 selected=None;chosen_salt=None
 for salt in range(10000):
  selection=[min(candidates,key=lambda r:hashlib.sha256((f'v48-blind-{salt}:'+r['path']).encode()).hexdigest()) for candidates in bins.values()]
  if sum(r['size'] for r in selection)<=50_000_000:
   selected=selection;chosen_salt=salt;break
 if selected is None:
  print(json.dumps(dict(minimum_possible_bytes=sum(min(r['size'] for r in v) for v in bins.values()),available={f'{m}/{c}':len(v) for (m,c),v in bins.items()},minimum_by_bin={f'{m}/{c}':min(r['size'] for r in v) for (m,c),v in bins.items()})))
  raise RuntimeError('No metadata-only 16-frame set fits byte cap')
 cases=[]
 for (model,category),row in zip(bins,selected):
  cases.append(dict(id=f'{model}-{category}-v48fresh',model=model,category=category,path=row['path'],blob_sha=row['sha'],size=row['size']))
 report=dict(commit=tree['sha'],fresh_cases=cases,total_original_bytes=sum(r['size'] for r in selected),download_cap_bytes=50_000_000,selection='one image per model x category; SHA256 path ranking with first metadata-only salt fitting byte cap',salt=chosen_salt,available_after_exclusions={f'{m}/{c}':len(v) for (m,c),v in bins.items()},excluded_path_count=len(used),excluded_local_originals=len(local),prior_metadata=evidence,excluded_same_blob=True,images_read=False,answers_read=False,performance_used_for_selection=False,prior_metadata_only_source_path_strings_used=True,new_images=True,new_products=False,new_source=False,independent_capture_sessions_verified=False,test_only_source=True)
 write(HERE/'evaluation-selection.json',report)
 write(HERE/'selection-frozen.json',dict(selection_sha256=sha(HERE/'evaluation-selection.json'),script_sha256=sha(Path(__file__)),tree_sha256=sha(TREE),image_access_authorized_after_model_freeze_only=True))
 print(json.dumps({k:report[k] for k in ['total_original_bytes','salt','available_after_exclusions','excluded_path_count','excluded_local_originals']}))

if __name__=='__main__':main()
