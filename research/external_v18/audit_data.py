"""Content-level separation and prior-exposure audit, no personal directories."""
import sys,json,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import ROOT,R,read,dump,sha,Image,ImageOps

def main():
 rows=read(ROOT/'records.json');previous=set();scanned=[]
 def visit(v):
  if isinstance(v,dict):
   for k,z in v.items():
    if 'sha256' in k and isinstance(z,str):previous.add(z)
    elif isinstance(z,(dict,list)):visit(z)
  elif isinstance(v,list):
   for z in v:visit(z)
 for folder in R.iterdir():
  if not folder.is_dir() or folder==ROOT:continue
  paths=set(folder.glob('*records.json'))|set(folder.glob('prepared/*records.json'))|set(folder.glob('*acquisition.json'))|set(folder.glob('results/manifest.json'))|set(folder.glob('results/*predictions.json'))|set(folder.glob('*manifest.json'))
  for p in paths:
   try:visit(read(p));scanned.append(p.relative_to(R).as_posix())
   except (UnicodeError,json.JSONDecodeError):pass
 hashes={};pixels={};counts=collections.Counter();overlap=[]
 for row in rows:
  path=ROOT/row['path'];assert sha(path)==row['sha256'];counts[(row['split'],row['domain'],row['label'])]+=1;hashes.setdefault(row['sha256'],set()).add(row['split'])
  with Image.open(path) as im:
   im=ImageOps.exif_transpose(im).convert('RGB');h=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
  pixels.setdefault(h,set()).add(row['split'])
  if row['sha256'] in previous and row['domain'] in ['LAD-real','PIXIE-real']:overlap.append(row['path'])
 assert all(len(s)==1 for s in hashes.values());assert all(len(s)==1 for s in pixels.values());assert not overlap
 dump(ROOT/'results/data-audit.json',{'counts':[{'split':k[0],'domain':k[1],'label':k[2],'count':v} for k,v in sorted(counts.items())],'cross_split_byte_duplicates':0,'cross_split_full_pixel_duplicates':0,'old_manifest_exact_photo_overlap':overlap,'prior_manifests_scanned':scanned,'prior_hashes_compared':len(previous),'old_manifest_scan_limitation':'Hashes present in recorded project manifests only; cannot prove absent undocumented use or absence from ImageNet pretraining. LAD and PIXIE are distinct newly acquired sources.','camera_dev_warning':'LAD angle split can share physical assembly and capture context; only PIXIE is external-source test.','external_frame_dependence':'240 frames are correlated within48scenarios/4models; not240independentassemblytrials.','label_scope':'LAD correct/incorrect and PIXIE assembly mistakes; not guaranteed missing-only; no pixel defect ground truth in this experiment.','mad_used':False,'user_files_used':False,'external_uploads':False});print('Data audit passed',dict(counts),'prior hashes',len(previous),flush=True)
if __name__=='__main__':main()
