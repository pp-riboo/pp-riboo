"""Only public train/dev RGB/masks and canonical render banks enter the cache."""
from common import *
def main():
 setup();assert not (ROOT/'protocol.json').exists()
 rows=read(RESEARCH/'alignment_v24/source/real-records.json');data=torch.load(RESEARCH/'alignment_v24/cache/real-data.pt',weights_only=True)
 assert {r['split'] for r in rows}=={'train','dev'}
 sequence=sorted({r['sequence'] for r in rows});roles={};refs=[];records=[];man=read(RESEARCH/'alignment_v20/source/templates-development.json')['records']
 for seq in sequence:
  roles[seq]=next(r['split'] for r in rows if r['sequence']==seq);assert all(r['split']==roles[seq] for r in rows if r['sequence']==seq)
  tt=man[seq]['templates'];selected=[tt[i] for i in [24,72,168,216]];views=[]
  for t in selected:
   p=(RESEARCH/'alignment_v20'/t['path']).resolve();assert p.is_relative_to(PROJECT)
   views.append(tensor(Image.open(p).convert('RGB').resize((128,128))))
  refs.append(torch.stack(views));records.append(dict(sequence=seq,split=roles[seq],render_paths=[str((RESEARCH/'alignment_v20'/t['path']).resolve().relative_to(RESEARCH)).replace('\\','/') for t in selected]))
 hashes={};pixels={}
 for r in rows:
  p=(RESEARCH/r['path']).resolve();assert p.is_relative_to(PROJECT);assert 'pixie' not in p.as_posix().lower();h=sha(p)
  assert h not in hashes or hashes[h]==r['split'];hashes[h]=r['split']
 y=torch.tensor([sequence.index(r['sequence']) for r in rows]);train=torch.tensor([i for i,r in enumerate(rows) if r['split']=='train']);dev=torch.tensor([i for i,r in enumerate(rows) if r['split']=='dev'])
 torch.save(dict(images=data['images'],masks=data['masks'],backgrounds=data['backgrounds'],references=torch.stack(refs),labels=y,train=train,dev=dev),ROOT/'data.pt')
 write(ROOT/'data-manifest.json',dict(real_train=len(train),real_dev=len(dev),train_objects=sum(v=='train' for v in roles.values()),dev_objects=sum(v=='dev' for v in roles.values()),source_records_sha256=sha(RESEARCH/'alignment_v24/source/real-records.json'),source_cache_sha256=sha(RESEARCH/'alignment_v24/cache/real-data.pt'),records=records,train_dev_object_overlap=False,train_dev_file_overlap=False,domains=['public_real_rgb','canonical_cad_renders','synthetic_composites'],new_real_photos_downloaded=0))
 protocol=dict(version=43,goal='CAD-conditioned target-only segmentation before unchanged MegaPose RGB',parent_detector='alignment_v24/results/detector.pt',epochs=20,seed=4301,lr_backbone=2e-5,lr_heads=1e-4,
  training='3429 public MobileBrick train frames; real scenes and random composites with distractor bricks, generated marker-like patterns, object-free backgrounds and absent targets; no PIXIE training',
  development='480 real dev frames and 240 fixed composites/absent cases from dev objects; keep original split',
  selection='mean of real+composite target IoU minus 0.25 absent predicted area; eligibility real IoU no more than 0.04 below initial; choose epoch on dev only',
  mask_threshold_grid=[.3,.5,.7],bbox='largest connected component after 3x3 close, >=8 pixels; 5 percent padding; empty means abstain, never full-frame',
  pose='same v42 MegaPose RGB, 1 hypothesis, 5 iterations, calibrated RGB 640px, canonical CAD only',
  evaluation='v42 diagnostic 16 frames plus 16 previously unacquired frames from same PIXIE models/scenarios; not independent objects or source',
  prohibition='No evaluation image, pose, mask or assembly label in gradients/epoch/threshold selection. No product-specific thresholds.',
  app='No change to Unity runtime, AR, APK, server approval policy; research candidate only')
 write(ROOT/'protocol.json',protocol)
 # Lock future evaluation frame identities without opening images/answers.
 tree=read(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json');acquired=read(RESEARCH/'external_v18/source/pixie-acquisition.json')['records'];known={r['source'] for r in acquired}
 old=read(RESEARCH/'resources_v42/pose-protocol.json')['cases'];fresh=[]
 for c in old:
  folder=c['source'].removeprefix('public/pixie/').rsplit('/',1)[0]+'/'
  candidates=[r for r in tree['tree'] if r['type']=='blob' and r['path'].startswith(folder) and r['path'].lower().endswith('.jpg') and r['path'] not in known]
  assert candidates;f=min(candidates,key=lambda r:hashlib.sha256(('v43:'+r['path']).encode()).hexdigest());fresh.append(dict(id=c['id']+'-fresh',model=c['model'],category=c['category'],path=f['path'],blob_sha=f['sha'],size=f['size']))
 write(ROOT/'evaluation-selection.json',dict(commit=tree['sha'],old_cases=old,fresh_cases=fresh,images_opened=False,answers_opened=False))
 preserve=[PROJECT/'unity/Builds/guide-v40/yaneodo-dev.apk',PROJECT/'unity/Assets/Yaneodo/Runtime/PhotoOverlay38.cs',PROJECT/'unity/Assets/Yaneodo/Runtime/ArGuideController.cs',PROJECT/'unity/Assets/Yaneodo/Runtime/LegoCorrectionModel.cs']
 write(ROOT/'preserve.json',{p.relative_to(PROJECT).as_posix():sha(p) for p in preserve});print('Prepared',len(train),len(dev),'objects',len(sequence),'fresh evaluation identities',len(fresh))
if __name__=='__main__':main()
