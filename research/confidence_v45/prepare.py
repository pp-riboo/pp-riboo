"""New training/development scenes; no evaluation RGB or answers are opened."""
from confidence import *
from augment import batch

def perturb(image,mask,rng):
 image=image.copy();mask=mask.copy();corners=np.array([[0,0],[255,0],[255,255],[0,255]],np.float32);warped=corners+rng.uniform(-18,18,(4,2)).astype('float32');M=cv2.getPerspectiveTransform(corners,warped)
 image=cv2.warpPerspective(image,M,(256,256),borderValue=(210,210,210));mask=cv2.warpPerspective(mask,M,(256,256),flags=cv2.INTER_NEAREST)
 image=(image.astype('float32')/255)**rng.uniform(.65,1.55);image=image*rng.uniform(.75,1.25,(1,1,3))*255;image=np.clip(image,0,255).astype('uint8')
 if rng.random()<.7:
  n=int(rng.integers(80,225));image=cv2.resize(cv2.resize(image,(n,n)),(256,256))
 if rng.random()<.5:image=cv2.GaussianBlur(image,(5,5),rng.uniform(.3,1.3))
 return image,mask

def main():
 setup(4501);assert not(HERE/'data.pt').exists();assert not(HERE/'frozen.json').exists();d=torch.load(ROOT/'data.pt',weights_only=True);metadata=read(ROOT/'data-manifest.json')['records'];seqs=[r['sequence'] for r in metadata];m,_=load_selected();templates=read(RESEARCH/'alignment_v20/source/templates-development.json')['records'];rng=np.random.default_rng(4501)
 directions=[t['direction'] for t in templates[seqs[0]]['templates'] if t['roll_quarter_turns']==0];write(HERE/'reference-directions.json',directions);dirs=torch.tensor(directions,dtype=torch.float32).cuda()
 for seq in seqs:
  assert np.allclose(directions,[t['direction'] for t in templates[seq]['templates'] if t['roll_quarter_turns']==0]);m.bank(seq,[(RESEARCH/'alignment_v20'/t['path']).resolve() for t in templates[seq]['templates'] if t['roll_quarter_turns']==0])
  if len(m.reference_descriptors)%20==0:print('confidence reference banks',len(m.reference_descriptors),flush=True)
 write(HERE/'protocol.json',dict(version=45,scope='calibrate correctness of v44 top candidate, preserve ranking and foreground',train_real=3429,dev_real=480,new_train_composites=2400,old_dev_composites=240,new_dev_composites=240,train_dev_objects=[100,20],seed=4501,model_seeds=[4502,4503,4504],epochs=60,loss='unweighted BCE on whether top candidate IoU>=.5; no rank or class-weighted loss',selection='lowest dev BCE per seed; ensemble gate on dev maximizing accepted top-candidate IoU, with target-absent acceptance no higher than v44 and accepted wrong candidate count no higher than v44; real IoU>=v44-.03',gate_grid=[i/50 for i in range(51)],evaluation='v44 same 32 images plus 16 newly acquired frames of same PIXIE models; not independent objects',test_in_training=False,app_applied=False,private_photos=False))
 write(HERE/'preserve.json',read(OUT/'preserve.json'));write(HERE/'parents.json',dict(v44_selected_sha256=sha(OUT/'selected.json'),scorer_sha256=sha(OUT/'scene_balanced/scorer.pt'),source_hashes={str(p.relative_to(RESEARCH)):sha(p) for p in [OUT/'spatial.py',OUT/'selected_regions.py',ROOT/'regions.py',ROOT/'metric_regions.py',ROOT/'common.py']},data_sha256=sha(ROOT/'data.pt')))
 # New held-out frame IDs selected by hash before training. Do not open RGB/answers.
 tree=read(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json');known={r['source'].removeprefix('public/pixie/') for r in read(RESEARCH/'external_v18/source/pixie-acquisition.json')['records']};known.update(r['path'] for r in read(ROOT/'eval-acquisition.json')['rows']);cases=[]
 import re
 for c in read(ROOT/'evaluation-selection.json')['old_cases']:
  folder=c['source'].removeprefix('public/pixie/').rsplit('/',1)[0];prefix=folder.rsplit('/',1)[0]+'/';category=re.sub(r'[_\d]+$','',folder.rsplit('/',1)[1])
  candidates=[r for r in tree['tree'] if r['type']=='blob' and r['path'].startswith(prefix) and r['path'].lower().endswith('.jpg') and r['path'] not in known and re.sub(r'[_\d]+$','',r['path'].split('/')[-2])==category];assert candidates
  f=min(candidates,key=lambda r:hashlib.sha256(('v45:'+r['path']).encode()).hexdigest());cases.append(dict(id=c['id']+'-v45fresh',model=c['model'],category=c['category'],path=f['path'],blob_sha=f['sha'],size=f['size']));known.add(f['path'])
 write(HERE/'evaluation-selection.json',dict(commit=tree['sha'],fresh_cases=cases,new_objects=False,images_read=False,answers_read=False))
 refhash={hashlib.sha256(x.numpy().tobytes()).hexdigest():i for i,x in enumerate(d['references'])};rows=[];xs=[]
 def consume(images,masks,labels,role,kind,wrong=False):
  for start in range(0,len(images),16):
   probs=m.probabilities(images[start:start+16])
   for j,prob in enumerate(probs):
    k=start+j;image=images[k].permute(1,2,0).numpy();target=box_from_mask(masks[k,0].numpy(),pad=0);props=m.proposals(image,prob,.5);label=int(labels[k]);quality=[]
    def save(target_label,truth,case_kind):
     if props:
      ff=torch.stack([pair_features(p['descriptor'],m.reference_descriptors[seqs[target_label]]) for p in props]);out=confidence_features(ff,m.head,dirs);assert out is not None;i,x,rank=out;quality=overlap(props[i]['box'],truth);base=float(rank[i].sigmoid());idx=len(xs);xs.append(x.cpu())
     else:quality=0.;base=0.;idx=-1
     rows.append(dict(role=role,kind=case_kind,sequence=seqs[target_label],present=truth is not None,quality=quality,base_score=base,feature_index=idx,candidates=len(props)))
    save(label,target,kind)
    if wrong and k%3==0:
     options=[i for i,r in enumerate(metadata) if r['split']==role and i!=label];save(options[int(rng.integers(len(options)))],None,'wrong_cad')
   if start%512==0:print('confidence scenes',role,kind,start,'/',len(images),'total',len(rows),flush=True)
 for role in ['train','dev']:
  ids=d[role];consume(d['images'][ids],d['masks'][ids],d['labels'][ids],role,'real',True)
  if role=='dev':
   comp=torch.load(ROOT/'dev-composites.pt',weights_only=True);labels=[refhash[hashlib.sha256(x.numpy().tobytes()).hexdigest()] for x in comp['references']];consume(comp['images'],comp['masks'],labels,role,'composite')
  count=2400 if role=='train' else 240;aug_rng=np.random.default_rng(4510 if role=='train' else 4511);chosen=ids[torch.randint(len(ids),(count,))]
  for begin in range(0,count,120):
   x,y,_,refs=batch(d,chosen[begin:begin+120],ids,aug_rng,True);labels=[refhash[hashlib.sha256(a.numpy().tobytes()).hexdigest()] for a in refs]
   for i in range(len(x)):
    a,mask=perturb(x[i].permute(1,2,0).numpy(),y[i,0].numpy(),aug_rng);x[i]=tensor(a);y[i,0]=torch.from_numpy(mask.copy())
   consume(x,y,labels,role,'shifted_composite')
 torch.save(dict(features=torch.stack(xs)),HERE/'data.pt');write(HERE/'manifest.json',dict(rows=rows,dimension=xs[0].numel(),count=len(rows),feature_count=len(xs),no_injected_gt_proposals=True,all_proposals_from_frozen_detector=True,test_read=False));print('CONFIDENCE CACHE',len(rows),len(xs),xs[0].numel(),flush=True)
if __name__=='__main__':main()
