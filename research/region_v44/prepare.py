"""Build candidate training data from public train/dev only. No PIXIE access."""
from spatial import *
from augment import batch

def main():
 setup(4401);assert not(OUT/'candidates.pt').exists();d=torch.load(ROOT/'data.pt',weights_only=True);manifest=read(ROOT/'data-manifest.json');seqs=[r['sequence'] for r in manifest['records']];comp=torch.load(ROOT/'dev-composites.pt',weights_only=True);m=SpatialRegions();rng=np.random.default_rng(4401)
 write(OUT/'protocol.json',dict(version=44,source='public MobileBrick train/dev; v43 fixed foreground and v22 encoder + v43 metric weights',train_real=3429,dev_real=480,train_composite=1200,dev_composite=240,selection='choose scorer epoch/gate on development mean target IoU minus 0.2 absent acceptance; original target bbox IoU >= .70',epochs=40,seed=4402,threshold=.5,gate_grid=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9],pose='unchanged v42 MegaPose RGB 1 hypothesis 5 refinement',evaluation='repeat v43 fixed 32 images only after model/policy freeze; not independent new test',test_in_training=False,app_applied=False,part_instance_ids=False))
 write(OUT/'preserve.json',read(ROOT/'preserve.json'));write(OUT/'lineage.json',dict(parents={str(p.relative_to(RESEARCH)):sha(p) for p in [ROOT/'foreground.pt',ROOT/'target_metric/model.pt',RESEARCH/'alignment_v22/results/ranker.pt']},source_manifest_sha256=sha(ROOT/'data-manifest.json'),public_train_dev_split_preserved=True))
 for i,seq in enumerate(seqs):
  m.bank(seq,development_paths(seq))
  if (i+1)%20==0:print('reference banks',i+1,flush=True)
 features=[];quality=[];groups=[];metadata=[];indices={};refhash={hashlib.sha256(x.numpy().tobytes()).hexdigest():i for i,x in enumerate(d['references'])}
 def consume(x,y,labels,role,kind,add_wrong=False):
  for start in range(0,len(x),16):
   probs=m.probabilities(x[start:start+16])
   for j,prob in enumerate(probs):
    i=start+j;label=int(labels[i]);im=x[i].permute(1,2,0).numpy();truth=box_from_mask(y[i,0].numpy(),pad=0);props=m.proposals(im,prob,.5)
    # Training-only partial masks teach that a matching fragment is not a whole target.
    if role=='train' and kind=='real' and i%3==0 and truth is not None:
     partial=y[i,0].numpy().copy();yy,xx=np.where(partial);cut=int(np.quantile(xx,.5));partial[:,cut:]=0
     if partial.sum()>=8:props+=m.add_descriptors(im,[dict(mask=partial>0,box=box_from_mask(partial),mean_probability=.9)])
    def save(target_label,target_box,target_kind):
     gid=len(metadata);offset=len(features)
     for p in props:
      features.append(pair_features(p['descriptor'],m.reference_descriptors[seqs[target_label]]).cpu().half());quality.append(overlap(p['box'],target_box));groups.append(gid)
     metadata.append(dict(role=role,kind=target_kind,sequence=seqs[target_label],present=target_box is not None,start=offset,end=len(features)))
    save(label,truth,kind)
    if add_wrong and i%3==0:
     available=[k for k,r in enumerate(manifest['records']) if r['split']==role and k!=label];wrong=available[int(rng.integers(len(available)))];save(wrong,None,'wrong_cad')
   if start%256==0:print('candidates',role,kind,start,'/',len(x),'pairs',len(features),flush=True)
 for role,key in [('train','train'),('dev','dev')]:
  ids=d[key];consume(d['images'][ids],d['masks'][ids],d['labels'][ids],role,'real',True)
  if role=='train':
   chosen=ids[torch.randint(len(ids),(1200,))];xx,yy,_,refs=batch(d,chosen,ids,np.random.default_rng(4403),True)
  else:xx,yy,refs=comp['images'],comp['masks'],comp['references']
  labels=[refhash[hashlib.sha256(x.numpy().tobytes()).hexdigest()] for x in refs];consume(xx,yy,labels,role,'composite')
 cache=dict(features=torch.stack(features),quality=torch.tensor(quality),groups=torch.tensor(groups),train=torch.tensor([i for i,g in enumerate(groups) if metadata[g]['role']=='train']),dev=torch.tensor([i for i,g in enumerate(groups) if metadata[g]['role']=='dev']))
 torch.save(cache,OUT/'candidates.pt');write(OUT/'candidate-manifest.json',dict(groups=metadata,features=list(cache['features'].shape),train_candidates=len(cache['train']),dev_candidates=len(cache['dev']),test_images_read=False,feature_source_sha256=sha(OUT/'spatial.py')));print('candidate cache ready',list(cache['features'].shape),flush=True)
if __name__=='__main__':main()
