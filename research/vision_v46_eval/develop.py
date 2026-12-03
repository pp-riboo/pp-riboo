"""Choose matching policies on public development only; compare preprocessing ablation."""
from runtime46 import *

def main():
 setup(4601);assert not(HERE/'frozen.json').exists();d=torch.load(ROOT/'data.pt',weights_only=True);comp=torch.load(ROOT/'dev-composites.pt',weights_only=True);source=read(RESEARCH/'alignment_v24/source/real-records.json');manifest=read(ROOT/'data-manifest.json')['records'];seqs=[r['sequence'] for r in manifest];refhash={hashlib.sha256(x.numpy().tobytes()).hexdigest():i for i,x in enumerate(d['references'])};m=CorrectedMatching();labels=[int(d['labels'][i]) for i in d['dev']]+[refhash[hashlib.sha256(x.numpy().tobytes()).hexdigest()] for x in comp['references']];templates=read(RESEARCH/'alignment_v20/source/templates-development.json')['records'];unique=sorted(set(labels));rng=np.random.default_rng(4601)
 for label in unique:
  seq=seqs[label];paths=[(RESEARCH/'alignment_v20'/t['path']).resolve() for t in templates[seq]['templates'] if t['roll_quarter_turns']==0];m.bank(seq,paths);m.regions.bank(seq,paths)
 images=torch.cat([d['images'][d['dev']],comp['images']]);masks=torch.cat([d['masks'][d['dev']],comp['masks']]);records=[]
 for start in range(0,len(images),16):
  probs=m.regions.probabilities(images[start:start+16])
  for j,prob in enumerate(probs):
   i=start+j;small=images[i].permute(1,2,0).numpy();native=np.array(Image.open((RESEARCH/source[int(d['dev'][i])]['path']).resolve()).convert('RGB')) if i<480 else small
   if max(native.shape[:2])>640:
    h,w=native.shape[:2];native=cv2.resize(native,(round(w*640/max(w,h)),round(h*640/max(w,h))))
   props=m.regions.proposals(small,prob,.5);truth=box_from_mask(masks[i,0].numpy(),pad=0);label=labels[i]
   def save(target,box,kind):
    sims=m.scores(native,props,seqs[target])
    # The same v44 selected scorer, not its old v43 cosine gate.
    old=m.regions.choose(props,m.regions.reference_descriptors[seqs[target]],.2)
    records.append(dict(kind=kind,present=box is not None,quality=[overlap(p['box'],box) for p in props],scores={k:v.cpu().tolist() for k,v in sims.items()},v44_iou=overlap(None if old is None else old['box'],box),v44_accepted=old is not None))
   save(label,truth,'real' if i<480 else 'composite')
   if i<480 and i%3==0:
    other=unique[int(rng.integers(len(unique)))];other=unique[(unique.index(label)+1)%len(unique)] if other==label else other;save(other,None,'wrong_cad')
  if start%128==0:print('v46 development',start,'/',len(images),flush=True)
 baseline=dict(real_iou=float(np.mean([r['v44_iou'] for r in records if r['kind']=='real'])),mixed_iou=float(np.mean([r['v44_iou'] for r in records if r['kind']=='composite' and r['present']])),absent_accepted=sum(r['v44_accepted'] for r in records if not r['present']),wrong_accepted=sum(r['v44_accepted'] and r['v44_iou']<.5 for r in records));policies={};grids={}
 for method in m.encoders:
  grid=[]
  for aggregation in ['max','top3']:
   prepared=[]
   for r in records:
    _,scores=choose(r['scores'][method],dict(aggregation=aggregation,gate=-1));prepared.append(scores)
   values=[s for ss in prepared for s in ss];gates=sorted(set([-1.,0.,.2,.4,.6,.8,.9,1.]+np.quantile(values,np.linspace(0,1,41)).tolist()))
   for gate in gates:
    real=[];mixed=[];absent=0;wrong=0;correct=0
    for r,scores in zip(records,prepared):
     best=int(np.argmax(scores)) if scores else -1;accepted=best>=0 and scores[best]>=gate;quality=r['quality'][best] if accepted else 0.;correct+=quality>=.5;wrong+=accepted and quality<.5;absent+=accepted and not r['present']
     if r['kind']=='real':real.append(quality)
     elif r['present']:mixed.append(quality)
    metric=dict(aggregation=aggregation,gate=gate,real_iou=float(np.mean(real)),mixed_iou=float(np.mean(mixed)),absent_accepted=int(absent),wrong_accepted=int(wrong),correct=int(correct));metric['eligible']=metric['real_iou']>=baseline['real_iou']-.03 and absent<=baseline['absent_accepted'] and wrong<=baseline['wrong_accepted'];metric['objective']=.5*(metric['real_iou']+metric['mixed_iou']);grid.append(metric)
  eligible=[r for r in grid if r['eligible']];policies[method]=max(eligible or grid,key=lambda r:r['objective']);policies[method]['constraints_satisfied']=bool(eligible);grids[method]=grid
 write(HERE/'development.json',dict(baseline=baseline,policies=policies,grids=grids,test_read=False));write(HERE/'development-rows.json',records)
 write(HERE/'frozen.json',dict(policies=policies,cnn_freeze_sha256=sha(RESEARCH/'vision_v46/frozen.json'),sources={p.name:sha(p) for p in [Path(__file__),HERE/'runtime46.py']},v44_selected_sha256=sha(OUT/'selected.json'),development_sha256=sha(HERE/'development.json'),eval_selection_sha256=sha(HERE/'evaluation-selection.json'),test_images_read=False,app_applied=False));print('V46 POLICIES FROZEN',json.dumps(dict(policies=policies,baseline=baseline)),flush=True)
if __name__=='__main__':main()
