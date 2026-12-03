"""Compare v43 and new scorer on identical development requests, including wrong CAD."""
from spatial import *

def main():
 setup();assert not(OUT/'predictions.json').exists();d=torch.load(ROOT/'data.pt',weights_only=True);comp=torch.load(ROOT/'dev-composites.pt',weights_only=True);manifest=read(OUT/'candidate-manifest.json')['groups'];cache=torch.load(OUT/'candidates.pt',weights_only=True);m=MetricRegions();new=SpatialRegions(True);policy=read(OUT/'frozen.json')['policy'];old_policy=read(ROOT/'target_metric/policy-frozen.json')['policy'];results=[];indices={'real':-1,'composite':-1};current=None;source_y=None
 for group,r in enumerate(manifest):
  if r['role']!='dev':continue
  if r['kind']!='wrong_cad':
   kind=r['kind'];indices[kind]+=1;i=indices[kind]
   if kind=='real':current=d['images'][d['dev'][i]];source_y=d['masks'][d['dev'][i],0].numpy()
   else:current=comp['images'][i];source_y=comp['masks'][i,0].numpy()
   im=current.permute(1,2,0).numpy();prob=m.probabilities(current[None])[0];props=m.proposals(im,prob,.5)
  truth=None if r['kind']=='wrong_cad' else box_from_mask(source_y,pad=0)
  if r['sequence'] not in m.banks:m.bank(r['sequence'],development_paths(r['sequence']))
  bank=m.banks[r['sequence']];chosen=m.choose(props,bank,old_policy['gate']);old_iou=overlap(None if chosen is None else chosen['box'],truth)
  ff=cache['features'][r['start']:r['end']].cuda().float()
  with torch.inference_mode():scores=new.head(ff).sigmoid().cpu().numpy() if len(ff) else np.array([])
  results.append(dict(group=group,kind=r['kind'],present=r['present'],old_iou=old_iou,old_accepted=chosen is not None,new_scores=scores.tolist(),quality=cache['quality'][r['start']:r['end']].tolist()))
 def aggregate(gate,old=False):
  buckets={}
  for r in results:
   if old:accepted=r['old_accepted'];iou=r['old_iou']
   else:
    i=int(np.argmax(r['new_scores'])) if r['new_scores'] else -1;accepted=i>=0 and r['new_scores'][i]>=gate;iou=r['quality'][i] if accepted else 0.
   key=r['kind'] if r['present'] else r['kind']+'_absent';buckets.setdefault(key,[]).append((accepted,iou))
  return {k:dict(count=len(v),accepted=sum(a for a,i in v),mean_iou=float(np.mean([i for a,i in v])),correct=sum(i>=.5 for a,i in v)) for k,v in buckets.items()}
 write(OUT/'development-comparison.json',dict(v43=aggregate(0,True),v44=aggregate(policy['gate']),gate=policy['gate'],grid={str(g):aggregate(g) for g in read(OUT/'protocol.json')['gate_grid']},same_requests=True,test_images_read=False));write(OUT/'development-audit-rows.json',results);print(json.dumps(read(OUT/'development-comparison.json')))
if __name__=='__main__':main()
