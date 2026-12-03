"""Select global thresholds using public development masks only."""
from metric_regions import *
def main():
 setup();assert (ROOT/'foreground-training.json').exists();assert not(ROOT/'answers').exists();assert (ROOT/'policy_a/frozen.json').exists()
 d=torch.load(ROOT/'data.pt',weights_only=True);dv=d['dev'];comp=torch.load(ROOT/'dev-composites.pt',weights_only=True);rr=read(RESEARCH/'alignment_v24/source/real-records.json');fixed=dv[torch.linspace(0,len(dv)-1,240).round().long()]
 # Recreate target reference identities from exact fixed references, not image content.
 refhash={hashlib.sha256(x.numpy().tobytes()).hexdigest():i for i,x in enumerate(d['references'])};seqs=[r['sequence'] for r in read(ROOT/'data-manifest.json')['records']]
 comp_labels=[refhash[hashlib.sha256(x.numpy().tobytes()).hexdigest()] for x in comp['references']]
 x=torch.cat([d['images'][dv],comp['images']]);y=torch.cat([d['masks'][dv],comp['masks']]);labels=[int(d['labels'][i]) for i in dv]+comp_labels
 m=MetricRegions();prob=m.probabilities(x);unique=sorted(set(labels))
 for label in unique:m.bank(seqs[label],development_paths(seqs[label]))
 threshold_rows={};candidates=[]
 for threshold in [.3,.5,.7]:
  records=[]
  for i in range(len(x)):
   label=labels[i];bank=m.banks[seqs[label]];proposals=m.proposals(x[i].permute(1,2,0).numpy(),prob[i],threshold)
   target=box_from_mask(y[i,0].numpy(),pad=0);isreal=i<len(dv)
   # Counterfactual wrong-CAD checks on real single-object development scenes.
   wrong=unique[(unique.index(label)+1)%len(unique)]
   def scores(refbank):
    if not proposals:return []
    ss=(torch.stack([r['embedding'] for r in proposals])@refbank.T).max(1).values.cpu().tolist();return [dict(box=r['box'],score=s,iou=overlap(r['box'],target)) for r,s in zip(proposals,ss)]
   records.append(dict(real=isreal,target_present=target is not None,proposals=scores(bank),wrong_proposals=scores(m.banks[seqs[wrong]]) if isreal else []))
  threshold_rows[str(threshold)]=records
  score_values=[p['score'] for r in records for p in r['proposals']+r['wrong_proposals']]
  gates=sorted(set([-1.,0.,.2,.4,.5,.6,.7,.8]+np.quantile(score_values,np.linspace(0,1,41)).tolist()))
  for gate in gates:
   real=[];mixed=[];absent=[];wrong=[]
   for r in records:
    options=[p for p in r['proposals'] if p['score']>=gate];best=max(options,key=lambda p:p['score']) if options else None
    if r['target_present']:(real if r['real'] else mixed).append(best['iou'] if best else 0.)
    else:absent.append(best is not None)
    if r['real']:wrong.append(any(p['score']>=gate for p in r['wrong_proposals']))
   metric=dict(threshold=threshold,gate=gate,real_bbox_iou=float(np.mean(real)),mixed_target_bbox_iou=float(np.mean(mixed)),absent_false_positive=float(np.mean(absent)),wrong_cad_false_positive=float(np.mean(wrong)))
   metric['selection_score']=.5*(metric['real_bbox_iou']+metric['mixed_target_bbox_iou'])-.2*metric['absent_false_positive']-.1*metric['wrong_cad_false_positive'];metric['eligible']=metric['real_bbox_iou']>=.70;candidates.append(metric)
  print('development regions threshold',threshold,'done',flush=True)
 write(ROOT/'target_metric/development-proposal-scores.json',threshold_rows)
 eligible=[r for r in candidates if r['eligible']];assert eligible
 winner=max(eligible,key=lambda r:r['selection_score']);write(ROOT/'target_metric/development-regions.json',dict(chosen=winner,grid=candidates,policy_refinement_sha256=sha(ROOT/'policy-refinement.json'),wrong_cad_used_in_development_only=True,selection='0.5 real bbox IoU+0.5 mixed target bbox IoU-0.2 absent acceptance-0.1 wrong-CAD acceptance; real IoU>=.70; no product rules'))
 write(ROOT/'target_metric/policy-frozen.json',dict(metric_sha256=sha(ROOT/'target_metric/model.pt'),model_sha256=sha(ROOT/'foreground.pt'),ranker_sha256=sha(RESEARCH/'alignment_v22/results/ranker.pt'),policy=winner,development_sha256=sha(ROOT/'target_metric/development-regions.json'),protocol_sha256=sha(ROOT/'protocol.json'),amendment_sha256=sha(ROOT/'protocol-amendment.json'),eval_selection_sha256=sha(ROOT/'evaluation-selection.json'),sources={p.name:sha(p) for p in [ROOT/'common.py',ROOT/'regions.py',ROOT/'train_foreground.py',ROOT/'metric_regions.py',ROOT/'train_target_metric.py',Path(__file__)]},test_read=False,app_applied=False))
 print('V43 FROZEN',winner,flush=True)
if __name__=='__main__':main()
