"""Post-freeze diagnostic only. Oracle boxes are NEVER inference inputs."""
from metric_regions import *
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime,trimesh

def main():
 setup();assert (ROOT/'comparison.json').exists();model=MetricRegions();rows=read(ROOT/'target_metric/predictions.json')['rows'];lock=read(ROOT/'target_metric/policy-frozen.json');out=[]
 for key in sorted({r['model'] for r in rows}):model.bank(key,[RESEARCH/'resources_v42/cache'/key/'templates'/f'{i:03d}-0.png' for i in range(72)])
 for row in rows:
  im=np.array(Image.open(RESEARCH/row['image']).convert('RGB'));h,w=im.shape[:2];small=cv2.resize(im,(256,256));prob=model.probabilities(tensor(small)[None])[0];props=model.proposals(small,prob,lock['policy']['threshold']);bank=model.banks[row['model']]
  gt=read(ROOT/'answers'/(row['id']+'.json'));R=cv2.Rodrigues(np.array(gt['rvec']))[0];t=np.array(gt['tvec']);K=np.array(row['intrinsic']);mesh=trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{row["model"]}/{row["model"]}.obj',force='mesh',process=False);v=np.array(mesh.vertices);v=v[::max(1,len(v)//2500)];p=(v@R.T+t)@K.T;uv=p[:,:2]/p[:,2:];truth=np.r_[uv.min(0),uv.max(0)]
  scores=(torch.stack([p['embedding'] for p in props])@bank.T).max(1).values.detach().cpu().tolist() if props else [];candidates=[]
  for p,score in zip(props,scores):
   box=np.array(p['box'])*np.array([w,h,w,h])/256;candidates.append(dict(iou=overlap(box,truth),score=score,area=float(np.prod(box[2:]-box[:2])/(w*h))))
  best=max(candidates,key=lambda c:c['iou']) if candidates else None
  selected=overlap(row['new_bbox'],truth);out.append(dict(id=row['id'],model=row['model'],best_candidate_iou=0 if best is None else best['iou'],best_candidate_score=None if best is None else best['score'],selected_iou=selected,abstained=row['new_bbox'] is None,candidates=candidates))
 summary=dict(count=len(out),proposal_iou_over_half=sum(r['best_candidate_iou']>=.5 for r in out),chosen_iou_over_half=sum(r['selected_iou']>=.5 for r in out),good_proposal_but_wrong_choice=sum(r['best_candidate_iou']>=.5 and r['selected_iou']<.5 for r in out),no_good_proposal=sum(r['best_candidate_iou']<.5 for r in out))
 write(ROOT/'diagnosis.json',dict(summary=summary,rows=out,post_evaluation_diagnostic_only=True,oracle_used_in_predictions=False,policy_or_weights_changed=False));print(json.dumps(summary))
if __name__=='__main__':main()
