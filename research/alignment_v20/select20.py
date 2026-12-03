from view20 import *

def main():
 setup();out=ROOT/'results';assert not(out/'selection-before-external.json').exists();data=torch.load(ROOT/'cache/views.pt',weights_only=True);rows=read(ROOT/'view-records.json');geometry=read(ROOT/'source/view-geometry-development.json');ids=[i for i,r in enumerate(rows) if r['split']=='dev'];m=SpatialView().cuda();m.load_state_dict(torch.load(out/'view.pt',weights_only=True,map_location='cpu')['state']);best=None;trials=[]
 for alpha in [0.,.1,.3]:
  metric,pred=assess(m,data,rows,geometry,ids,alpha);trials.append({'silhouette_weight':alpha,**metric});key=(-metric['mean_angle'],-metric['mean_rotation_error'],-alpha)
  if best is None or key>best[0]:best=(key,alpha,metric,pred)
 gate=None
 for t in sorted({p['score'] for p in best[3]}):
  accept=[p for p in best[3] if p['score']>=t]
  if len(accept)<20 or len({p['sequence'] for p in accept})<3:continue
  rate=sum(p['angle']<=30 for p in accept)/len(accept)
  if rate>=.8:gate={'threshold':t,'accepted':len(accept),'within30_rate':rate};break
 selection={'silhouette_weight':best[1],'development':best[2],'mask_threshold':read(out/'detector-selection.json')['threshold'],'gate':gate,'checkpoints':{name:sha(out/name) for name in ['view.pt','detector.pt']},'v19_checkpoints':{name:sha(R/'alignment_v19/results'/name) for name in ['view.pt','detector.pt']},'v18_checkpoints':read(R/'alignment_v19/results/selection-before-external.json')['v18_checkpoints'],'v18_error_threshold':read(R/'alignment_v19/results/selection-before-external.json')['v18_error_threshold'],'protocol_sha256':sha(ROOT/'protocol.json'),'recipe_sha256':sha(ROOT/'recipe.json'),'new_test_queries_used_for_selection':0,'legacy_test_queries_used_for_selection':0,'can_advance':False};selection.update({'v19_selection_sha256':sha(R/'alignment_v19/results/selection-before-external.json'),'v18_selection_sha256':sha(R/'external_v18/results/selection-before-external.json'),'v18_foreground_sha256':sha(R/'calibration_v15/results/segmentation.pt'),'imagenet_sha256':sha(R/'lego_mad_v2/weights/resnet18-f37072fd.pth'),'selector_source_sha256':sha(Path(__file__))});dump(out/'selection-before-external.json',selection);dump(out/'development-view-grid.json',trials);dump(out/'development-selected-predictions.json',best[3]);print('Locked selection',selection['development'],'silhouette',best[1],flush=True)

if __name__=='__main__':main()
