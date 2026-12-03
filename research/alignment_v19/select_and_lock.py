from train_view import *
def main():
 setup();out=ROOT/'results';assert not(out/'selection-before-external.json').exists();data=torch.load(ROOT/'cache/view-development.pt',weights_only=True);rows=read(ROOT/'view-development-records.json');geometry=read(ROOT/'source/view-geometry-development.json');ids=[i for i,r in enumerate(rows) if r['split']=='dev'];trials=[];winner=None
 for name in ['imagenet','trained']:
  m=ViewEncoder(pretrained=name=='imagenet',project=name=='trained').cuda()
  if name=='trained':m.load_state_dict(torch.load(out/'view.pt',weights_only=True,map_location='cpu')['state'])
  for alpha in [0.,.1,.3,.6]:
   metric,pred=assess(m,data,rows,geometry,ids,alpha);trials.append({'encoder':name,'silhouette_weight':alpha,'metrics':metric});key=(-metric['mean_angle'],-metric['mean_rotation_error'],-len(trials))
   if winner is None or key>winner[0]:winner=(key,trials[-1],pred)
  del m;torch.cuda.empty_cache()
 pred=winner[2];gate=None
 for t in sorted({p['score'] for p in pred}):
  accepted=[p for p in pred if p['score']>=t]
  if len(accepted)<20 or len({p['sequence'] for p in accepted})<3:continue
  hit=sum(p['angle']<=30 for p in accepted)/len(accepted)
  if hit>=.8:
   key=(len(accepted),hit,t)
   if gate is None or key>gate[0]:gate=(key,{'threshold':t,'accepted':len(accepted),'within30_rate':hit,'sequences':len({p['sequence'] for p in accepted})})
 baseline=read(R/'external_v18/results/selection-before-external.json');checkpoints={k:sha(p) for k,p in [('detector.pt',out/'detector.pt'),('view.pt',out/'view.pt'),('imagenet',R/'lego_mad_v2/weights/resnet18-f37072fd.pth')]};v18={b['checkpoint']:b['sha256'] for b in baseline['members']}
 for name,h in v18.items():assert sha(R/'external_v18/results'/name)==h
 selection={'primary':winner[1],'gate':None if gate is None else gate[1],'checkpoints':checkpoints,'v18_checkpoints':v18,'v18_error_threshold':baseline['ensemble_dev']['threshold'],'recipe_sha256':sha(ROOT/'recipe.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'development_records_sha256':sha(ROOT/'development-records.json'),'test_queries_used_for_selection':0,'can_advance':False};dump(out/'selection-before-external.json',selection);dump(out/'development-view-grid.json',trials);dump(out/'development-selected-predictions.json',pred);print('Locked',selection['primary'],'gate',selection['gate'],flush=True)
if __name__=='__main__':main()
