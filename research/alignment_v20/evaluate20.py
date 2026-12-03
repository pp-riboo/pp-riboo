"""Blind frozen inference. Does not open query ground-truth masks/cameras."""
from utils20 import *
from pipeline20 import Pipeline20
sys.path.insert(0,str(R/'alignment_v19'))
from baseline18 import Frozen18
from pipeline19 import Pipeline as Pipeline19,sift_refine
from blind_guard20 import install

def main():
 import atexit
 guard=install();guard['source_sha256']=sha(ROOT/'blind_guard20.py');atexit.register(lambda:dump(ROOT/'results/blind-guard.json',guard))
 setup();out=ROOT/'results';assert not(out/'external-start.json').exists();selection=read(out/'selection-before-external.json');assert read(out/'data-audit.json')['passed'];manifest=read(ROOT/'source/templates-external.json')['records'];files=[r for r in read(ROOT/'source/selection.json')['files'] if r['split']=='external' and '/image/' in r['name']];items=[{'path':'public/mobilebrick/'+r['name'],'sequence':r['sequence'],'benchmark':'new15'} for r in files];legacy=read(R/'alignment_v19/source/templates-external.json')['records'];manifest.update({s:{**r,'templates':[{**t,'path':'../alignment_v19/'+t['path']} for t in r['templates']]} for s,r in legacy.items()});items.extend({'path':'../alignment_v19/'+r['path'],'sequence':r['sequence'],'benchmark':'legacy18'} for r in read(R/'alignment_v19/results/external-predictions.json')['v19']);items.sort(key=lambda r:(r['benchmark'],r['path']));assert len(items)==588;dump(out/'external-start.json',{'selection_sha256':sha(out/'selection-before-external.json'),'sources':{n:sha(ROOT/n) for n in ['evaluate20.py','pipeline20.py','view20.py','utils20.py','detector20.py','render20.py']},'v19_sources':{n:sha(R/'alignment_v19'/n) for n in ['pipeline19.py','baseline18.py','view_model.py','utils19.py','render19.py']},'new_test_images':300,'legacy_test_images':288,'query_gt_used':False});baseline=Frozen18();v19=Pipeline19();v20=Pipeline20();pred={k:[] for k in ['v18','v19','v20']};masks={k:[] for k in pred};previous=None
 for i,item in enumerate(items):
  seq=item['sequence']
  if previous!=seq:baseline.refs.clear();v19.references.clear();v20.references.clear();previous=seq
  refs=manifest[seq]['templates'];absolute=[{**r,'path':str((ROOT/r['path']).resolve())} for r in refs];photo=ROOT/item['path'];a=baseline.predict(photo,seq,absolute);b=v19.predict(photo,seq,absolute);c=v20.predict(photo,seq,refs);base={**item,'sha256':sha(photo),'can_advance':False};pred['v18'].append({**base,'template':a['template'],'error_score':a['error_score'],'error_flag':a['research_error_flag'],'registration':a['registration'],'view_supported':False});masks['v18'].append(a['foreground'])
  for name,result in [('v19',b),('v20',c)]:
   reg,ref=sift_refine(result['color_crop'],result['reference_crop']);pair=torch.cat([tensor(result['color_crop']),tensor(ref)],0)[None];score=float(baseline.scores(pair)[0]);pred[name].append({**base,'template':result['template'],'similarity':result['similarity'],'crop':result['crop'],'view_supported':result['view_supported'],'error_score':score,'error_flag':score>=selection['v18_error_threshold'],'registration':reg});masks[name].append(result['foreground'])
  if i%20==0:print('Blind comparison',i,'/',len(items),flush=True)
 dump(out/'external-predictions.json',pred);torch.save({k:torch.tensor(np.stack(v)).half() for k,v in masks.items()},ROOT/'cache/external-foreground.pt');dump(out/'external-complete.json',{'predictions_sha256':sha(out/'external-predictions.json'),'foreground_sha256':sha(ROOT/'cache/external-foreground.pt'),'query_gt_read':False});print('Blind predictions complete; score separately.',flush=True)

if __name__=='__main__':main()
