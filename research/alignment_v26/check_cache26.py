"""Audit saved training inputs without evaluation labels or changing artifacts."""
from utils26 import *

def main():
 from region23 import labels_for
 selected=read(ROOT/'source/selected.json');by_path={r['path']:r for r in selected};region=read(ROOT/'source/region-records.json');count=0
 for r in region:
  s=by_path[r['path']];assert sha(R/r['path'])==r['sha256'];cache=torch.load(ROOT/r['cache'],weights_only=True);gt=np.array(Image.open(R/s['mask']).convert('L').resize((256,256),Image.Resampling.NEAREST))>0;expected=labels_for(cache['masks'].numpy(),gt);assert torch.equal(expected,cache['labels']);assert torch.isfinite(cache['features']).all();count+=1
 producer=read(ROOT/'results/pose-input-producers.json');poses=read(ROOT/'source/pose-records.json')
 for r in poses:
  c=torch.load(ROOT/r['cache'],weights_only=True);assert c['producers']==producer;assert torch.isfinite(c['features']).all();assert len(c['features'])==len(c['error']);assert torch.isfinite(c['error']).all()
 # Same-object pair minimizes redundant CAD rendering. Never use test photos.
 from pipeline26 import Pipeline26,refs_for
 p=Pipeline26();examples=[r for r in poses if r['split']=='dev'][:2];checks=[]
 for r in examples:
  s=by_path[r['path']];cached=torch.load(ROOT/r['cache'],weights_only=True);fresh=p.predict24(R/s['path'],s['sequence'],R/s['mesh'],refs_for(s['sequence']),None);assert len(fresh['pose_features'])==len(cached['features']);error=float((fresh['pose_features']-cached['features']).abs().max()) if len(cached['features']) else 0.;assert error<1e-5;checks.append({'path':r['path'],'max_feature_difference':error})
 dump(ROOT/'results/cache-check.json',{'passed':True,'region_photos_hash_label_finite_checked':count,'pose_caches_producer_finite_checked':len(poses),'recomputed_development_examples':checks,'evaluation_truth_used':False});print('Cached labels, producers and fresh feature reproduction passed',flush=True)
if __name__=='__main__':main()
