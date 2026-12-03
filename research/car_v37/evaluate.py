"""Fresh synthetic view holdout, frozen v35/v36/v37; no threshold changes."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from core import ROOT,module
from train import AREA,OUT,jpeg,sha,write
def summarize(rows,key):
 normal=[r for r in rows if r['kind']=='normal'];visible=[r for r in rows if r['visible']];hidden=[r for r in rows if r['kind']!='normal' and not r['visible']]
 missing=lambda r:r[key]['decision'] in ('target_missing','missing_unlocalized')
 return dict(normal_images=len(normal),normal_candidates=sum(r[key]['decision']=='normal_candidate' for r in normal),normal_false_alarms=sum(missing(r) for r in normal),visible_missing_images=len(visible),missing_detected=sum(missing(r) for r in visible),visible_missing_wrong_normal=sum(r[key]['decision']=='normal_candidate' for r in visible),hidden_missing_images=len(hidden),hidden_normal_candidates=sum(r[key]['decision']=='normal_candidate' for r in hidden),uncertain=sum(r[key]['decision']=='uncertain' for r in rows))
if __name__=='__main__':
 assert (OUT/'frozen.json').exists() and not (OUT/'test-consumed.json').exists()
 write(OUT/'test-consumed.json',dict(checkpoint_sha256=sha(OUT/'head.pt'),status='started'))
 models={v:module(v+'_newholdout',ROOT/f'research/car_{v}/predict.py').Predictor(ROOT/f'research/car_{v}/results','cuda') for v in ('v35','v36','v37')}
 rows=[];records=[r for r in json.loads((AREA/'render-records.json').read_text())['records'] if r['split']=='test']
 for i,r in enumerate(records):
  im=Image.open(AREA/r['image']).convert('RGB');normal=Image.open(AREA/r['normal']).convert('RGB');fraction=float((np.abs(np.array(im).astype(float)-np.array(normal).astype(float)).max(2)>12).mean());inp=jpeg(im)
  row=dict(id=r['id'],kind=r['kind'],visible=r['kind']!='normal' and fraction>.001,visible_fraction=fraction,projection=r['projection'])
  for key,m in models.items():row[key]=m.predict(inp,20)
  rows.append(row)
  if i%132==0:print('EVAL',i,flush=True)
 result=dict(scope='31040 same CAD, fresh camera seed3703; not physical-photo performance',checkpoint_sha256=sha(OUT/'head.pt'),test_used_for_selection=False,summary={k:summarize(rows,k) for k in models},records=rows)
 write(OUT/'evaluation.json',result);write(OUT/'test-consumed.json',dict(checkpoint_sha256=sha(OUT/'head.pt'),status='completed'));print(json.dumps(result['summary']))
