"""Freeze first, evaluate held viewpoints once; never select demo cases from test."""
import json
from pathlib import Path
from PIL import Image
from predict import Predictor
from run import AREA,OUT,records,prepare,sha,write

if __name__=='__main__':
 assert (OUT/'frozen.json').exists() and not (OUT/'evaluation.json').exists()
 model=Predictor(OUT,'cuda');data=prepare('test');events=[]
 for r,note in zip(records('test'),data['notes']):
  with Image.open(AREA/r['image']) as im:p=model.predict(im.convert('RGB'),int(r['step_id'][-2:])-1)
  truth=0 if r['kind']=='normal' else 1 if r['kind']=='target' and note['visible_difference']>.001 else 2
  events.append(dict(id=r['id'],step=r['step_id'],truth=truth,kind=r['kind'],**p))
 summary={}
 for stage in range(21):
  rows=[r for r in events if r['step']==f'car-{stage+1:02d}']
  summary[f'car-{stage+1:02d}']=dict(normal=sum(r['truth']==0 for r in rows),normal_candidates=sum(r['truth']==0 and r['decision']=='normal_candidate' for r in rows),target_visible=sum(r['truth']==1 for r in rows),target_guidance=sum(r['truth']==1 and r['decision']=='target_missing' for r in rows),wrong_normal_candidates=sum(r['truth']!=0 and r['decision']=='normal_candidate' for r in rows),wrong_part_guidance=sum(r['truth']!=1 and r['decision']=='target_missing' for r in rows),abstained=sum(r['decision']=='uncertain' for r in rows),total=len(rows))
 write(OUT/'evaluation.json',dict(scope='Held synthetic viewpoints only; not real assembly accuracy',checkpoint_sha256=sha(OUT/'head.pt'),summary=summary,records=events,real_photo_approval_validated=False))
 print(json.dumps(summary))
