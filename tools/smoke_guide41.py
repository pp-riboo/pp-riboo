from pathlib import Path
import json,subprocess
root=Path(__file__).resolve().parents[1];area=root/'research/guide_v41';rows=json.loads((area/'eval-records.json').read_text())['records'];pred={x['id']:x for x in json.loads((area/'results/predictions.json').read_text())};results=[]
for kind in ['normal','missing']:
 row=next(x for x in rows if x['model_key']=='car-step-21' and x['kind']==kind and x['id'] in pred);out=root/('tmp/guide41-'+kind+'.json')
 p=subprocess.run([str(root/'.venv-gpu/Scripts/python.exe'),'-X','utf8',str(area/'infer.py'),'--image',str(area/row['image']),'--key',row['model_key'],'--output',str(out)],cwd=root,capture_output=True,timeout=90);assert p.returncode==0,p.stderr.decode(errors='replace')
 d=json.loads(out.read_text());expected=pred[row['id']];assert d['raw_category']==expected['v41'] and abs(d['confidence']-expected['v41_confidence'])<.005 and d['can_advance'] is False
 results.append(dict(kind=kind,prediction=d['raw_category'],matches_frozen_class=True,confidence_absolute_difference=abs(d['confidence']-expected['v41_confidence']),probability_tolerance=.005,can_advance=False))
(root/'docs/guide41-inference-smoke.json').write_text(json.dumps(dict(actual_gpu=True,results=results),indent=2));print(json.dumps(results))
