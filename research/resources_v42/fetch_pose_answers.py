"""Evaluation-only acquisition, permitted only after predictions are frozen."""
from pathlib import Path
import json,hashlib,urllib.request
ROOT=Path(__file__).resolve().parent
lock=json.loads((ROOT/'pose-frozen.json').read_text())
for f,h in lock['files'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
tree=json.loads((ROOT.parent/'external_v18/source/PIXIE-dataset-tree.json').read_text())
for model in ['model1','model2','model3','model4']:
 name=f'dataset/{model}/{model}_poses.json';ref=next(r for r in tree['tree'] if r['path']==name)
 with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{tree["sha"]}/{name}',timeout=60) as r:b=r.read(20_000_000)
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==ref['sha']
 (ROOT/'sources'/f'{model}-eval-poses.json').write_bytes(b)
 print(model,len(b))
for case in json.loads((ROOT/'pose-protocol.json').read_text())['cases']:
 relative=case['source'].removeprefix('public/pixie/').replace('/data/','/gt/')
 name=str(Path(relative).with_suffix('.json')).replace('\\','/')
 ref=next(r for r in tree['tree'] if r['path']==name)
 with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{tree["sha"]}/{name}',timeout=60) as r:b=r.read(2_000_000)
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==ref['sha']
 out=ROOT/'answers';out.mkdir(exist_ok=True);(out/(case['id']+'.json')).write_bytes(b)
print('evaluation answers acquired',len(json.loads((ROOT/'pose-protocol.json').read_text())['cases']))
