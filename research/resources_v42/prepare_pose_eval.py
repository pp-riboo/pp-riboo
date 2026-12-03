"""Freeze a diagnostic PIXIE subset before reading pose answers."""
from pathlib import Path
import json,hashlib,urllib.request
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'external_v18'
tree=json.loads((OLD/'source/PIXIE-dataset-tree.json').read_text());sha=tree['sha']
records=json.loads((OLD/'source/pixie-acquisition.json').read_text())['records']
cases=[]
for model in ['model1','model2','model3','model4']:
    groups={}
    for r in records:
        if f'/dataset/{model}/data/' in r['path']:groups.setdefault(Path(r['path']).parent.name,[]).append(r)
    for prefix in ['color','clutter','assembly_mistake','assembly_mistake_with_clutter']:
        names=sorted(k for k in groups if k.startswith(prefix) and (prefix!='assembly_mistake' or 'clutter' not in k))
        if not names:continue
        r=sorted(groups[names[0]],key=lambda x:x['path'])[0]
        cases.append(dict(id=f'{model}-{names[0]}',model=model,source=r['path'],sha256=r['sha256'],category=prefix))
protocol=dict(dataset='PIXIE',commit=sha,training_allowed=False,previously_evaluated_in_v18=True,independent_new_source=False,
 baseline='frozen_v26r1',candidate='megapose-1.0-RGB',canonical_only=True,gt_crop_used=False,
 candidate_bbox='frozen current detector threshold 0.4 bounding extent; full frame if empty',
 candidate_hypotheses=1,refiner_iterations=5,resize_long_side=640,metric='rotation_degrees_and_translation_over_canonical_diameter; success <=10deg and <=0.1 diameter; also 5px reprojection',
 acceptance_policy='Never auto approve assembly from pose',cases=cases)
(ROOT/'pose-protocol.json').write_text(json.dumps(protocol,indent=2))
for model in ['model1','model2','model3','model4']:
    name=f'dataset/{model}/calibration/camera_calibration.json'
    f=next(x for x in tree['tree'] if x['path']==name)
    with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{sha}/{name}',timeout=60) as response:b=response.read(200000)
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==f['sha']
    (ROOT/'sources'/f'{model}-calibration.json').write_bytes(b)
print('Frozen cases',len(cases),'camera calibration acquired; no pose answers read')
