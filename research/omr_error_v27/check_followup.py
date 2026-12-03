"""Verify v27b mask correction and compare development metrics only."""
from pathlib import Path
import json,hashlib
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
root=Path(__file__).resolve().parents[2];area=root/'research/omr_error_v27b';out=area/'results'
torch.set_num_threads(2)
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(out/'frozen.json')
for k,p in [('source',area/'train.py'),('records',area/'records.json'),('protocol',area/'protocol.json')]:assert sha(p)==lock[k]
rows=read(area/'records.json');assert all(r['split'] in ('train','dev') for r in rows)
counts={}
for source in ('public_real_MAD','synthetic_omr'):
    for split in ('train','dev'):
        subset=[r for r in rows if r['source']==source and r['split']==split and r['label']];empty=0
        for r in subset:
            with Image.open(root/r['mask']) as im:
                mask=F.adaptive_max_pool2d(torch.from_numpy((np.array(im.convert('L'))>0).astype('float32'))[None,None],(40,40))
            empty+=int(not bool(mask.any()))
        counts[source+'_'+split]={'missing':len(subset),'empty_resized_mask':empty}
assert all(c['empty_resized_mask']==0 for c in counts.values())
before=read(root/'research/omr_error_v27/results/training-proof.json');after=read(out/'training-proof.json')
for arm,digest in lock['checkpoints'].items():
    assert sha(out/(arm+'.pt'))==digest
    ck=torch.load(out/(arm+'.pt'),map_location='cpu',weights_only=True)
    assert all(bool(torch.isfinite(t).all()) for t in ck['state'].values())
    assert after[arm]['cuda'] and after[arm]['optimizer_steps']==400 and after[arm]['changed_feature_tensors']>0
result={'scope':'development only; not new held-test accuracy','test_rows':0,'frozen_verified':True,
        'mask_fix_verified':counts,'comparison':{a:{'v27':before[a]['development'],'v27b':after[a]['development']} for a in after},
        'new_default_deployment':False,'weights_preserved':True}
(out/'development-comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
