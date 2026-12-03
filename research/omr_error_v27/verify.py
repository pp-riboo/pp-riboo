"""Post-run integrity and train/dev diagnostics. Never adjusts model or thresholds."""
import json, hashlib, importlib.util, os
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import torch

root=Path(__file__).resolve().parents[2];area=Path(__file__).resolve().parent;out=area/'results'
torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(out/'frozen.json')
for key,path in [('source',area/'train.py'),('records',area/'records.json'),('protocol',area/'protocol.json')]:
    assert sha(path)==lock[key],key+' changed'
for arm,digest in lock['checkpoints'].items():assert sha(out/(arm+'.pt'))==digest
rows=read(area/'records.json');seen=defaultdict(set)
for r in rows:
    assert sha(root/r['image'])==r['sha256']
    for field in ('image','reference','mask'):
        if r.get(field):seen[sha(root/r[field])].add(r['split'])
assert all(len(s)==1 for s in seen.values()),'Cross split image/reference/mask content'
diagnostics={}
for source in ('public_real_MAD','synthetic_omr'):
    for split in ('train','dev'):
        subset=[r for r in rows if r['source']==source and r['split']==split and r['label']]
        sizes=[]
        for r in subset:
            with Image.open(root/r['mask']) as im:
                sizes.append(int((np.array(im.convert('L').resize((40,40),Image.Resampling.NEAREST))>0).sum()))
        diagnostics[source+'_'+split]={'missing_images':len(sizes),'mask_empty_at_40':sum(n==0 for n in sizes),
                                      'mask_at_most_4_pixels':sum(n<=4 for n in sizes),'median_mask_pixels':float(np.median(sizes))}
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
train=module('frozen_training',area/'train.py');predict=module('runtime_predict',area/'predict.py')
row=next(r for r in rows if r['split']=='dev' and r['source']=='public_real_MAD')
data=train.load([row]);ck=torch.load(out/'mixed.pt',map_location='cpu',weights_only=True)
model=train.Net().eval();model.load_state_dict(ck['state']);runtime=predict.Predictor(out)
with torch.inference_mode(),Image.open(root/row['image']) as image,Image.open(root/row['reference']) as ref:
    logits,masks=model(train.norm(data[0]),train.norm(data[1]))
    other,othermask=runtime.model(runtime.tensor(image),runtime.tensor(ref))
    difference=float((logits-other).abs().max());mask_difference=float((masks-othermask).abs().max())
assert difference<1e-5 and mask_difference<1e-5
# Inspect generated deliverables only. Never save or print identity values.
identifiers=[os.environ.get(k,'') for k in ('USERNAME','COMPUTERNAME','USERPROFILE')]
needles=[v.encode('utf-8') for v in identifiers if len(v.encode('utf-8'))>=4]
hits=0;checked=0
for p in area.rglob('*'):
    if p.suffix not in ('.json','.jsonl','.py'):continue
    data=p.read_bytes();hits+=int(any(n in data for n in needles));checked+=1
assert hits==0,'Local identity field found in generated research text'
result={'frozen_inputs_and_weights_verified':True,'all_query_sha256_verified':True,
        'cross_split_content_overlap':0,'train_dev_mask_diagnostics':diagnostics,
        'inference_parity_max_logit_difference':difference,'inference_parity_max_mask_difference':mask_difference,
        'generated_text_files_checked':checked,'local_identity_matches':hits,
        'scope':'Known environment identity matches only; not a universal privacy guarantee',
        'test_tuning':False}
(out/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
