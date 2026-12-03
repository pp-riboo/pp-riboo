"""Verify recorded GPU learning, immutable inputs and object-disjoint development."""
from pathlib import Path
import json,hashlib,sys
import torch
AREA=Path(__file__).resolve().parent;ROOT=AREA.parents[1];OUT=AREA/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(OUT/'frozen.json');proof=read(OUT/'training-proof.json')
assert sha(OUT/'local.pt')==lock['model_sha256']
assert sha(AREA/'train.py')==lock['source_sha256']
assert sha(AREA/'protocol.json')==lock['protocol_sha256']
assert sha(ROOT/'research/alignment_v26/results/local.pt')==proof['parent_sha256']
rows=read(ROOT/'research/alignment_v26/source/pair-records.json')
train={x['sequence'] for x in rows if x['split']=='train'};dev={x['sequence'] for x in rows if x['split']=='dev'}
assert not train&dev and len(train)==100 and len(dev)==20
a=torch.load(ROOT/'research/alignment_v26/results/local.pt',map_location='cpu',weights_only=True)['state'];b=torch.load(OUT/'local.pt',map_location='cpu',weights_only=True)['state']
changed=sum(v.is_floating_point() and not torch.equal(v,a[k]) for k,v in b.items())
assert changed==proof['changed_tensors']==49 and all(torch.isfinite(v).all() for v in b.values())
provenance=read(ROOT/'output/imagegen/guide38/provenance.json')
for x in provenance['images']:assert sha(ROOT/x['file'])==x['sha256']
assert provenance['training_use'] is False and provenance['ground_truth_pose'] is None
report=dict(model_and_source_hashes_match=True,train_dev_object_overlap=0,changed_tensors=changed,
    weights_finite=True,train_objects=len(train),dev_objects=len(dev),near_dev_pairs=sum(x['split']=='dev' and x['kind']=='near' for x in rows),
    generated_probes_not_training=True,app_uses_new_descriptor=False,independent_real_test=False)
(OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
