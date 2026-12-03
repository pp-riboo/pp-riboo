"""Verify frozen research artifacts; do not rerun or tune the consumed test."""
import hashlib,json
from pathlib import Path
import torch
from core import Net
AREA=Path(__file__).parent
OUT=AREA/'results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=json.loads((OUT/'frozen.json').read_text())
assert sha(OUT/'head.pt')==f['checkpoint_sha256']
assert sha(OUT/'normal-bank.pt')==f['bank_sha256']
assert sha(AREA/'core.py')==f['core_sha256']
assert sha(AREA/'protocol.json')==f['protocol_sha256']
train=torch.load(AREA/'cache/train.pt',weights_only=True)
dev=torch.load(AREA/'cache/dev.pt',weights_only=True)
assert not set(train['ids'])&set(dev['ids'])
assert all(s.startswith('train-') for s in train['ids'])
assert all(s.startswith('dev-') for s in dev['ids'])
net=Net();net.load_state_dict(torch.load(OUT/'head.pt',weights_only=True)['state']);net.eval()
with torch.no_grad():
    logits,masks=net(dev['x'][:4].float())
assert logits.shape==(4,) and torch.isfinite(logits).all() and torch.isfinite(masks).all()
consumed=json.loads((OUT/'test-consumed.json').read_text())
assert consumed['status']=='completed' and consumed['checkpoint_sha256']==f['checkpoint_sha256']
result=dict(frozen_integrity=True,split_ids_disjoint=True,train_rows=len(train['ids']),dev_rows=len(dev['ids']),
    train_visible_missing=int(train['y'].sum()),dev_visible_missing=int(dev['y'].sum()),
    train_normals=int((train['y']==0).sum()),dev_normals=int((dev['y']==0).sum()),
    finite_forward=True,test_reused_for_tuning=False,app_promoted=False)
(OUT/'verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
