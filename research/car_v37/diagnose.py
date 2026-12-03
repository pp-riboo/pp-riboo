"""Development-only v36 regression audit. Does not open any test split."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import sys,json,importlib.util
from pathlib import Path
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent/'results'
sys.path.insert(0,str(ROOT/'research/car_v36'))
from core import Net,residual
torch.set_num_threads(2)
d=torch.load(ROOT/'research/car_v36/cache/dev.pt',weights_only=True)
f=torch.load(ROOT/'research/car_v36/features/dev.pt',weights_only=True)
records={r['id']:r for r in json.loads((ROOT/'research/car_v36/render-records.json').read_text())['records'] if r['split']=='dev'}
rows=[records[x.rsplit('-a',1)[0]] for x in d['ids']]
heads={v:Net().cuda().eval() for v in ('v35','v36')}
for v,n in heads.items():n.load_state_dict(torch.load(ROOT/f'research/car_{v}/results/head.pt',weights_only=True)['state'])
bank35=torch.load(ROOT/'research/car_v35/results/normal-bank.pt',weights_only=True)['features']
xs=[]
for i,feat in enumerate(f['x']):
 xs.append(residual(feat,bank35,'cuda')[0].half())
 if i%100==0:print('DEV_BANK',i,flush=True)
xs=torch.stack(xs);report={'split':'development only','test_opened':False,'groups':{},'combinations':{}}
with torch.inference_mode():
 for bank,x in [('bank35',xs),('bank36',d['x'])]:
  for v,n in heads.items():
   scores=torch.cat([n(batch.cuda().float())[0].sigmoid().cpu() for batch in x.split(64)])
   frozen=json.loads((ROOT/f'research/car_{v}/results/frozen.json').read_text())
   th=frozen['thresholds']['missing_min'];sub={}
   for kind in ('normal','single_missing','wrong_position','wrong_orientation'):
    ids=[i for i,r in enumerate(rows) if r['kind']==kind];a=scores[ids]
    sub[kind]={'n':len(ids),'score_q10_q50_q90':np.quantile(a.numpy(),[.1,.5,.9]).tolist(),'above_frozen_missing_threshold':int((a>=th).sum())}
   report['combinations'][bank+'_'+v]=sub
for kind in ('single_missing','wrong_position','wrong_orientation'):
 ids=[i for i,r in enumerate(rows) if r['kind']==kind]
 report['groups'][kind]={'visible_samples':len(ids),'median_changed_pixel_fraction':float(np.median([f['fractions'][i] for i in ids]))}
(OUT/'development-diagnosis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
