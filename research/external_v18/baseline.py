"""Frozen prior models with a predeclared new-work normal-support adapter."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from calibration import *

def lock():
 assert not(ROOT/'results/external-evaluation-start.json').exists();result={}
 for name,folder,key in [('v15',R/'calibration_v15/results/expanded',None),('v17',R/'calibration_v17/results/v16','reference_bank')]:
  dec=read(folder/'decisions.json');dec=dec if key is None else dec[key];members=[]
  for work,selection in sorted(dec.items()):
   for member in selection['members']:
    p=folder/member['checkpoint'];assert sha(p)==member['sha256'];members.append({'path':p.relative_to(R).as_posix(),'sha256':sha(p),'old_fold':work})
  thresholds=[v['threshold'] for v in dec.values()];result[name]={'members':members,'threshold':float(np.median(thresholds)),'source_thresholds':thresholds,'family':'v15' if name=='v15' else 'v16','policy':'standard' if name=='v15' else 'reference_bank','adapter':'equal average across all six prior work folds; replace normal support with new work reference views only; no target query labels; render bank includes all fixed non-calibration views, no test-based filtering'}
 dump(ROOT/'results/baseline-lock.json',result);return result

def predict_baseline(name,ids,rows):
 config=read(ROOT/'results/baseline-lock.json')[name];raw=torch.load(ROOT/f"cache/{config['family']}.pt",weights_only=True)['raw'];support=read(ROOT/'support.json');result={}
 for work in sorted({rows[i]['work'] for i in ids}):
  target=[i for i in ids if rows[i]['work']==work];members=[]
  for item in config['members']:
   path=R/item['path'];assert sha(path)==item['sha256'];b=torch.load(path,weights_only=True,map_location='cpu');b.update(normal_features=raw[support['calibration'][work]],bank_features=raw[support['bank'][work]]);members.append(b)
  s=scores(members,raw[target],config['policy']);result.update({i:float(v) for i,v in zip(target,s)})
 return result
if __name__=='__main__':setup();print({k:dict(threshold=v['threshold'],members=len(v['members'])) for k,v in lock().items()})
