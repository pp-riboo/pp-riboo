"""Verify completed local training and immutable evaluation artifacts."""
from utils25 import *
import re,zipfile

def main():
 sys.path.insert(0,str(R));from model_contract import validate_contract
 lock=read(ROOT/'results/frozen.json')
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 for n,h in lock['artifacts'].items():assert sha(ROOT/'results'/n)==h
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 for n,h in lock['dependencies'].items():assert sha(R/n)==h
 assert sha(ROOT/'protocol.json')==lock['protocol_sha256']
 assert read(ROOT/'results/test-start.json')['frozen_sha256']==sha(ROOT/'results/frozen.json')
 complete=read(ROOT/'results/test-complete.json');assert complete['frozen_sha256']==sha(ROOT/'results/frozen.json');assert complete['predictions_sha256']==sha(ROOT/'results/test-predictions.json');assert complete['masks_sha256']==sha(ROOT/'cache/test-masks.pt')
 trained={}
 for name in ['region','pose']:
  ck=torch.load(ROOT/f'results/{name}.pt',weights_only=True,map_location='cpu');old=torch.load(V23/f'results/{name}.pt',weights_only=True,map_location='cpu')
  changed=[k for k,v in ck['state'].items() if not torch.equal(v,old['state'][k])];assert changed and changed==ck['changed_tensors'];assert all(torch.isfinite(v).all() for v in ck['state'].values())
  meta=read(ROOT/f'results/{name}-training.json');assert meta['checkpoint_sha256']==sha(ROOT/f'results/{name}.pt');assert meta['training_source_sha256']==sha(ROOT/f'train_{name if name=="region" else "pose"}s25.py')
  trained[name]={'epochs_run':meta['epochs'],'selected_epoch':ck['epoch'],'changed_tensors':len(changed),'parameters':meta['parameters'],'checkpoint_sha256':meta['checkpoint_sha256']}
 rows=read(ROOT/'results/test-predictions.json');assert len(rows)==588 and all(not r['v25']['can_advance'] for r in rows)
 privacy=[];checked=0
 identifiers=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];identifiers=[v.encode('utf-8') for v in identifiers if len(v)>2]
 for p in ROOT.rglob('*'):
  if not p.is_file() or '__pycache__' in p.parts:continue
  data=None
  if p.suffix in ['.json','.py','.md','.log']:data=p.read_bytes()
  elif p.parent==ROOT/'results' and p.suffix=='.pt':
   with zipfile.ZipFile(p) as z:data=b''.join(z.read(n) for n in z.namelist() if n.endswith('data.pkl'))
  if data is None:continue
  checked+=1
  if any(v in data for v in identifiers) or re.search(rb'[A-Za-z]:[\\/]+Users[\\/]',data):privacy.append(p.relative_to(ROOT).as_posix())
 assert not privacy,'Private local identifiers found in new artifacts'
 dump(ROOT/'results/verification.json',{'passed':True,'trained':trained,'contract':validate_contract(read(ROOT/'results/feature-contract.json'),R),'frozen_sources_and_dependencies_unchanged':True,'predictions':len(rows),'all_can_advance_false':True,'privacy_checked_files':checked,'private_local_identifier_findings':privacy,'external_training_or_uploads':False,'app_applied':False})
 print('Training, freeze, contract and local identifier verification passed',flush=True)

if __name__=='__main__':main()
