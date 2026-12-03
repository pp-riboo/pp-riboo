from utils26 import *

def main():
 from audit26 import main as audit
 audit();assert not(ROOT/'results/frozen.json').exists()
 before=read(ROOT/'results/local-before.json')['metrics']['near']['object_macro_pck8'];after=read(ROOT/'results/local-development.json')['metrics']['near']['object_macro_pck8'];assert after>before
 producer=read(ROOT/'results/pose-input-producers.json')
 for key,p in [('feature_sampling_sha256',ROOT/'features26.py'),('local_checkpoint_sha256',ROOT/'results/local.pt'),('region_checkpoint_sha256',ROOT/'results/region.pt'),('geometry_sha256',ROOT/'geometry26.py'),('render_sha256',ROOT/'render26.py'),('pipeline_sha256',ROOT/'pipeline26.py')]:assert producer[key]==sha(p)
 old=read(V25/'results/frozen.json');deps={**old['dependencies'],**{(V25/n).relative_to(R).as_posix():h for n,h in old['sources'].items()},**{(V25/'results'/n).relative_to(R).as_posix():h for n,h in old['models'].items()}}
 runtime=read(V25/'results/runtime-frozen.json');assert runtime['parent_frozen_sha256']==sha(V25/'results/frozen.json')
 deps.update({(V25/n).relative_to(R).as_posix():h for n,h in runtime['sources'].items()})
 deps[(V25/'results/runtime-frozen.json').relative_to(R).as_posix()]=sha(V25/'results/runtime-frozen.json')
 for n,h in deps.items():assert sha(R/n)==h
 base=read(V25/'results/feature-contract.json');nodes=[]
 for n in base['components']:
  if n['id'] in ['region','pose']:continue
  n={**n,'inputs':{}}
  if n['id']=='local':n.update(checkpoint='alignment_v26/results/local.pt',sha256=sha(ROOT/'results/local.pt'),output_schema='dense-surface-descriptor-v26',training_state='finetuned_backbone')
  nodes.append(n)
 for name in ['region','pose']:
  dependencies=[n for n in nodes if name=='pose' or n['id'] in ['ranker','detector','replay_detector','sam']]
  nodes.append({'id':name,'checkpoint':f'alignment_v26/results/{name}.pt','sha256':sha(ROOT/f'results/{name}.pt'),'output_schema':f'{name}-v26-surface','training_state':'trained_head','inputs':{n['id']:{'sha256':n['sha256'],'output_schema':n['output_schema']} for n in dependencies}})
 contract={'schema_version':1,'components':nodes,'geometry_producer':producer,'scope':'Actual CNN finetuning and two retrained heads; not approval'};dump(ROOT/'results/feature-contract.json',contract)
 sys.path.insert(0,str(R));from model_contract import validate_contract
 dump(ROOT/'results/contract-check.json',validate_contract(contract,R))
 local=read(ROOT/'source/pair-records.json');test=read(V21/'results/test-predictions.json');assert not({r['sequence'] for r in local}&{r['sequence'] for r in test});assert not({r['sha256'] for r in local}&{r['sha256'] for r in test})
 artifacts=['feature-contract.json','data-audit.json','pose-input-producers.json','local-training.json','region-training.json','pose-training.json','development-policy.json']
 dump(ROOT/'results/frozen.json',{'models':{n:sha(ROOT/'results'/n) for n in ['local.pt','region.pt','pose.pt']},'sources':{p.name:sha(p) for p in ROOT.glob('*.py')},'dependencies':deps,'artifacts':{n:sha(ROOT/'results'/n) for n in artifacts},'policy':read(ROOT/'results/development-policy.json')['selected'],'test_labels_used':False,'protocol_sha256':sha(ROOT/'protocol.json'),'head_protocol_sha256':sha(ROOT/'head-protocol.json')})
 print('v26 local CNN and both heads frozen',flush=True)
if __name__=='__main__':main()
