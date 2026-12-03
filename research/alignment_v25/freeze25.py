from utils25 import *
def main():
 from audit25 import main as audit
 sys.path.insert(0,str(R))
 from model_contract import validate_contract
 audit()
 producer=read(ROOT/'results/pose-input-producers.json');assert producer['region_checkpoint_sha256']==sha(ROOT/'results/region.pt');assert producer['geometry_sha256']==sha(ROOT/'geometry25.py');assert producer['surface_sha256']==sha(R/'geometry_core/surface.py');assert producer['pipeline_sha256']==sha(ROOT/'pipeline25.py')
 base=read(R/'contracts/v23-feature-inputs.json');nodes=[{**n,'training_state':'upstream_frozen','inputs':{}} for n in base['components'] if n['id'] not in ['region','pose']]
 nodes.append({'id':'replay_detector','checkpoint':'alignment_v24/results/detector.pt','sha256':sha(V24/'results/detector.pt'),'output_schema':'foreground-map-v24','training_state':'upstream_frozen','inputs':{}})
 nodes.append({'id':'fallback_region','checkpoint':'alignment_v23/results/region.pt','sha256':sha(V23/'results/region.pt'),'output_schema':'fallback-ranking-with-v25-geometry','training_state':'upstream_frozen','inputs':{}})
 for name in ['region','pose']:
  nodes.append({'id':name,'checkpoint':f'alignment_v25/results/{name}.pt','sha256':sha(ROOT/f'results/{name}.pt'),'output_schema':f'{name}-v25-surface','training_state':'trained_head','inputs':{n['id']:{'sha256':n['sha256'],'output_schema':n['output_schema']} for n in nodes}})
 contract={'schema_version':1,'components':nodes,'geometry_producer':producer,'scope':'Current run: two trained heads, inherited visual CNNs frozen; not approval'};dump(ROOT/'results/feature-contract.json',contract);dump(ROOT/'results/contract-check.json',validate_contract(contract,R))
 assert not(ROOT/'results/frozen.json').exists();previous=read(V24/'results/frozen.json');deps={**previous['dependencies'],**{(V24/n).relative_to(R).as_posix():h for n,h in previous['sources'].items()},**{(V24/'results'/n).relative_to(R).as_posix():h for n,h in previous['models'].items()}}
 for p in [R/'geometry_core/surface.py',R/'model_contract.py']:deps[p.relative_to(R).as_posix()]=sha(p)
 for n,h in deps.items():assert sha(R/n)==h
 artifacts=['feature-contract.json','data-audit.json','pose-input-producers.json','region-training.json','pose-training.json','development-policy.json']
 dump(ROOT/'results/frozen.json',{'models':{n:sha(ROOT/'results'/n) for n in ['region.pt','pose.pt']},'sources':{p.name:sha(p) for p in ROOT.glob('*.py')},'dependencies':deps,'artifacts':{n:sha(ROOT/'results'/n) for n in artifacts},'policy':read(ROOT/'results/development-policy.json')['selected'],'test_labels_used':False,'protocol_sha256':sha(ROOT/'protocol.json')})
if __name__=='__main__':main()
