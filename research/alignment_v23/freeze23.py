from utils23 import *
def main():
 assert not(ROOT/'results/frozen.json').exists();assert read(ROOT/'results/data-audit.json')['passed'];models={n:sha(ROOT/'results'/n) for n in ['region.pt','pose.pt']};sources={p.name:sha(p) for p in ROOT.glob('*.py') if p.name not in ['report23.py','package23.py','verify23.py','audit23.py','finish23.py']};sources['protocol.json']=sha(ROOT/'protocol.json');dependencies={}
 for folder in [V20,V21,V22]:
  for p in folder.glob('*.py'):dependencies[p.relative_to(R).as_posix()]=sha(p)
 for p in [V20/'results/view.pt',V20/'results/detector.pt',V21/'results/local.pt',V22/'results/ranker.pt',V22/'results/verifier.pt',V22/'weights/sam_vit_b_01ec64.pth']:
  if p.exists():dependencies[p.relative_to(R).as_posix()]=sha(p)
 for p in [V20/'results/selection-before-external.json',V21/'source/training-camera.json',V22/'results/frozen.json',V20/'source/templates-development.json',V20/'source/templates-external.json',R/'alignment_v19/source/templates-external.json']:
  dependencies[p.relative_to(R).as_posix()]=sha(p)
 for p in (V22/'vendor').rglob('*.py'):dependencies[p.relative_to(R).as_posix()]=sha(p)
 dump(ROOT/'results/frozen.json',{'models':models,'sources':sources,'dependencies':dependencies,'policy':read(ROOT/'results/development-policy.json')['selected'],'test_labels_used':False,'prior_prediction_hashes':{v:sha(R/f'alignment_v{v}/results/test-predictions.json') for v in [21,22]},'registered_protocol_sha256':sha(ROOT/'protocol.json')});print('v23 frozen before evaluation',flush=True)
if __name__=='__main__':main()
