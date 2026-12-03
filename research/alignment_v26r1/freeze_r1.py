from utils_r1 import *

def main():
 assert not(ROOT/'results/frozen.json').exists();assert read(ROOT/'results/development.json')['gate_passed'];parent=read(V26/'results/frozen.json')
 for key,base in [('models',V26/'results'),('sources',V26),('artifacts',V26/'results'),('dependencies',R)]:
  for n,h in parent[key].items():assert sha(base/n)==h
 dump(ROOT/'results/frozen.json',{'parent_frozen_sha256':sha(V26/'results/frozen.json'),'parent_prediction_sha256':sha(V26/'results/test-predictions.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'development_sha256':sha(ROOT/'results/development.json'),'sources':{p.name:sha(p) for p in ROOT.glob('*.py')},'policy':parent['policy'],'new_weight_training':False,'app_applied':False});print('Candidate recovery frozen with unchanged v26 weights/policy',flush=True)
if __name__=='__main__':main()
