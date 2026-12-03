from utils24 import *

def main():
 assert not(ROOT/'results/frozen.json').exists();assert read(ROOT/'results/replay-audit.json')['passed'];assert (ROOT/'results/detector-training.json').exists() and (ROOT/'results/region-training.json').exists();previous=read(V23/'results/frozen.json');dependencies={**previous['dependencies'],**{(V23/n).relative_to(R).as_posix():h for n,h in previous['sources'].items()},**{(V23/'results'/n).relative_to(R).as_posix():h for n,h in previous['models'].items()}}
 for n,h in dependencies.items():assert sha(R/n)==h,n
 dump(ROOT/'results/frozen.json',{'models':{n:sha(ROOT/'results'/n) for n in ['detector.pt','region.pt']},'sources':{p.name:sha(p) for p in ROOT.glob('*.py') if p.name not in ['report24.py','package24.py','verify24.py']},'dependencies':dependencies,'policy':read(ROOT/'results/development-policy.json')['selected'],'protocol_sha256':sha(ROOT/'protocol.json'),'previous_test_predictions_sha256':sha(V23/'results/test-predictions.json'),'test_labels_used':False});print('v24 frozen',flush=True)
if __name__=='__main__':main()
