"""Ensure a repeated training command refuses to overwrite the recorded experiment."""
from pathlib import Path
import hashlib,json,subprocess,sys

ROOT=Path(__file__).resolve().parent
names=['metrics.json','selection-before-test.json','test-predictions.json','egooops-video-v2.pt']
before={name:hashlib.sha256((ROOT/'results'/name).read_bytes()).hexdigest() for name in names}
result=subprocess.run([sys.executable,str(ROOT/'train.py')],capture_output=True,text=True,timeout=30)
after={name:hashlib.sha256((ROOT/'results'/name).read_bytes()).hexdigest() for name in names}
assert result.returncode!=0 and 'Existing v2 comparison is preserved' in result.stderr
assert before==after
report={'passed':True,'repeated_training_refused':True,'returncode':result.returncode,'artifacts_unchanged':True,'sha256':after}
(ROOT/'results/retrain-guard-verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
