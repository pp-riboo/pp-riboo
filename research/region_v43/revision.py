from common import *
import shutil
assert not (ROOT/'frozen.json').exists()
out=ROOT/'attempt_a';out.mkdir(exist_ok=True)
for name in ['model.py','train.py','training-start.json','history.json','before-dev.json','model.pt']:
 p=ROOT/name
 if p.exists():shutil.copy2(p,out/name)
history=read(ROOT/'history.json');write(ROOT/'attempt_a/status.json',dict(stopped_on_development=True,completed_epochs=len(history),reason='Direct conditional decoder suppressed real target masks and failed real-IoU preservation constraint',selected_checkpoint_epoch=0,final_unsaved_parameters_discarded=True,test_images_read=False))
write(ROOT/'protocol-amendment.json',dict(before_evaluation=True,reason='development-only failure of joint target mask branch',revision='Retrain foreground with marker/distractor hard negatives; keep pretrained v22 CAD region ranker separate; select target components and thresholds only on development',epochs=16,ranker='alignment_v22/results/ranker.pt',component_thresholds=[.3,.5,.7],reference_bank='72 CAD views, roll=0; max similarity to canonical views',gating='CAD similarity support threshold selected on held-out dev true-vs-wrong-CAD components; no product-specific rule',original_protocol_sha256=sha(ROOT/'protocol.json')))
print('Development-only revision recorded',len(history))
