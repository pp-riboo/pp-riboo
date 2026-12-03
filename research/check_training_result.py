"""Recompute reported held-out metrics and check checkpoint inference against one saved prediction."""
import hashlib
import json
from pathlib import Path
from predict_progress import predict

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/progress-baseline'
rows=json.loads((OUT/'test-predictions.json').read_text())
metrics=json.loads((OUT/'metrics.json').read_text())
split=json.loads((OUT/'split.json').read_text())
groups=[set(split['groups'][s]) for s in ('train','val','test')]
assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
mae=sum(abs(r['progress']-r['prediction']) for r in rows)/len(rows)
assert abs(mae-metrics['metrics']['test']['mae'])<1e-7
checkpoint=OUT/'research-progress-mobilenetv3.pt'
prediction=predict(ROOT/rows[0]['path'],checkpoint)
delta=abs(prediction['estimated_progress']-rows[0]['prediction'])
assert delta<1e-5,(delta,prediction,rows[0])
assert prediction['can_advance'] is False
report={'heldout_count':len(rows),'recomputed_mae':mae,'sequence_overlap':False,
        'checkpoint_single_image_delta':delta,'approval_enabled':False,
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'checks':'passed'}
(OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
