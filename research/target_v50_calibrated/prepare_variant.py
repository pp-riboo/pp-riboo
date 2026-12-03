"""Build the explicitly approved selection-only rerun without altering v50 data."""
from pathlib import Path
import json,hashlib

HERE=Path(__file__).resolve().parent;DATA=HERE.parent/'target_v50'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')

assert sha(DATA/'frozen.json')=='50ac92ffd6cafd12c1387d69bcb7ebed86f8914301ca7679c2224074758772b5'
text=(DATA/'train50.py').read_text(encoding='utf-8')
text=text.replace('from common50 import *','from common_calibrated50 import *\nfrom selection50 import top_choice_ap,calibration_gates')
text=text.replace("read(HERE/'data-frozen.json')","read(DATA/'data-frozen.json')")
text=text.replace("sha(HERE/n)==d","sha(DATA/n)==d")
anchor="    for n,d in lock['files'].items():assert sha(DATA/n)==d"
assert anchor in text
text=text.replace(anchor,"    newlock=read(HERE/'source-lock.json')\n    assert sha(HERE/'protocol.json')==newlock['protocol_sha256'] and sha(DATA/'data-frozen.json')==newlock['data_freeze_sha256']\n    for n,d in newlock['sources'].items():assert sha(HERE/n)==d\n"+anchor)
for name in ['cache-manifest.json','rows.json','scenes.json','banks.pt','replay.pt']:
    text=text.replace("HERE/'"+name+"'","DATA/'"+name+"'")
text=text.replace("(HERE/item['path']).resolve();assert path.is_relative_to(HERE)","(DATA/item['path']).resolve();assert path.is_relative_to(DATA)")
text=text.replace("(HERE/s[pkey]).resolve();assert path.is_relative_to(HERE)","(DATA/s[pkey]).resolve();assert path.is_relative_to(DATA)")
text=text.replace("torch.load(HERE/scenes[row['scene']]['cache']","torch.load(DATA/scenes[row['scene']]['cache']")
old="return dict(raw_correct_rate=raw,raw_correct_by_kind={k:int(sum(v)) for k,v in bykind.items()},good_candidate_available=sum(max(r['quality'],default=0)>=.5 for r in records),target_present_without_good_candidate=sum(r['present'] and max(r['quality'],default=0)<.5 for r in records),absent_max_mean=float(absent),selection_objective=float(raw-.5*absent),bce=float(np.mean(losses)),at_half=measure(records,predictions,.5)),predictions"
new="return dict(raw_correct_rate=raw,raw_correct_by_kind={k:int(sum(v)) for k,v in bykind.items()},good_candidate_available=sum(max(r['quality'],default=0)>=.5 for r in records),target_present_without_good_candidate=sum(r['present'] and max(r['quality'],default=0)<.5 for r in records),absent_max_mean=float(absent),bce=float(np.mean(losses)),at_half=measure(records,predictions,.5),**top_choice_ap(records,predictions)),predictions"
assert old in text;text=text.replace(old,new)
text=text.replace("key=(metrics['selection_objective'],-metrics['bce'])","key=(metrics['selection_objective'],metrics['top_choice_ap'],-metrics['bce'])")
anchor="        if best is None or key>best:best=key;torch.save(dict(state=snap(model),head=snap(head),epoch=epoch,selection=metrics),HERE/'model.pt')"
assert anchor in text;text=text.replace(anchor,"        (HERE/'epochs').mkdir(exist_ok=True)\n        torch.save(dict(state=snap(model),head=snap(head),epoch=epoch,selection=metrics),HERE/'epochs'/f'epoch-{epoch}.pt')\n"+anchor)
text=text.replace("for gate in protocol['calibration_gates']:","for gate in calibration_gates(calibration_scores):")
text=text.replace("(r['objective'],r['correct'],-r['wrong'])","(r['objective'],r['correct'],r['gate'])")
text=text.replace("sha(HERE/'data-frozen.json')","sha(DATA/'data-frozen.json')")
text=text.replace("data_freeze_sha256=sha(DATA/'data-frozen.json')","data_freeze_path='target_v50/data-frozen.json',data_freeze_sha256=sha(DATA/'data-frozen.json'),original_freeze_sha256=sha(DATA/'frozen.json'),protocol_sha256=sha(HERE/'protocol.json'),source_lock_sha256=sha(HERE/'source-lock.json')")
(HERE/'train50.py').write_text(text,encoding='utf-8')
text=(DATA/'runtime50.py').read_text(encoding='utf-8').replace('from common50 import *','from common_calibrated50 import *')
(HERE/'runtime50.py').write_text(text,encoding='utf-8')
protocol=read(DATA/'protocol.json');protocol.pop('calibration_gates')
protocol.update(variant='same training trajectory; repaired selection and calibration before any test',data_freeze_path='target_v50/data-frozen.json',data_freeze_sha256=sha(DATA/'data-frozen.json'),original_freeze_sha256=sha(DATA/'frozen.json'),checkpoint_selection='top-choice tie-aware AP times raw correct/present_count; ties higher AP then lower BCE',calibration_gates='distinct maximum sigmoid score midpoints plus 0 and 1.000001',calibration_objective='correct-2*wrong; ties correct then larger gate; standalone sigmoid no fallback',save_all_epoch_checkpoints=True)
write(HERE/'protocol.json',protocol)
write(HERE/'source-lock.json',dict(sources={n:sha(HERE/n) for n in ['common_calibrated50.py','selection50.py','train50.py','runtime50.py']},data_freeze_sha256=sha(DATA/'data-frozen.json'),original_freeze_sha256=sha(DATA/'frozen.json'),protocol_sha256=sha(HERE/'protocol.json'),test_images_read=False,test_answers_read=False))
print('calibrated protocol and source fixed before GPU')
