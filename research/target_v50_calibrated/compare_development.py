"""Read-only post-freeze development comparison, no model or policy updates."""
from pathlib import Path
import json
from selection50 import top_choice_ap
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'target_v50'
def read(p):return json.loads(p.read_text())
def measure(rows,gate):
    c=w=a=0
    for r in rows:
        s=r['scores'];i=max(range(len(s)),key=s.__getitem__) if s else None
        i=i if i is not None and s[i]>=gate else None
        correct=i is not None and r['quality'][i]>=.5;c+=correct;w+=i is not None and not correct;a+=i is not None and not r['present']
    return dict(correct=c,wrong=w,absent_wrong=a,abstained=len(rows)-c-w)
new=read(HERE/'development.json');previous=read(OLD/'development.json');data={}
for name,folder in [('original',OLD),('revised',HERE)]:
    rows=read(folder/'development-rows.json');data[name]={}
    for role,rr in rows.items():
        data[name][role]=top_choice_ap(rr,[r['scores'] for r in rr])
        data[name][role]['v49_context_top_correct']=sum(bool(r['quality']) and r['quality'][max(range(len(r['quality'])),key=lambda i:r['parent_context_scores'][i])]>=.5 for r in rr)
    data[name]['calibration_final']=measure(rows['calibration'],read(folder/'frozen.json')['policy']['gate'])
data['diagnostic_original_scores_at_revised_gate']=measure(read(OLD/'development-rows.json')['calibration'],new['chosen']['gate'])
data.update(test_read=False,policy_modified=False,app_applied=False)
(HERE/'comparison-development.json').write_text(json.dumps(data,indent=2));print(json.dumps(data))
