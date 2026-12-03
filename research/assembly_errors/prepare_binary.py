"""Build a label-coverage checked participant split for binary error recognition.
Subtype labels are retained for diagnostics, never predicted as four supported types.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import random

ROOT=Path(__file__).resolve().parent
SEED=20261127

def main():
    source=json.loads((ROOT/'prepared/deduplicated.json').read_text())
    for r in source:
        if hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError('Image changed after data preparation')
        r['label']=0 if r['source_error_category']==0 else 1
    participants=sorted({r['participant'] for r in source})
    rng=random.Random(SEED);selected=None
    for attempt in range(20000):
        shuffled=participants.copy();rng.shuffle(shuffled)
        groups={'train':set(shuffled[:19]),'val':set(shuffled[19:23]),'test':set(shuffled[23:])}
        supported=set(range(1,23))
        for members in groups.values():
            normals={r['expected_state_id'] for r in source if r['participant'] in members and r['label']==0}
            errors={r['expected_state_id'] for r in source if r['participant'] in members and r['label']==1}
            supported&=normals&errors
        if len(supported)<2:continue
        counts={s:Counter(r['label'] for r in source if r['participant'] in members and r['expected_state_id'] in supported) for s,members in groups.items()}
        types={s:{r['source_error_category'] for r in source if r['participant'] in members and r['expected_state_id'] in supported and r['label']==1} for s,members in groups.items()}
        if all(all(counts[s][k]>=n for k in [0,1]) for s,n in [('train',40),('val',10),('test',10)]) and all(len(v)>=2 for v in types.values()):
            selected=groups;break
    if selected is None:raise ValueError('No fair binary split available')
    rows=[];excluded=[]
    for r in source:
        r['split']=next(s for s,members in selected.items() if r['participant'] in members)
        (rows if r['expected_state_id'] in supported else excluded).append(r)
    counts={s:dict(Counter('normal' if r['label']==0 else 'assembly_error' for r in rows if r['split']==s)) for s in selected}
    state_counts={s:{str(state):dict(Counter('normal' if r['label']==0 else 'assembly_error' for r in rows if r['split']==s and r['expected_state_id']==state)) for state in sorted(supported)} for s in selected}
    assert all(all(set(counts)=={'normal','assembly_error'} for counts in states.values()) for states in state_counts.values())
    report={'seed':SEED,'supported_state_ids':sorted(supported),'classes':['normal','assembly_error'],
        'participants':{s:sorted(v) for s,v in selected.items()},'counts':counts,'state_counts':state_counts,
        'subtype_counts':{s:dict(Counter(r['source_error_category'] for r in rows if r['split']==s and r['label']==1)) for s in selected},
        'normal_state_coverage_missing':{s:[] for s in selected},'label_only_split_attempt':attempt+1,
        'excluded_unsupported_state_records':len(excluded),'excluded_state_counts':dict(Counter(r['expected_state_id'] for r in excluded)),
        'notes':['Custom participant-disjoint range-sampled subset, not the official benchmark.',
        'Every supported expected state has both normal and error real examples in train/val/test.',
        'Participant assignment chosen from labels only before any training or metric evaluation.',
        'Original images were globally pixel-deduplicated and within-recording near-duplicates removed.',
        'Subtypes are diagnostic only: insufficient independent groups to claim four-type classification.',
        'No image localization target is trained; original bbox denotes the assembly, not the erroneous part.']}
    out=ROOT/'prepared';(out/'records.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'excluded-unsupported-state-records.json').write_text(json.dumps(excluded,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
