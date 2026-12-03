"""Fix eligibility and video-disjoint split before viewing any model scores."""
from pathlib import Path
from collections import Counter
import hashlib, json, random

ROOT=Path(__file__).resolve().parent
SEED=20261127
TASKS=['blacklight','electronics','ion','tsumiki']

def main():
    data=json.loads((ROOT/'metadata.json').read_text())
    retained=[];excluded=[]
    for v in data['videos']:
        if v['task_id'] not in TASKS: continue
        for i,s in enumerate(v['segments']):
            duration=s['endTime']-s['startTime']
            reason=('duration_outside_0.25_30_seconds' if not .25<=duration<=30 else
                    'undefined_instruction' if s['instruction']<0 else
                    'correction_or_ambiguous_other' if set(s['labels'])&{2,5} else None)
            row={'id':f"{v['task_id']}/{v['video_id']}/{i}",'task_id':v['task_id'],
                 'video_id':v['video_id'],'group_id':f"{v['task_id']}/{v['video_id']}",
                 'video_path':f"videos/{v['task_id']}/{v['video_id']}.MP4",'segment_index':i,
                 'start_seconds':s['startTime'],'end_seconds':s['endTime'],'duration_seconds':duration,
                 'context_id':f"{v['task_id']}/{s['instruction']}",'instruction_index':s['instruction'],
                 'instruction_text':data['instructions'][v['task_id']][s['instruction']] if s['instruction']>=0 else None,
                 'source_labels':s['labels'],'source_caption':s['caption'],'label':int(bool(s['labels']))}
            if reason: excluded.append({**row,'excluded_reason':reason})
            else: retained.append(row)
    # All 40 videos are assigned together; eligibility never changes the assignment.
    videos={task:sorted(v['video_id'] for v in data['videos'] if v['task_id']==task) for task in TASKS}
    rng=random.Random(SEED)
    for attempt in range(10000):
        mapping={}
        for task,ids in videos.items():
            ids=ids.copy();rng.shuffle(ids)
            for split,items in [('train',ids[:6]),('val',ids[6:8]),('test',ids[8:])]:
                mapping.update({f'{task}/{v}':split for v in items})
        counts={s:Counter(r['label'] for r in retained if mapping[r['group_id']]==s) for s in ['train','val','test']}
        error_tasks={s:{r['task_id'] for r in retained if mapping[r['group_id']]==s and r['label']==1} for s in counts}
        if all(counts[s][1]>=5 and counts[s][0]>=20 and len(error_tasks[s])>=3 for s in counts): break
    else: raise RuntimeError('Insufficient video-disjoint label coverage')
    for row in retained: row['split']=mapping[row['group_id']]
    context_ids=sorted({r['context_id'] for r in retained if r['split']=='train'})
    # All fixed-test contexts must be covered; do not drop difficult test contexts.
    assert all(r['context_id'] in context_ids for r in retained)
    report={'seed':SEED,'split_search_attempt':attempt,'grouping':'original_video; participant identities unavailable',
            'split_ratios_by_video':[.6,.2,.2],'split_video_counts':dict(Counter(mapping.values())),
            'split_class_counts':{s:dict(c) for s,c in counts.items()},'group_assignment':mapping,
            'retained_segments':len(retained),'excluded_segments':len(excluded),
            'excluded_reasons':dict(Counter(r['excluded_reason'] for r in excluded)),
            'context_ids':context_ids,'classes':['normal','mistake'],
            'rules':'0.25<=annotated duration<=30 seconds; defined instruction; source labels 2/5 excluded; no relabelled progress or correction.',
            'normal_definition':'No execution-mistake labels in this annotated segment; does NOT assert complete object correctness or order correctness.',
            'metadata_sha256':hashlib.sha256((ROOT/'metadata.json').read_bytes()).hexdigest()}
    for name,obj in [('records.json',retained),('excluded.json',excluded),('split.json',report)]:
        (ROOT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['group_assignment','context_ids']},indent=2))

if __name__=='__main__': main()
