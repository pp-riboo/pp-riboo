"""Validate human capture JSONL and split whole capture sessions 70/15/15.

This prepares data. It does not claim that a model has been trained or validated.
Usage: python research/validate_dataset.py dataset/manifest.jsonl --out dataset/splits
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'capture'))
from toolkit import dataset_path, normalized_photo, pixel_digest, validate_records


def validate(records: list[dict], root: Path) -> None:
    if not records:
        raise ValueError('No dataset records')
    if any(r.get('schema_version') == 2 for r in records):
        validate_records(records, root)
        return
    ids, hashes, pixels = set(), set(), set()
    required = {'sample_id','work_id','category','step_id','capture_session_id','image_path',
                'source_type','correctness','view','label_status','license','attribution','errors'}
    for number, r in enumerate(records,1):
        missing = required-set(r)
        if missing: raise ValueError(f'row {number}: missing {sorted(missing)}')
        for key in required-{'errors'}:
            if not isinstance(r[key],str) or not r[key].strip():
                raise ValueError(f'row {number}: {key} must be nonempty text')
        if r['sample_id'] in ids: raise ValueError(f'row {number}: duplicate sample_id')
        ids.add(r['sample_id'])
        for key, allowed in {
            'category':{'origami','lego'}, 'source_type':{'real_capture','synthetic','external'},
            'correctness':{'normal','error','unknown'},
            'label_status':{'reviewed','pending'},
            'view':{'top','front','left','right','back','oblique','other'},
        }.items():
            if r[key] not in allowed: raise ValueError(f'row {number}: invalid {key}')
        path = dataset_path(root, r['image_path'])
        if not path.is_relative_to(root.resolve()): raise ValueError(f'row {number}: image escapes dataset')
        if not path.is_file(): raise ValueError(f'row {number}: image missing: {r["image_path"]}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes: raise ValueError(f'row {number}: duplicate image bytes; deduplicate first')
        hashes.add(digest)
        if r.get('sha256',digest) != digest: raise ValueError(f'row {number}: sha256 mismatch')
        r['sha256'] = digest
        normalized_photo(path)
        decoded = pixel_digest(path)
        if decoded in pixels: raise ValueError(f'row {number}: duplicate decoded image pixels')
        pixels.add(decoded)
        if not isinstance(r['errors'],list): raise ValueError(f'row {number}: errors must be array')
        if r['correctness'] in {'normal','unknown'} and r['errors']: raise ValueError(f'row {number}: normal/unknown has error boxes')
        if r['correctness']=='error' and not r['errors']: raise ValueError(f'row {number}: error needs localization')
        for error in r['errors']:
            if not isinstance(error,dict): raise ValueError(f'row {number}: error must be an object')
            if not error.get('code'): raise ValueError(f'row {number}: error code missing')
            bbox=error.get('bbox',{})
            if set(bbox) != {'x','y','width','height'}: raise ValueError(f'row {number}: invalid bbox keys')
            if any(isinstance(v,bool) or not isinstance(v,(float,int)) for v in bbox.values()):
                raise ValueError(f'row {number}: bbox must be numbers')
            x,y,w,h=(bbox[k] for k in ('x','y','width','height'))
            if not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1 and x+w<=1 and y+h<=1):
                raise ValueError(f'row {number}: bbox must be normalized top-left xywh inside image')


def split_records(records:list[dict], seed:int=20261127) -> tuple[dict,list[str]]:
    if not records or any(r['label_status']!='reviewed' or r['correctness'] not in {'normal','error'} for r in records):
        raise ValueError('Supervised splitting requires reviewed normal/error records; use capture/toolkit.py to separate pending/unknown data')
    # Connected capture/build/attempt identities stay together even if a build
    # was recorded under several session names.
    sessions=sorted({r['capture_session_id'] for r in records}); parent={s:s for s in sessions}
    def find(s):
        while parent[s]!=s:
            parent[s]=parent[parent[s]];s=parent[s]
        return s
    linked={}
    for r in records:
        sid=r['capture_session_id']
        for field in ['physical_build_id','attempt_id']:
            value=r.get(field)
            if not value:continue
            key=(field,value)
            if key in linked:parent[find(sid)]=find(linked[key])
            else:linked[key]=sid
    roots=sorted({find(s) for s in sessions});warnings=[]
    if any('assigned_split' in r for r in records):
        owners={}
        for r in records:
            split=r.get('assigned_split');group=find(r['capture_session_id'])
            if split not in {'train','val','test'}:raise ValueError('All rows must retain a valid preassigned split')
            if group in owners and owners[group]!=split:raise ValueError('Data leakage: linked session/build/attempt crosses assigned splits')
            owners[group]=split
        warnings.append('Existing assigned_split preserved; no rerandomization performed.')
    else:
        if len(roots)<3:raise ValueError('Need at least 3 independent capture/build groups, preferably 10+ per work')
        random.Random(seed).shuffle(roots)
        nval=max(1,round(len(roots)*.15));ntest=max(1,round(len(roots)*.15));ntrain=len(roots)-nval-ntest
        owners={g:s for s,items in [('train',roots[:ntrain]),('val',roots[ntrain:ntrain+nval]),('test',roots[ntrain+nval:])] for g in items}
    outputs={s:[{**r,'assigned_split':s} for r in records if owners[find(r['capture_session_id'])]==s] for s in ['train','val','test']}
    if len(sessions)<10: warnings.append('Fewer than 10 capture sessions: ratio is only approximate; collect more.')
    all_labels={(r['work_id'],r['step_id'],r['correctness']) for r in records}
    for split,rows in outputs.items():
        labels={(r['work_id'],r['step_id'],r['correctness']) for r in rows}
        missing=sorted(all_labels-labels)
        if missing: warnings.append(f'{split}: missing labels {missing}; do not report full-coverage evaluation.')
    if any(r['source_type']!='real_capture' for r in records):
        warnings.append('Contains external/synthetic sources. Report domain metrics separately; keep real-device holdout.')
    return outputs,warnings


def export_dataset(records, root, out, seed=20261127):
    validate(records, root)
    splits,warnings=split_records(records,seed)
    out=out.resolve()
    if out==PROJECT_ROOT or not out.is_relative_to(PROJECT_ROOT):
        raise ValueError('Output must stay inside this project')
    if out.exists():raise ValueError('Refusing to overwrite an existing exported dataset')
    out.mkdir(parents=True)
    for name,items in splits.items():
        for row in items:
            target=dataset_path(out,row['image_path']);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(dataset_path(root,row['image_path']),target)
        (out/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items),encoding='utf-8')
    return splits,warnings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20261127)
    args=parser.parse_args()
    rows=[json.loads(line) for line in args.manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
    splits,warnings=export_dataset(rows,args.manifest.parent,args.out,args.seed)
    report={'seed':args.seed,'samples':len(rows),'sessions':len({r['capture_session_id'] for r in rows}),
            'counts':{k:len(v) for k,v in splits.items()},'warnings':warnings,
            'label_counts':dict(Counter(f"{r['work_id']}/{r['step_id']}/{r['correctness']}" for r in rows))}
    (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
