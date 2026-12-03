"""Prepare and deduplicate real-image assembly-error source data.

The original benchmark error split is not reused: normal and error images can
come from the same recording. Participants, rather than frames, are assigned.
"""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
from PIL import Image

ROOT=Path(__file__).resolve().parent
ERROR_MAP={1:1,3:2,4:3,2:-1}


def dhash(image):
    im=image.convert('L').resize((9,8));pixels=list(im.get_flattened_data())
    value=0
    for y in range(8):
        for x in range(8):value=(value<<1)|(pixels[y*9+x]>pixels[y*9+x+1])
    return value


def main():
    normal=json.loads((ROOT/'normal-sample-manifest.json').read_text())
    errors=json.loads((ROOT/'assembly_states_errors.tar.labels.json').read_text())
    rows=[]
    for r in normal:
        a=r['annotation'];rec=a['recs']
        rows.append({'path':r['path'],'recording':rec,'participant':rec[:2],
            'expected_state_id':int(a['labels']),'label':0,'source_error_category':0,
            'source':'IndustReal real normal frame','original_archive':r['original_archive'],
            'original_file':r['original_file'],'bbox':a['bbox']})
    for i,name in enumerate(errors['images']):
        if errors['clean'][i]!=1:continue
        rec=name.rsplit('_',1)[0]
        rows.append({'path':f'images/errors/{name}','recording':rec,'participant':rec[:2],
            'expected_state_id':int(errors['intended'][i]),'label':ERROR_MAP[errors['error_cat'][i]],
            'source_error_category':errors['error_cat'][i],'source':'IndustReal real error frame',
            'original_archive':'assembly_states_errors.tar','original_file':name,'bbox':errors['bbox'][i]})
    # Never train expected states having no normal comparison example.
    normal_states={r['expected_state_id'] for r in rows if r['label']==0}
    error_states={r['expected_state_id'] for r in rows if r['label']>0}
    supported=sorted(normal_states&error_states)
    rows=[r for r in rows if r['expected_state_id'] in supported]
    counts_before=Counter(r['label'] for r in rows)
    # Exact pixel duplicates (including re-encoded identical images) are removed globally.
    # Near-duplicate pruning occurs only within the same recording/state/label.
    seen=set();previous=defaultdict(list);kept=[];exact_removed=near_removed=0
    for r in sorted(rows,key=lambda r:r['path']):
        path=ROOT/r['path']
        with Image.open(path) as image:
            image=image.convert('RGB')
            pixel_hash=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
            perceptual=dhash(image)
        if pixel_hash in seen:exact_removed+=1;continue
        seen.add(pixel_hash)
        group=(r['recording'],r['expected_state_id'],r['label'])
        if any((perceptual^x).bit_count()<=2 for x in previous[group]):near_removed+=1;continue
        previous[group].append(perceptual)
        r['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        r['pixel_sha256']=pixel_hash;r['dhash']=f'{perceptual:016x}'
        kept.append(r)
    out=ROOT/'prepared';out.mkdir(exist_ok=True)
    (out/'deduplicated.json').write_text(json.dumps(kept,indent=2),encoding='utf-8')
    print('retained',dict(Counter(r['label'] for r in kept)),flush=True)
    report={'counts_before_dedup':dict(counts_before),
        'exact_pixel_duplicates_removed':exact_removed,
        'within_recording_dhash_le2_removed':near_removed,
        'retained_records':len(kept),
        'note':'Run prepare_binary.py next; subtype group coverage is insufficient for four-class evaluation.'}
    (out/'dedup-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
