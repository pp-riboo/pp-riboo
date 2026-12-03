"""CPU integrity and subset checks for the posthoc EXIF-display experiment."""
from pathlib import Path
import json,os
import numpy as np
from PIL import Image
from preprocess import HERE,RESEARCH,read,write,sha,pixel_sha,validate_protocol


def main():
    protocol,protocol_lock=validate_protocol();checks={}
    lock=read(HERE/'predictions-frozen.json')
    for name,digest in lock['files'].items():checks['prediction:'+name]=sha(HERE/name)==digest
    scoring=read(HERE/'evaluation-frozen.json')
    checks['score_prediction_link']=sha(HERE/'predictions-frozen.json')==scoring['prediction_freeze_sha256']
    for name,digest in scoring['files'].items():checks['evaluation:'+name]=sha(HERE/name)==digest
    for name,digest in protocol['immutable_inputs'].items():checks['fixed:'+name]=sha(RESEARCH/name)==digest
    for name,digest in read(HERE/'inference-inputs.json')['files'].items():checks['input:'+name]=sha(RESEARCH/name)==digest
    acquisition=read(HERE/'acquisition.json');rows=acquisition['rows']
    checks['cases']=len(rows)==112 and {r['id'] for r in rows}=={r['id'] for r in protocol['cases']}
    checks['budget']=acquisition['network_budget_reserved']<=protocol['network_budget_reserved_cap_bytes']
    checks['protocol_link']=acquisition['protocol_sha256']==protocol_lock['protocol_sha256']
    for row in rows:
        path=(RESEARCH/row['image']).resolve();assert path.is_relative_to(HERE.resolve())
        checks['image:'+row['id']]=sha(path)==row['processed_sha256']
        with Image.open(path) as im:
            rgb=np.asarray(im.convert('RGB'));checks['exif:'+row['id']]=not im.getexif()
        checks['pixels:'+row['id']]=pixel_sha(rgb)==row['pixel_sha256']
        checks['original_blob:'+row['id']]=row['original_blob_verified'] is True
        if row['metadata_orientation_unchanged']:
            checks['unchanged:'+row['id']]=row['processed_pixels_unchanged'] and row['intrinsic_unchanged']
    preds=read(HERE/'predictions.json')['rows'];old={r['id']:r for r in read(RESEARCH/'target_v50_eval/predictions.json')['rows']}
    for row in preds:
        for method in ['v47','v49','v50']:
            origin=row[method+'_pose_origin']
            if origin and origin.startswith('prior_'):
                checks['cache:'+row['id']+':'+method]=bool(row['processed_pixels_unchanged'] and row['intrinsic_unchanged'] and row['pixel_sha256']==row['previous_pixel_sha256'] and np.array_equal(row['intrinsic'],old[row['id']]['intrinsic']))
    comparison=read(HERE/'comparison.json')
    checks['posthoc_flag']=comparison['posthoc_not_independent'] is True and comparison['provider_K_GT_display_convention_verified'] is False
    checks['subset_reproduction']=comparison['orientation_unchanged_metrics_reproduced'] is True
    checks['all_count']=comparison['summary']['all112']['v50']['count']==112
    for row in read(HERE/'answers-used.json'):checks['gt:'+row['id']]=sha(RESEARCH/row['local_path'])==row['sha256']
    for name,digest in read(RESEARCH/'parts_v47_train/preserve.json').items():checks['app:'+name]=sha(RESEARCH.parent/name)==digest
    values=[os.environ.get(k,'').casefold() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']]
    values=[v for v in values if len(v)>=2];patterns=set(values+[v.replace('\\','/') for v in values])
    patterns.update(json.dumps(v,ensure_ascii=True)[1:-1] for v in tuple(patterns))
    files=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.py','.md','.txt','.log']]
    hits=[p.relative_to(HERE).as_posix() for p in files if any(v in p.read_text(encoding='utf-8',errors='replace').casefold() for v in patterns)]
    report=dict(checks=checks,all_checks_passed=all(checks.values()),failed=[k for k,v in checks.items() if not v],
        personal_identifier_files=hits,posthoc_not_independent=True,provider_K_GT_display_convention_verified=False,
        old_primary_overwritten=False,model_training=False,app_applied=False)
    write(HERE/'verification.json',report);assert report['all_checks_passed'] and not hits
    print(json.dumps(dict(checks=len(checks),all_passed=True,personal_identifier_matches=len(hits))))


if __name__=='__main__':main()
