"""Publish only reviewed loose-piece sources and freeze the day-based split."""
from collections import Counter
from pathlib import Path
import hashlib
import json
from PIL import Image, ImageDraw
from inspect_archive import HERE, read_json, write

# Decisions made from visual inspection of RGB, before any model scoring.
EXCLUDED = {'001':'visible hand','006':'many small pieces; cannot confidently exclude joined pieces',
            '007':'many small pieces; cannot confidently exclude joined pieces',
            '008':'uncertain long grey object','010':'many small pieces; cannot confidently exclude joined pieces',
            '015':'many small pieces; cannot confidently exclude joined pieces','021':'text on background'}
HOLDOUT_DAYS = {'20201129','20201202'}

def main():
    rows = read_json(HERE/'sample.json')['rows']
    output = {k:[] for k in ['train','holdout']}
    for row in rows:
        key = row['id']
        if int(key)>=24 or key in EXCLUDED:
            continue
        day=Path(row['member']).stem.split('_')[1]
        role='holdout' if day in HOLDOUT_DAYS else 'train'
        path=HERE/row['image']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        with Image.open(path) as im:
            assert not im.getexif()
        output[role].append(dict(id=key,role=role,capture_day=day,verified_loose_only=True,boxes=row['boxes'],
            path=path.relative_to(HERE.parent).as_posix(),sha256=row['sha256'],source_member=row['member'],
            source_sha256=row['source_sha256'],xml_sha256=row['xml_sha256'],
            eligible_requests='known multi-piece assembly absent',assembly_error_label=None))
    assert {r['capture_day'] for r in output['train']}.isdisjoint({r['capture_day'] for r in output['holdout']})
    assert [len(output[k]) for k in ['train','holdout']]==[13,4]
    for role,accepted in output.items():
        write(f'{role}-loose.json',accepted)
    write('split-lock.json',dict(
        files={k:hashlib.sha256((HERE/f'{k}-loose.json').read_bytes()).hexdigest() for k in output},
        counts={k:len(v) for k,v in output.items()},holdout_days=sorted(HOLDOUT_DAYS),
        approved_before_model_use=True,holdout_for_postfreeze_absence_only=True,
        same_dataset_different_capture_dates=True,independent_person_or_camera_verified=False,
        excluded_by_review=EXCLUDED,non_clutter_single_frames_reserved=list(range(24,36)),
        annotation='generic lego boxes',target_identity_inferred_from_xml=False))
    sheet=Image.new('RGB',(1000,220*((sum(map(len,output.values()))+4)//5)),'white')
    draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(output['train']+output['holdout']):
        im=Image.open(HERE.parent/row['path']);im.thumbnail((195,198))
        x=i%5*200;y=i//5*220
        sheet.paste(im,(x,y));draw.text((x,y+199),f"{row['id']} | {row['role']}",fill='black')
    sheet.save(HERE/'reviewed-contact.png')
    print({k:len(v) for k,v in output.items()})

if __name__=='__main__':
    main()
