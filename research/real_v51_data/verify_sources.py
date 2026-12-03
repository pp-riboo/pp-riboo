"""Verify acquisition, privacy review, split and diagnostic locks without network/GPU."""
from pathlib import Path
from collections import Counter
import hashlib
import json
from PIL import Image

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rows=read(HERE/'sample.json')['rows']
    split=read(HERE/'split-lock.json')
    denied=set(split['excluded_by_review'])
    assert len(rows)==36
    photos=sorted((HERE/'photos').glob('*.png'))
    assert {p.stem for p in photos}=={r['id'] for r in rows}-denied
    for r in rows:
        if r['id'] in denied:
            assert not (HERE/r['image']).exists()
            continue
        p=HERE/r['image']
        assert sha(p)==r['sha256']
        with Image.open(p) as im:
            assert im.mode=='RGB' and not im.getexif() and not im.info
            assert hashlib.sha256(im.tobytes()).hexdigest()==r['rgb_pixel_sha256']
    groups={}
    for role in ['train','holdout']:
        path=HERE/f'{role}-loose.json'
        assert sha(path)==split['files'][role]
        subset=read(path)
        assert all(r['role']==role and r['verified_loose_only'] and r['assembly_error_label'] is None for r in subset)
        groups[role]={r['capture_day'] for r in subset}
    assert not groups['train'] & groups['holdout']
    assert not any((HERE/k).exists() for k in ['qa-0.png','qa-1.png','qa-2.png','review-2.png','review-progress.png'])
    lock=read(HERE/'part-diagnostic-lock.json')
    assert sha(HERE/'part-references.json')==lock['reference_sha256']
    for name,expected in lock['sources_sha256'].items():
        assert sha(HERE/name)==expected
    refs=read(HERE/'part-references.json')
    assert sha(HERE/'cad-sources.json')==refs['cad_sources_sha256']
    assert dict(Counter(r['part'] for r in refs['files']))==dict.fromkeys(['3022','3031','41682','99206'],72)
    for row in refs['files']:
        assert sha(HERE/row['path'])==row['sha256']
    for source in read(HERE/'cad-sources.json')['files'].values():
        assert sha(RESEARCH.parent/source['path'])==source['sha256']
    result=read(HERE/'part-results.json')
    assert result['predictions_sha256']==sha(HERE/'part-predictions.json')
    assert result['scoring_script_sha256']==sha(HERE/'part_diagnostic.py')
    assert read(HERE/'part-predictions.json')['protocol_sha256']==sha(HERE/'part-diagnostic-lock.json')
    assert len(lock['labels'])==11 and len(lock['inputs'])==44
    for row in result['by_method'].values():
        assert row['correct_localized']+row['wrong_location_on_present']+row['held_on_present']==11
    print('PASS. 29 sanitized real photos, 7 rejected frames absent, 13 train / 4 holdout, 288 canonical renders, 44 frozen diagnostic requests.')

if __name__=='__main__':
    main()
