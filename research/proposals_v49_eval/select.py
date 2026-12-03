"""Select fresh PIXIE frame identities from metadata, before any image/GT access."""
from pathlib import Path
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
TREE = RESEARCH / 'external_v18/source/PIXIE-dataset-tree.json'
PATTERN = re.compile(r'dataset/model[1-4]/data/[^/\s"\\]+/[^/\s"\\]+\.(?:JPG|jpg|png)')
CAP = 60_000_000


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def main():
    assert not (HERE / 'selection-frozen.json').exists()
    tree = read(TREE)
    used = set()
    evidence = []
    # Read RGB path strings only from related experiment acquisition/selection
    # metadata. Numeric predictions, labels and ground-truth files are not used.
    folders = [
        'external_v18', 'alignment_v19', 'alignment_v20', 'alignment_v21',
        'alignment_v22', 'alignment_v23', 'alignment_v24', 'alignment_v25',
        'resources_v42', 'region_v43', 'region_v44', 'confidence_v45',
        'vision_v46_eval', 'parts_v47_scene', 'target_v48_eval',
    ]
    for folder in folders:
        for path in sorted((RESEARCH / folder).glob('*.json')):
            if any(word in path.name.lower() for word in ['answer', 'comparison', 'diagnosis', 'development']):
                continue
            found = set(PATTERN.findall(path.read_text(encoding='utf-8').replace('\\', '/')))
            if found:
                used.update(found)
                evidence.append(dict(path=path.relative_to(RESEARCH).as_posix(),
                                     sha256=sha(path), rgb_paths=len(found)))
    original_manifest = RESEARCH / 'external_v18/source/pixie-acquisition.json'
    found = set(PATTERN.findall(original_manifest.read_text(encoding='utf-8').replace('\\', '/')))
    used.update(found)
    evidence.append(dict(path=original_manifest.relative_to(RESEARCH).as_posix(),
                         sha256=sha(original_manifest), rgb_paths=len(found)))
    public = RESEARCH / 'external_v18/public/pixie'
    local = {p.relative_to(public).as_posix() for p in (public / 'dataset').rglob('*')
             if p.is_file() and p.suffix.lower() in ['.jpg', '.png'] and '/data/' in p.as_posix()}
    used.update(local)
    records = [r for r in tree['tree'] if r.get('type') == 'blob' and PATTERN.fullmatch(r['path'])]
    index = {r['path']: r for r in records}
    used_blobs = {index[p]['sha'] for p in used if p in index}
    bins = {}
    for model in ['model1', 'model2', 'model3', 'model4']:
        for category in ['color', 'clutter', 'assembly_mistake', 'assembly_mistake_with_clutter']:
            candidates = [r for r in records if r['path'].split('/')[1] == model
                          and re.sub(r'_?\d+$', '', r['path'].split('/')[3]) == category
                          and r['path'] not in used and r['sha'] not in used_blobs]
            assert candidates, (model, category)
            bins[(model, category)] = candidates
    selected = None
    salt = None
    for trial in range(10000):
        proposed = [min(candidates, key=lambda r: hashlib.sha256(
            (f'v49-blind-{trial}:' + r['path']).encode()).hexdigest()) for candidates in bins.values()]
        if sum(r['size'] for r in proposed) <= CAP:
            selected, salt = proposed, trial
            break
    assert selected is not None, 'Metadata-only balanced selection exceeds declared byte limit'
    cases = [dict(id=f'{model}-{category}-v49fresh', model=model, category=category,
                  path=r['path'], blob_sha=r['sha'], size=r['size'])
             for (model, category), r in zip(bins, selected)]
    assert len(cases) == 16 and len({r['blob_sha'] for r in cases}) == 16
    prior48 = {r['path'] for r in read(RESEARCH / 'target_v48_eval/evaluation-selection.json')['fresh_cases']}
    assert not {r['path'] for r in cases} & prior48
    result = dict(
        commit=tree['sha'], fresh_cases=cases, total_original_bytes=sum(r['size'] for r in cases),
        download_cap_bytes=CAP, salt=salt,
        selection='one per product x condition; first SHA256 path salt fitting predeclared byte cap',
        available_after_exclusions={f'{m}/{c}': len(v) for (m, c), v in bins.items()},
        excluded_path_count=len(used), excluded_local_originals=len(local),
        prior_metadata=evidence, excluded_same_blob=True, excluded_v48_fresh=True,
        images_read=False, answers_read=False, performance_used_for_selection=False,
        new_images=True, new_products=False, new_source=False,
        independent_capture_sessions_verified=False, test_only_source=True,
    )
    write(HERE / 'evaluation-selection.json', result)
    write(HERE / 'selection-frozen.json', dict(
        selection_sha256=sha(HERE / 'evaluation-selection.json'),
        script_sha256=sha(Path(__file__)), tree_sha256=sha(TREE),
        image_access_authorized_after_model_freeze_only=True))
    print(json.dumps({key: result[key] for key in ['total_original_bytes', 'salt',
                                                  'available_after_exclusions', 'excluded_path_count']}))


if __name__ == '__main__':
    main()
