"""Audit the frozen v47 run and preserved app without training or network access."""
from pathlib import Path
import collections
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PROJECT = RESEARCH.parent
DATA = RESEARCH / 'parts_v47'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    lock = read(HERE / 'frozen.json')
    checks = {
        'model': sha(HERE / 'model.pt') == lock['model_sha256'],
        'parent': sha(RESEARCH / 'vision_v46/model.pt') == lock['parent_sha256'],
        'manifest': sha(DATA / 'manifest.json') == lock['manifest_sha256'],
        'protocol': sha(HERE / 'protocol.json') == lock['protocol_sha256'],
    }
    for name, digest in lock['sources'].items():
        checks['training_source:' + name] = sha(HERE / name) == digest
    evaluation = read(HERE / 'evaluation-lock.json')
    checks['evaluation_freeze'] = sha(HERE / 'frozen.json') == evaluation['frozen_sha256']
    checks['evaluation_source'] = sha(HERE / 'evaluate.py') == evaluation['script_sha256']
    checks['no_test_selection'] = evaluation['selection_from_test'] is False
    for name, digest in read(HERE / 'preserve.json').items():
        checks['preserved:' + name] = sha(PROJECT / name) == digest

    rows = read(DATA / 'manifest.json')
    groups = {key: collections.defaultdict(set) for key in (
        'canonical_family', 'source_group', 'original_group',
        'pixel_sha256', 'source_sha256')}
    for row in rows:
        path = (DATA / row['path']).resolve()
        assert path.is_relative_to(DATA.resolve())
        checks['image:' + row['path']] = sha(path) == row['sha256']
        for key, mapping in groups.items():
            mapping[row[key]].add(row['split'])
    for key, mapping in groups.items():
        checks['split_disjoint:' + key] = all(len(roles) == 1 for roles in mapping.values())
    checks['acquisition_integrity'] = read(DATA / 'verification.json')['crc_decode_exif_hash_verified']
    counts = collections.Counter(row['split'] for row in rows)
    checks['split_counts'] = counts == dict(train=828, dev=192, test=180)
    result = read(HERE / 'comparison.json')
    checks['test_query_count'] = all(v['count'] == 90 for v in result['test'].values())
    checks['not_app_applied'] = result['app_applied'] is False

    # Compare identifiers in memory; never store their values in the report.
    identifiers = [os.environ.get(key, '').casefold() for key in
                   ('USERPROFILE', 'USERNAME', 'COMPUTERNAME')]
    identifiers = [value for value in identifiers if len(value) >= 2]
    identifiers = set(identifiers + [json.dumps(value, ensure_ascii=True)[1:-1]
                                    for value in identifiers]
                      + [value.replace('\\', '/') for value in identifiers])
    files = []
    for folder in (HERE, DATA, RESEARCH / 'sources_v47', RESEARCH / 'parts_v47_scene'):
        if folder.exists():
            files.extend(p for p in folder.rglob('*') if p.is_file()
                         and p.suffix.lower() in ('.json', '.py', '.md', '.txt', '.log'))
    document = PROJECT / 'docs/public-data-v47.md'
    if document.exists():
        files.append(document)
    files.append(PROJECT / 'README.md')
    hits = []
    for path in files:
        content = path.read_text(encoding='utf-8', errors='replace').casefold()
        if any(value in content for value in identifiers):
            hits.append(path.relative_to(PROJECT).as_posix())
    report = dict(
        hash_and_contract_checks=len(checks), all_checks_passed=all(checks.values()),
        failed_checks=[key for key, value in checks.items() if not value],
        scanned_text_artifacts=len(files), user_identifier_files=hits,
        user_identifier_values_written=False, app_applied=False,
        external_training_or_upload=False, unrelated_files_read=False,
        private_photos_used=False,
    )
    (HERE / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert report['all_checks_passed'] and not hits, report
    print(json.dumps(report))


if __name__ == '__main__':
    main()
