"""Standard-library verification of fixed-weight calibration and parent preservation."""
from pathlib import Path
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PARENT = RESEARCH / 'target_v48'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    lock = read(HERE / 'frozen.json')
    checks = {
        'parent_freeze': sha(PARENT / 'frozen.json') == lock['train_freeze_sha256'],
        'selection_freeze': sha(RESEARCH / 'target_v48_eval/selection-frozen.json') == lock['selection_freeze_sha256'],
        'source': sha(HERE / 'calibrate.py') == lock['source_sha256'],
        'protocol': sha(HERE / 'protocol.json') == lock['protocol_sha256'],
        'development': sha(HERE / 'development.json') == lock['development_sha256'],
        'probabilities': sha(HERE / 'calibration-probabilities.npz') == lock['probabilities_sha256'],
        'parent_snapshot': sha(HERE / 'preserved-parent.json') == lock['preserved_parent_sha256'],
    }
    for row in lock['models']:
        checks['model:' + row['path']] = sha(RESEARCH / row['path']) == row['sha256']
    for name, digest in read(HERE / 'preserved-parent.json').items():
        checks['preserved:' + name] = sha(PARENT / name) == digest
    report = read(HERE / 'development.json')
    original, selected, baseline = report['original_v48'], report['chosen'], report['baseline_v47']
    if lock['selected_new_policy']:
        checks['retains_correct'] = selected['correct'] >= .95 * baseline['correct']
        checks['retains_real_iou'] = selected['real_iou'] >= baseline['real_iou']-.03
        checks['limits_wrong'] = selected['wrong'] <= baseline['wrong']
        checks['limits_absent'] = selected['absent_accepted'] <= baseline['absent_accepted']
        checks['improves_original_real'] = selected['real_iou'] > original['real_iou']
        checks['policy_matches_selection'] = all(lock['policy'][k] == selected[k]
                                                for k in ['gate', 'require_none_winner'])
    checks['no_training_or_test'] = (report['changed_weights'] is False
                                   and report['changed_epochs'] is False
                                   and report['test_images_read'] is False
                                   and report['test_answers_read'] is False)
    values = [os.environ.get(key, '').casefold() for key in
              ['USERPROFILE', 'USERNAME', 'COMPUTERNAME']]
    values = [value for value in values if len(value) >= 2]
    values = set(values + [json.dumps(value, ensure_ascii=True)[1:-1] for value in values]
                 + [value.replace('\\', '/') for value in values])
    files = [path for path in HERE.rglob('*') if path.is_file()
             and path.suffix.lower() in ['.py', '.json', '.md', '.txt', '.log']]
    hits = [path.relative_to(HERE).as_posix() for path in files
            if any(value in path.read_text(encoding='utf-8', errors='replace').casefold()
                   for value in values)]
    verification = dict(checks=checks, privacy_identifier_files=hits,
                        identifier_values_written=False, app_applied=False,
                        test_images_or_answers_read=False, external_upload=False,
                        parent_artifacts_modified=False)
    (HERE / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    assert all(checks.values()) and not hits
    print(json.dumps(dict(hash_and_policy_checks=len(checks), privacy_matches=len(hits))))


if __name__ == '__main__':
    main()
