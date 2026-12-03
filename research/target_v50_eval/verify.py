"""Completed fixed evaluation integrity and identifier audit; CPU, no network."""
from pathlib import Path
import hashlib
import json
import os
from PIL import Image

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PROJECT = RESEARCH.parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    checks = {}
    selection_lock = read(HERE/'selection-frozen.json')
    checks['selection'] = sha(HERE/'evaluation-selection.json') == selection_lock['selection_sha256']
    checks['selection_script'] = sha(HERE/'select.py') == selection_lock['script_sha256']
    checks['source_tree'] = sha(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json') == selection_lock['tree_sha256']
    prediction_lock = read(HERE/'predictions-frozen.json')
    for name, digest in prediction_lock['files'].items():
        checks['prediction_freeze:'+name] = sha(HERE/name) == digest
    model_freeze = (RESEARCH/prediction_lock['model_freeze_path']).resolve()
    assert model_freeze.is_relative_to(RESEARCH.resolve())
    assert model_freeze.parent.name in ['target_v50', 'target_v50_calibrated']
    checks['model_freeze'] = sha(model_freeze) == prediction_lock['model_freeze_sha256']
    decision_path = (RESEARCH/prediction_lock['variant_selection_path']).resolve()
    assert decision_path == (RESEARCH/'target_v50/selected.json').resolve()
    checks['variant_selection'] = sha(decision_path) == prediction_lock['variant_selection_sha256']
    decision = read(decision_path)
    checks['variant_selected_before_test'] = decision['selected_before_test'] is True
    checks['variant_matches_inference'] = decision['selected'] == model_freeze.parent.name
    for name, attempt in decision['attempts'].items():
        assert name in ['target_v50', 'target_v50_calibrated']
        checks['variant_attempt:'+name] = sha(RESEARCH/name/'frozen.json') == attempt['freeze_sha256']
    checks['reference_freeze'] = sha(RESEARCH/'proposals_v49_native/frozen.json') == prediction_lock['reference_freeze_sha256']
    checks['model_selection_link'] = read(model_freeze)['evaluation_selection_sha256'] == sha(HERE/'selection-frozen.json')
    evaluation_lock = read(HERE/'evaluation-frozen.json')
    checks['evaluation_prediction_freeze'] = sha(HERE/'predictions-frozen.json') == evaluation_lock['prediction_freeze_sha256']
    for name, digest in evaluation_lock['files'].items():
        checks['evaluation_freeze:'+name] = sha(HERE/name) == digest
    inference = read(HERE/'inference-lock.json')
    checks['inference_model'] = inference['model_freeze_sha256'] == prediction_lock['model_freeze_sha256']
    checks['inference_variant'] = inference['variant_selection_sha256'] == prediction_lock['variant_selection_sha256']
    checks['baseline_predictions'] = sha(RESEARCH/'proposals_v49_eval/predictions.json') == inference['old_predictions_sha256']
    for name, digest in read(HERE/'inference-inputs.json')['files'].items():
        path = (RESEARCH/name).resolve()
        assert path.is_relative_to(RESEARCH.resolve())
        checks['inference_input:'+name] = sha(path) == digest
    acquired = read(HERE/'eval-acquisition.json')
    selection = read(HERE/'evaluation-selection.json')
    checks['acquisition_model'] = acquired['model_freeze_sha256'] == prediction_lock['model_freeze_sha256']
    checks['acquisition_selection'] = acquired['selection_sha256'] == sha(HERE/'evaluation-selection.json')
    checks['byte_limit'] = acquired['original_bytes'] == selection['total_original_bytes'] <= selection['download_cap_bytes']
    checks['fresh_count'] = len(acquired['rows']) == 16
    for row in acquired['rows']:
        path = (RESEARCH/row['image']).resolve()
        assert path.is_relative_to(HERE.resolve())
        checks['image:'+row['id']] = sha(path) == row['processed_sha256']
        with Image.open(path) as image:
            checks['exif:'+row['id']] = not image.getexif()
    for row in read(HERE/'answers-used.json'):
        checks['answer:'+row['id']] = sha(RESEARCH/row['local_path']) == row['sha256']
    for name, digest in read(RESEARCH/'parts_v47_train/preserve.json').items():
        checks['app:'+name] = sha(PROJECT/name) == digest
    comparison = read(HERE/'comparison.json')
    checks['baseline_reproduced'] = comparison['baseline_metrics_reproduced'] is True
    checks['same_expanded_candidates'] = comparison['v49_v50_identical_candidate_lists'] is True
    predictions = read(HERE/'predictions.json')['rows']
    for row in predictions:
        checks['all_rgb:'+row['id']] = sha(RESEARCH/row['image']) == row['image_sha256']
    checks['scopes'] = {scope: sum(r['scope']==scope for r in predictions) for scope in ['previous96','fresh16_v50']} == dict(previous96=96,fresh16_v50=16)
    checks['all_count'] = comparison['summary']['all112']['v50']['count'] == 112
    keys = [os.environ.get(key, '').casefold() for key in ['USERPROFILE', 'USERNAME', 'COMPUTERNAME']]
    keys = [key for key in keys if len(key) >= 2]
    keys = set(keys+[json.dumps(key, ensure_ascii=True)[1:-1] for key in keys]
               +[key.replace('\\', '/') for key in keys])
    paths = [p for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.json', '.py', '.md', '.txt', '.log']]
    hits = [path.relative_to(HERE).as_posix() for path in paths
            if any(key in path.read_text(encoding='utf-8', errors='replace').casefold() for key in keys)]
    report = dict(checks=checks, all_checks_passed=all(checks.values()),
                  user_identifier_files=hits, scanned_text_files=len(paths), app_applied=False)
    (HERE/'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert report['all_checks_passed'] and not hits
    print(json.dumps(dict(hash_checks=len(checks), user_identifier_matches=len(hits))))


if __name__ == '__main__':
    main()
