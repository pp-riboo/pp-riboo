"""Calibrate two acceptance logics on the existing 10 calibration objects only.

No training, epoch selection, test RGB, or test answers are used. The frozen v48
weights and all original artifacts remain unchanged.
"""
from pathlib import Path
import sys
import json
import os
import hashlib
import time

POLICYROOT = Path(__file__).resolve().parent
RESEARCH = POLICYROOT.parent
PARENT = RESEARCH / 'target_v48'
sys.path.insert(0, str(PARENT))
import runtime48 as runtime

torch, np = runtime.torch, runtime.np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(name, value):
    (POLICYROOT / name).write_text(json.dumps(value, indent=2), encoding='utf-8')


def measure(rows, cache, probabilities, gate, require_none_winner):
    result = dict(count=len(rows), correct=0, wrong=0, absent_accepted=0,
                  abstained=0, real_iou=0., per_kind={})
    real = []
    for i, row in enumerate(rows):
        start, end = row['start'], row['end']
        values = probabilities[i, :end-start]
        choice = int(values.argmax()) if len(values) else None
        accepted = choice is not None and values[choice] >= gate
        if accepted and require_none_winner:
            accepted = values[choice] > probabilities[i, -1]
        quality = float(cache['quality'][start+choice]) if accepted else 0.
        correct, wrong = quality >= .5, bool(accepted and quality < .5)
        result['correct'] += int(correct)
        result['wrong'] += int(wrong)
        result['absent_accepted'] += int(accepted and not row['present'])
        result['abstained'] += int(not accepted)
        if row['kind'] == 'real':
            real.append(quality)
        details = result['per_kind'].setdefault(row['kind'],
                    dict(count=0, correct=0, wrong=0, abstained=0))
        details['count'] += 1
        details['correct'] += int(correct)
        details['wrong'] += int(wrong)
        details['abstained'] += int(not accepted)
    result['real_iou'] = float(np.mean(real))
    return result


def main():
    assert not (POLICYROOT / 'frozen.json').exists()
    runtime.setup(4805)
    started = time.monotonic()
    lock = read(PARENT / 'frozen.json')
    manifest = read(PARENT / 'manifest.json')
    source_protocol = read(PARENT / 'protocol.json')
    original = read(PARENT / 'development.json')
    assert sha(PARENT / 'manifest.json') == lock['manifest_sha256']
    assert sha(PARENT / 'protocol.json') == lock['protocol_sha256']
    assert sha(PARENT / 'development.json') == lock['development_sha256']
    assert sha(PARENT / 'data.pt') == manifest['cache_sha256']
    for name, digest in lock['sources'].items():
        assert sha(PARENT / name) == digest
    selection_path = RESEARCH / 'target_v48_eval/selection-frozen.json'
    assert sha(selection_path) == lock['selection_sha256']
    models = []
    for row in lock['models']:
        assert sha(PARENT / row['path']) == row['sha256']
        models.append(dict(path='target_v48/' + row['path'], sha256=row['sha256'],
                           selected_epoch=row['selected_epoch'], seed=row['seed']))
    parent_files = ['frozen.json', 'manifest.json', 'protocol.json', 'development.json',
                    'data.pt'] + list(lock['sources']) + [r['path'] for r in lock['models']]
    preserved = {name: sha(PARENT / name) for name in parent_files}
    rows = [row for row in manifest['rows'] if row['role'] == 'calibration']
    sequences = sorted({row['source_sequence'] for row in rows})
    assert len(sequences) == 10 and all(source_protocol['development_roles'][s] == 'calibration'
                                       for s in sequences)
    assert all(source_protocol['development_roles'][row['target']] == 'calibration' for row in rows)
    protocol = dict(
        train_freeze_sha256=sha(PARENT / 'frozen.json'), models=models,
        selection_freeze_sha256=sha(selection_path), calibration_objects=sequences,
        calibration_rows=len(rows), gate_grid=source_protocol['gate_grid'],
        acceptance_logics=[True, False], fixed_weights=True,
        no_epoch_selection=True, test_images_read=False, test_answers_read=False,
        constraints='correct>=0.95*v47; real_iou>=v47-.03; wrong<=v47; absent<=v47',
        objective='correct - 2*wrong, then correct, then higher gate',
        additional_requirement='new policy must improve real_iou over original frozen v48 policy',
        sources={Path(__file__).name: sha(Path(__file__))}, app_applied=False)
    write('protocol.json', protocol)
    cache = torch.load(PARENT / 'data.pt', weights_only=True, map_location='cpu')
    maximum = max(1, max(row['end']-row['start'] for row in rows))
    features = torch.zeros(len(rows), maximum, runtime.FEATURE_DIM, device='cuda')
    valid = torch.zeros(len(rows), maximum, dtype=torch.bool, device='cuda')
    for i, row in enumerate(rows):
        start, end = row['start'], row['end']
        features[i, :end-start] = cache['features'][start:end].cuda().float()
        valid[i, :end-start] = True
    outputs = []
    with torch.inference_mode():
        for row in lock['models']:
            checkpoint = torch.load(PARENT / row['path'], weights_only=True, map_location='cpu')
            model = runtime.ChoiceNet(checkpoint['dimension']).cuda().eval()
            model.load_state_dict(checkpoint['state'])
            predicted = []
            for ids in torch.arange(len(rows), device='cuda').split(128):
                logits, _ = model(features[ids])
                predicted.append(runtime.scene_probabilities(logits, valid[ids]).cpu().numpy())
            outputs.append(np.concatenate(predicted))
            del model
    probabilities = np.mean(outputs, axis=0)
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(-1), 1.)
    np.savez_compressed(POLICYROOT / 'calibration-probabilities.npz', probabilities=probabilities)
    reproduced = measure(rows, cache, probabilities, lock['policy']['gate'], True)
    for key in ['count', 'correct', 'wrong', 'absent_accepted', 'abstained']:
        assert reproduced[key] == lock['policy'][key]
    assert np.isclose(reproduced['real_iou'], lock['policy']['real_iou'])
    baseline = original['baseline']
    grid = []
    for require_none in [True, False]:
        for gate in protocol['gate_grid']:
            result = measure(rows, cache, probabilities, gate, require_none)
            passes = (result['correct'] >= .95 * baseline['correct']
                      and result['real_iou'] >= baseline['real_iou']-.03
                      and result['wrong'] <= baseline['wrong']
                      and result['absent_accepted'] <= baseline['absent_accepted'])
            improves = result['real_iou'] > reproduced['real_iou'] + 1e-12
            result.update(gate=gate, require_none_winner=require_none,
                          constraints_satisfied=passes,
                          improves_original_real_iou=improves,
                          eligible=passes and improves,
                          objective=result['correct']-2*result['wrong'])
            grid.append(result)
    eligible = [row for row in grid if row['eligible']]
    winner = max(eligible, key=lambda row: (row['objective'], row['correct'], row['gate'])) if eligible else None
    best_by_logic = {}
    for logic in [True, False]:
        subset = [row for row in grid if row['require_none_winner'] == logic]
        passing = [row for row in subset if row['eligible']]
        best_by_logic[str(logic)] = max(passing or subset,
            key=lambda row: (row['objective'], row['correct'], row['gate']))
    selected_policy = (dict(gate=winner['gate'], require_none_winner=winner['require_none_winner'])
                       if winner else dict(gate=lock['policy']['gate'], require_none_winner=True))
    report = dict(baseline_v47=baseline, original_v48=reproduced,
                  original_policy=dict(gate=lock['policy']['gate'], require_none_winner=True),
                  chosen=winner, selected_policy=selected_policy,
                  constraints_satisfied=bool(eligible), best_by_logic=best_by_logic, grid=grid,
                  changed_weights=False, changed_epochs=False, calibration_only=True,
                  test_images_read=False, test_answers_read=False, app_applied=False,
                  elapsed_seconds=time.monotonic()-started)
    write('development.json', report)
    for name, digest in preserved.items():
        assert sha(PARENT / name) == digest
    write('preserved-parent.json', preserved)
    write('frozen.json', dict(
        train_freeze_sha256=protocol['train_freeze_sha256'], models=models,
        selection_freeze_sha256=protocol['selection_freeze_sha256'],
        source_sha256=sha(Path(__file__)), sources=protocol['sources'],
        policy=selected_policy, constraints_satisfied=bool(eligible),
        selected_new_policy=winner is not None,
        protocol_sha256=sha(POLICYROOT / 'protocol.json'),
        development_sha256=sha(POLICYROOT / 'development.json'),
        probabilities_sha256=sha(POLICYROOT / 'calibration-probabilities.npz'),
        preserved_parent_sha256=sha(POLICYROOT / 'preserved-parent.json'),
        test_images_read=False, test_answers_read=False, app_applied=False))
    print(json.dumps(dict(original=reproduced, selected=winner,
                          constraints_satisfied=bool(eligible), policy=selected_policy)), flush=True)


if __name__ == '__main__':
    main()
