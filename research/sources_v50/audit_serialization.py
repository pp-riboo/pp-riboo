"""CPU source/protocol review of the preparation JSON-serialization repair."""
import ast
import json
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from generic_data import HERE, RESEARCH, sha


def main():
    method = RESEARCH/'target_v50'
    saved = method/'prepare-attempt-1'
    old = (saved/'prepare50.py').read_text(encoding='utf-8')
    new = (method/'prepare50.py').read_text(encoding='utf-8')
    before = "boxes=[p['box'] for p in props]"
    after = "boxes=[np.asarray(p['box'],dtype=float).tolist() for p in props]"
    lock = json.loads((saved/'source-lock.json').read_text(encoding='utf-8'))
    scene_audit = json.loads((HERE/'scene-audit.json').read_text(encoding='utf-8'))
    old_common = ast.parse((saved/'common50.py').read_text(encoding='utf-8'))
    new_common = ast.parse((method/'common50.py').read_text(encoding='utf-8'))
    helper = [n for n in new_common.body if isinstance(n, ast.FunctionDef) and n.name == 'write']
    assert len(helper) == 1
    without_helper = ast.Module(body=[n for n in new_common.body if n is not helper[0]], type_ignores=[])
    checks = dict(
        saved_source_matches_original_lock=sha(saved/'prepare50.py') == lock['source_hashes']['prepare50.py'],
        only_expected_serialization_line_changed=old.count(before) == 1 and new == old.replace(before, after),
        unchanged_scene_generator=sha(method/'scenes50.py') == scene_audit['scene_source_sha256'],
        unchanged_sampling_protocol=sha(method/'protocol.json') == sha(saved/'protocol.json'),
        unchanged_generic_source=sha(method/'generic-source.json') == sha(saved/'generic-source.json'),
        saved_common_matches_original_lock=sha(saved/'common50.py') == lock['source_hashes']['common50.py'],
        only_json_write_helper_added_to_common=ast.dump(old_common) == ast.dump(without_helper))
    for name, digest in lock['source_hashes'].items():
        if name not in ['prepare50.py', 'common50.py']:
            checks['unchanged_other_source:' + name] = sha(method/name) == digest
    ast.parse(new)
    samples = [dict(box=[np.int64(1), np.int64(5), np.int64(255), np.int64(256)]),
               dict(box=np.array([1.25, 3.5, 128.75, 255.], dtype=np.float32))]
    converted = [np.asarray(p['box'], dtype=float).tolist() for p in samples]
    encoded = json.loads(json.dumps(converted, allow_nan=False))
    checks['integer_and_fractional_coordinates_unchanged'] = all(
        np.array_equal(np.asarray(p['box']), np.asarray(out)) for p, out in zip(samples, encoded))
    checks['json_serializable_finite_numbers'] = all(isinstance(v, float) for row in encoded for v in row)
    namespace = dict(np=np, json=json, Path=Path)
    exec(compile(ast.Module(body=helper, type_ignores=[]), '<audited-json-helper>', 'exec'), namespace)
    with TemporaryDirectory(prefix='serializer-probe-', dir=HERE) as temporary:
        output = Path(temporary)/'numbers.json'
        namespace['write'](output, dict(value=np.int64(9), vector=np.array([1., 2.5]), flag=np.bool_(True)))
        checks['json_helper_preserves_numpy_values'] = json.loads(output.read_text(encoding='utf-8')) == dict(value=9, vector=[1., 2.5], flag=True)
        try:
            namespace['write'](output, dict(value=np.float64(float('nan'))))
        except ValueError:
            checks['json_helper_rejects_nonfinite'] = True
        else:
            checks['json_helper_rejects_nonfinite'] = False
    report = dict(checks=checks, all_checks_passed=all(checks.values()),
                  original_prepare_sha256=sha(saved/'prepare50.py'),
                  repaired_prepare_sha256=sha(method/'prepare50.py'),
                  original_common_sha256=sha(saved/'common50.py'),
                  repaired_common_sha256=sha(method/'common50.py'),
                  sampling_protocol_sha256=sha(method/'protocol.json'),
                  scene_generator_sha256=sha(method/'scenes50.py'),
                  source_change_scope='Explicit Python float proposal boxes plus numpy-aware finite-only JSON write helper; no algorithm change',
                  previous_failure='JSON serialization of numpy int64 after 980 prepared scenes; before model training/data freeze',
                  real_images_read=False, gpu_executed=False, full_mask_audit_repeated=False,
                  test_images_or_answers_read=False, model_or_gate_changed_by_this_audit=False)
    (HERE/'serialization-audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert report['all_checks_passed'], [name for name, passed in checks.items() if not passed]
    print(json.dumps(dict(checks=len(checks), all_passed=True,
                          source_change='serialization only', scene_generator_unchanged=True)))


if __name__ == '__main__':
    main()
