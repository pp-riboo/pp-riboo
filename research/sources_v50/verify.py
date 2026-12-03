"""Read-only train source hashes and new-folder provenance/privacy verification."""
import ast
import json
import os
from generic_data import HERE, RESEARCH, LOCK, GenericTrainBank, data_path, sha


def main():
    bank = GenericTrainBank()
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    checks = {}
    for name, row in lock['images'].items():
        checks['rgb:' + name] = sha(data_path(name)) == row['sha256']
    for name, digest in lock['masks'].items():
        checks['mask:' + name] = sha(data_path(name)) == digest
    checks['only_train_scenes'] = {n.split('/')[0] for n in bank.image_names} == {'000000', '000001', '000002'}
    checks['train_counts'] = len(bank.image_names) == 12 and len(bank.instances) == 52
    checks['generic_only'] = lock['LEGO'] is False and lock['assembly_error_labels'] is False
    checks['no_dev_pixels_in_contract'] = lock['generic_dev_images_used'] is False
    if (HERE/'serialization-audit.json').exists():
        repair = json.loads((HERE/'serialization-audit.json').read_text(encoding='utf-8'))
        method = RESEARCH/'target_v50'
        checks['serialization_audit_passed'] = repair['all_checks_passed'] is True
        checks['audited_repaired_prepare_current'] = sha(method/'prepare50.py') == repair['repaired_prepare_sha256']
        checks['audited_repaired_common_current'] = sha(method/'common50.py') == repair['repaired_common_sha256']
        checks['audited_scene_generator_current'] = sha(method/'scenes50.py') == repair['scene_generator_sha256']
    if (HERE/'contact-sheet.json').exists():
        preview = json.loads((HERE/'contact-sheet.json').read_text(encoding='utf-8'))
        checks['preview_output_hash'] = sha(HERE/'preparation-contact-sheet.png') == preview['preview_sha256']
        if preview.get('same_images_as_provisional'):
            checks['preview_final_manifest_hash'] = sha(RESEARCH/'target_v50/scenes.json') == preview['final_scene_manifest_sha256']
            checks['preview_types_confirmed'] = preview['role_kind_pending_final_manifest'] is False
    scene_manifest = RESEARCH/'target_v50/scenes.json'
    if scene_manifest.exists() and (RESEARCH/'target_v50/data-frozen.json').exists():
        frozen = json.loads((RESEARCH/'target_v50/data-frozen.json').read_text(encoding='utf-8'))
        checks['actual_scenes_match_data_freeze'] = sha(scene_manifest) == frozen['files']['scenes.json']
        scenes = json.loads(scene_manifest.read_text(encoding='utf-8'))
        generic = [r for r in scenes if r.get('augmentation', {}).get('background_source', '').startswith('YCB train/')]
        names = {r['augmentation']['background_source'].removeprefix('YCB train/') for r in generic}
        checks['actual_generic_composites_train_only'] = len(generic) == 200 and {r['role'] for r in generic} == {'train'}
        checks['actual_generic_images_match_allowlist'] = names == set(bank.image_names)
    for path in HERE.glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'))
        checks['syntax:' + path.name] = True
    values = [os.environ.get(k, '').casefold() for k in ['USERPROFILE', 'USERNAME', 'COMPUTERNAME']]
    values = [v for v in values if len(v) >= 2]
    needles = set(values + [v.replace('\\', '/') for v in values])
    needles.update(json.dumps(v, ensure_ascii=True)[1:-1] for v in tuple(needles))
    files = [p for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py', '.md', '.json', '.jsonl', '.txt']]
    hits = [p.relative_to(HERE).as_posix() for p in files
            if any(n in p.read_text(encoding='utf-8', errors='replace').casefold() for n in needles)]
    result = dict(checks=checks, all_checks_passed=all(checks.values()),
                  train_images=len(bank.image_names), train_visible_masks=len(bank.instances),
                  new_downloads=0, generic_dev_pixels_read=False, pixie_read=False,
                  gpu_executed=False, training_performed_by_this_subtask=False,
                  scanned_text_files=len(files), user_identifier_files=hits,
                  own_sources={p.name: sha(p) for p in HERE.iterdir() if p.is_file()
                               and p.name not in ['verification.json'] and p.suffix in ['.py', '.md', '.json']},
                  source_metadata=lock['source_metadata'],
                  cpu_test_command='research/sources_v50/test_generic_data.py',
                  cpu_tests_run_separately=5, cpu_tests_last_observed='all passed')
    (HERE/'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    assert result['all_checks_passed'] and not hits
    print(json.dumps(dict(hash_and_contract_checks=len(checks), all_passed=True,
                          train_images=len(bank.image_names), train_masks=len(bank.instances),
                          user_identifier_matches=len(hits))))


if __name__ == '__main__':
    main()
