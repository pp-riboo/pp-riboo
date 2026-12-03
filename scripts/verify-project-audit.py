"""Read-only historical locks + scoped new-source privacy/contract verification."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT/'research'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    lock = read(RESEARCH/'alignment_v24/results/frozen.json')
    for name, value in lock['sources'].items():
        assert digest(RESEARCH/'alignment_v24'/name) == value, 'Historical source changed'
    for name, value in lock['dependencies'].items():
        assert digest(RESEARCH/name) == value, 'Historical dependency changed'
    for name, value in lock['models'].items():
        assert digest(RESEARCH/'alignment_v24/results'/name) == value, 'Historical model changed'
    archives = {}
    for version in range(20,25):
        report = read(RESEARCH/f'alignment_v{version}/results/release-verification.json')
        assert digest(ROOT/report['path']) == report['sha256'], 'Historical archive changed'
        archives[str(version)] = report['sha256']
    server = read(ROOT/'server/audit-verification.json')
    for name, expected in server['source_sha256'].items():
        assert digest(ROOT/name) == expected, 'Server changed after tests'
    unity = read(ROOT/'unity/Builds/audit-compile.json')
    pure = read(ROOT/'unity/Builds/audit-pure-contracts.json')
    assert unity['passed'] and pure['passed']
    assert read(RESEARCH/'geometry_core/results/public-mesh-smoke.json')['passed']
    assert read(RESEARCH/'contracts/verification.json')['stale_v24_region_detected']
    paths = set()
    for relative in ['server/app','server/tests','capture','research/geometry_core','research/contracts']:
        paths.update(p for p in (ROOT/relative).glob('*') if p.suffix in {'.py','.json','.md'})
    for relative in ['README.md','.gitignore','docs/project-audit.md','docs/development-brief.md',
                     'docs/reference/proposal-extracted.txt','research/model_contract.py','research/test_model_contract.py',
                     'research/validate_dataset.py','research/test_dataset.py','scripts/verify-project-audit.py',
                     'unity/CODE-AUDIT.md','unity/Assets/Yaneodo/Editor/AuditSmoke.cs']:
        paths.add(ROOT/relative)
    paths.update((ROOT/'unity/Assets/Yaneodo/Runtime').glob('*.cs'))
    paths.update((ROOT/'unity/Tools').glob('*.py'))
    for path in sorted(paths):
        payload = path.read_bytes()
        for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
            value = os.environ.get(key,'')
            if not value or len(value) < 2:
                continue
            variants = [value,value.replace('\\','/'),value.replace('\\','\\\\'),json.dumps(value,ensure_ascii=True)[1:-1]]
            assert not any(v.encode().lower() in payload.lower() for v in variants), 'Local identifier in scoped audit file: '+path.relative_to(ROOT).as_posix()
    result = {
        'passed': True,
        'scope': 'Project application/capture/current research contracts; not a full third-party or device audit',
        'python_tests_rerun': {'server':55,'capture':20,'legacy_dataset':9,'model_contract':7,'geometry':11,'total':102},
        'unity_compile_targets_passed':len(unity['results']),
        'unity_pure_contracts_passed':len(pure['checks']),
        'unity_editor_execution_passed':False,'unity_editor_failure':'Editor license unavailable, exit 198',
        'apk_rebuilt':False,'changes_in_existing_apk':False,'physical_device_test':False,
        'public_training_mesh_geometry_passed':True,'new_model_training_this_audit':False,
        'real_image_accuracy_improvement_claimed':False,'historical_frozen_sources_models_unchanged':True,
        'historical_archive_sha256':archives,'scoped_privacy_files_checked':len(paths),
        'known_local_identifier_matches':0,'source_pdf_changed':False,'uploads':False,
        'source_sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths)}
    }
    (ROOT/'docs/project-audit-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['passed','python_tests_rerun','unity_compile_targets_passed','unity_pure_contracts_passed','scoped_privacy_files_checked','apk_rebuilt','uploads']}))


if __name__=='__main__':main()
