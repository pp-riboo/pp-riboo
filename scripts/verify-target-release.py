"""Check the allowlisted archive and exercise inference from an isolated extraction."""
import hashlib
import importlib.util
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = json.loads((ROOT / 'dist/privacy-target-errors-v3-report.json').read_text(encoding='utf-8'))
    archive = ROOT / 'dist/target-errors-v3-release.zip'
    assert sha(archive) == report['archive_sha256']
    previous = json.loads((ROOT / 'dist/privacy-improvement-v2-report.json').read_text(encoding='utf-8'))
    assert sha(ROOT / 'dist/vision-improvement-v2-release.zip') == previous['archive_sha256']
    spec = importlib.util.spec_from_file_location('release_tool', ROOT / 'scripts/privacy-release.py')
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    base = ROOT / 'tmp'
    base.mkdir(exist_ok=True)
    temporary = tempfile.TemporaryDirectory(prefix='verify-target-release-', dir=base)
    target = Path(temporary.name).resolve()
    assert target.is_relative_to(base.resolve()) and base.resolve().is_relative_to(ROOT.resolve())
    try:
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist()) == {r['path'] for r in report['files']} | {'README.txt'}
            for row in report['files']:
                data = z.read(row['path'])
                assert hashlib.sha256(data).hexdigest() == row['sha256']
                if not row['path'].endswith(('.pt', '.md')):
                    assert data.decode('utf-8') == release.redact((ROOT / row['path']).read_bytes().decode('utf-8-sig'))
            for name in z.namelist():
                assert (target / name).resolve().is_relative_to(target)
                assert Path(name).suffix.lower() not in ['.jpg', '.png', '.mp4', '.log', '.env']
            z.extractall(target)
        path = target / 'research/target_errors_v3/predict.py'
        spec = importlib.util.spec_from_file_location('exported_predict', path)
        predictor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(predictor)
        rows = json.loads((ROOT / 'research/target_errors_v3/results/lego/comparison.json').read_text(encoding='utf-8'))['rows']
        for label in [0, 1]:
            row = next(r for r in rows if r['category'] == 'Bird' and r['label'] == label)
            result = predictor.predict('lego', ROOT / 'research' / row['path'], 'Bird')
            assert result['source'] == 'model' and not result['can_advance']
            assert abs(result['score'] - row['score']) < 1e-5
        result = predictor.predict('origami')
        assert result['source'] == 'unavailable' and result['score'] is None
    finally:
        # Only remove this newly created, checked project-local temporary directory.
        assert target.is_relative_to(base.resolve()) and target != base.resolve()
        temporary.cleanup()
    result = {'all_checks_passed': True, 'archive_manifest_files_verified': len(report['files']),
              'isolated_export_inference_cases': 3, 'previous_v2_release_unchanged': True,
              'known_local_identity_matches': report['known_local_identity_matches'],
              'raw_media_or_logs_included': False, 'uploaded': False,
              'archive_sha256': report['archive_sha256'], 'archive_bytes': archive.stat().st_size}
    (ROOT / 'dist/target-errors-v3-release-verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
