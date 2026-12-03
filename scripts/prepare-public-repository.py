"""Create a separate, allowlisted public source snapshot. Never edits originals."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import argparse

ROOT = Path(__file__).resolve().parents[1]
PERSONAL = [os.environ.get(k, '') for k in ('USERNAME', 'COMPUTERNAME')]
TEXT = {'.py', '.cs', '.java', '.shader', '.json', '.xml', '.meta', '.asset', '.unity', '.txt', '.yaml', '.ini', '.ps1', '.example', '.ldr'}

def candidates():
    selected = set()
    for folder in ('server/app', 'server/tests'):
        selected.update((ROOT / folder).rglob('*.py'))
    for folder in ('research', 'tools', 'scripts'):
        selected.update((ROOT / folder).glob('*.py'))
    # Only authored top-level experiment scripts; never traverse datasets/vendors.
    for folder in (ROOT / 'research').iterdir():
        if folder.is_dir() and not folder.name.startswith('.'):
            selected.update(folder.glob('*.py'))
            selected.update(folder.glob('requirements*.txt'))
    for name in ('server/requirements.txt', 'server/pytest.ini', 'server/Dockerfile', 'server/.env.example',
                 'infra/.env.example', 'infra/compose.yaml', 'infra/compose.production.yaml'):
        selected.add(ROOT / name)
    for folder in ('unity/Assets', 'unity/ProjectSettings', 'unity/Packages'):
        for p in (ROOT / folder).rglob('*'):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if '/StreamingAssets/' in rel or any('/' + x + '/' in rel for x in ('Photo38', 'Examples39')):
                continue
            if p.suffix in TEXT or p.suffix == '.otf':
                selected.add(p)
            elif p.suffix == '.png' and (p.name == 'marker-v1.png' or p.name.startswith(('step-', 'paper-', 'truck-step'))):
                selected.add(p)
    # Preserve geometry authorship/license records without copying original manuals/photos.
    for folder in ('assets/guides/car32', 'assets/guides/car33', 'assets/guides/comet', 'assets/guides/truck31146'):
        for p in (ROOT / folder).rglob('*'):
            if p.is_file() and p.suffix in {'.json', '.txt', '.ldr'} and 'sources' not in p.parts:
                selected.add(p)
    selected.add(ROOT / 'assets/guides/car32/sources/31040.ldr')
    for p in sorted(selected):
        if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts:
            # A .meta without its corresponding asset would leave an orphan.
            if p.suffix == '.meta' and p.with_suffix('').is_file() and p.with_suffix('') not in selected:
                continue
            yield p

def clean(text, rel):
    # Use portable placeholders inside string literals as well as documentation.
    for token in sorted(filter(None, PERSONAL), key=len, reverse=True):
        if len(token) > 1:
            text = re.sub(re.escape(token), 'LOCAL_USER', text, flags=re.I)
    text = re.sub(r'(?i)[a-z]:[\\/]+Users[\\/]+[^\\/\s\"\'<>]+', 'LOCAL_HOME', text)
    for path in (str(ROOT).replace('\\', '\\\\'), str(ROOT), ROOT.as_posix()):
        text = text.replace(path, '.')
    text = re.sub(r'(?i)(?:NVIDIA\s+)?GeForce\s+RTX\s+\d+(?:\s+Ti)?', 'CUDA GPU', text)
    if rel == 'unity/ProjectSettings/ProjectSettings.asset':
        text = re.sub(r'(?m)^(  companyName:).*$', r'\1 pp-riboo', text)
        for key in ('cloudProjectId', 'organizationId', 'projectName', 'AndroidKeystoreName', 'AndroidKeyaliasName', 'metroCertificatePassword'):
            text = re.sub(r'(?m)^(  ' + key + r':).*$', r'\1 ', text)
    return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        raise SystemExit('Output must be a new directory; originals are never overwritten.')
    dest.mkdir(parents=True)
    records = []
    for p in candidates():
        rel = p.relative_to(ROOT).as_posix()
        data = p.read_bytes()
        if p.suffix in TEXT or p.name == 'Dockerfile':
            text = clean(data.decode('utf-8-sig'), rel)
            if p.suffix == '.py':
                ast.parse(text, filename=rel)
            if p.suffix == '.json':
                json.loads(text)
            data = text.encode('utf-8')
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        records.append({'path': rel, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    (dest / 'SOURCE_MANIFEST.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps({'files': len(records), 'bytes': sum(x['bytes'] for x in records)}))

if __name__ == '__main__':
    main()
