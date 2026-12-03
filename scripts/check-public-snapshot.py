"""Check the allowlisted public snapshot without printing secret values."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = {'.pt', '.pth', '.ckpt', '.onnx', '.db', '.sqlite3', '.log', '.apk', '.aab', '.pem', '.key', '.jks', '.keystore', '.zip', '.jpg', '.jpeg', '.heic', '.mp4', '.pdf'}
PATTERNS = {
    'home_path': re.compile(r'(?i)[a-z]:[\\/]+Users[\\/]+[^\\/\s\"\'<>]+'),
    'private_key': re.compile('-----BEGIN ' + r'(?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
    'github_token': re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}'),
    'aws_key': re.compile(r'(?:AKIA|ASIA)[A-Z0-9]{16}'),
    'machine_id': re.compile(r'(?:DESKTOP|LAPTOP)-[A-Za-z0-9]{5,}', re.I),
}

def main():
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    listed = {r['path'] for r in manifest}
    findings = []
    if (ROOT / '.git').exists():
        tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
        for name in filter(None, tracked):
            if name not in listed and name != 'SOURCE_MANIFEST.json':
                findings.append({'path': name, 'rule': 'unreviewed_file'})
    counts = {'python_parsed': 0, 'json_parsed': 0, 'png_metadata_checked': 0}
    for record in manifest:
        rel = record['path']
        path = (ROOT / rel).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or path.is_symlink():
            findings.append({'path': rel, 'rule': 'invalid_path'})
            continue
        if path.suffix.lower() in BLOCKED or any(p in {'private', '.aws', '.codex', 'UserSettings'} for p in path.relative_to(ROOT).parts):
            findings.append({'path': rel, 'rule': 'excluded_type'})
        data = path.read_bytes()
        # Git may normalize text line endings between Windows and other hosts.
        canonical = data if path.suffix in {'.png', '.otf'} else data.replace(b'\r\n', b'\n')
        if hashlib.sha256(canonical).hexdigest() != record['sha256']:
            findings.append({'path': rel, 'rule': 'hash_changed'})
        if path.suffix in {'.png', '.otf'}:
            if path.suffix == '.png':
                from PIL import Image
                with Image.open(path) as image:
                    if image.getexif() or any(k.lower() in {'exif', 'comment', 'description', 'author', 'software', 'xml:com.adobe.xmp'} for k in image.info):
                        findings.append({'path': rel, 'rule': 'image_metadata'})
                counts['png_metadata_checked'] += 1
            continue
        text = data.decode('utf-8-sig')
        for rule, pattern in PATTERNS.items():
            if pattern.search(text):
                findings.append({'path': rel, 'rule': rule})
        for key in ('USERNAME', 'COMPUTERNAME'):
            value = os.environ.get(key, '')
            if len(value) > 2 and re.search(r'(?<![\w])' + re.escape(value) + r'(?![\w])', text, re.I):
                findings.append({'path': rel, 'rule': 'local_identity'})
        if path.suffix == '.py':
            ast.parse(text, filename=rel)
            counts['python_parsed'] += 1
        if path.suffix == '.json':
            json.loads(text)
            counts['json_parsed'] += 1
    print(json.dumps({'files_checked': len(manifest), **counts, 'findings': findings}, ensure_ascii=True, indent=2))
    raise SystemExit(bool(findings))

if __name__ == '__main__':
    main()
