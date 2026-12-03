"""Independent CPU preservation/privacy check. Never modifies old artifacts."""
from pathlib import Path
import argparse
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj, exclusive=False):
    with path.open('x' if exclusive else 'w', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False)


def snapshot():
    names = [
        'unity/Builds/guide-v40/yaneodo-dev.apk',
        'unity/Assets/Yaneodo/Runtime/PhotoOverlay38.cs',
        'unity/Assets/Yaneodo/Runtime/ArGuideController.cs',
        'unity/Assets/Yaneodo/Runtime/LegoCorrectionModel.cs',
        'research/parts_v47_train/model.pt',
        'research/target_v48/frozen.json',
        'research/proposals_v49/proposals49.py',
        'research/proposals_v49/frozen.json',
        'research/proposals_v49_native/model.pt',
        'research/proposals_v49_native/cnn-frozen.json',
        'research/proposals_v49_native/frozen.json',
        'research/proposals_v49_eval/predictions-frozen.json',
        'research/proposals_v49_eval/evaluation-frozen.json',
        'research/alignment_v24/source/real-records.json',
        'research/sources_v49/ycbv-train.jsonl',
        'research/sources_v49/ycbv-dev.jsonl',
    ]
    record = dict(files={name: sha(PROJECT/name) for name in names},
                  scope='existing app/runtime/parents/data preserved before v50 extraction',
                  external_upload=False, unrelated_pc_files_accessed=False)
    write(HERE/'preserved-before.json', record, exclusive=True)
    print(json.dumps(dict(preserved_files=len(names))))


def verify():
    record = json.loads((HERE/'preserved-before.json').read_text(encoding='utf-8'))
    changed = [name for name, digest in record['files'].items() if sha(PROJECT/name) != digest]
    values = [os.environ.get(key, '').casefold() for key in ['USERPROFILE', 'USERNAME', 'COMPUTERNAME']]
    values = [v for v in values if len(v) >= 2]
    variants = set(values + [v.replace('\\', '/') for v in values])
    variants.update(json.dumps(v, ensure_ascii=True)[1:-1] for v in tuple(variants))
    extensions = {'.py', '.json', '.jsonl', '.md', '.txt', '.log'}
    folders = ['target_v50', 'target_v50_calibrated', 'target_v50_eval', 'target_v50_oriented_eval', 'target_v50_review', 'sources_v50']
    files = [p for name in folders for p in (HERE.parent/name).rglob('*')
             if p.is_file() and p.suffix in extensions]
    files.extend(p for p in [PROJECT/'README.md', PROJECT/'docs/target-v50.md'] if p.exists())
    hits = [p.relative_to(PROJECT).as_posix() for p in files
            if any(v in p.read_text(encoding='utf-8', errors='replace').casefold() for v in variants)]
    result = dict(preservation_checks=len(record['files']), changed=changed,
                  scanned_text_files=len(files), user_identifier_files=hits,
                  app_applied=False, all_passed=not changed and not hits)
    write(HERE/'verification.json', result)
    assert result['all_passed'], result
    print(json.dumps(dict(preservation_checks=len(record['files']),
                         scanned_text_files=len(files), personal_identifier_matches=len(hits), all_passed=True)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', action='store_true')
    args = parser.parse_args()
    snapshot() if args.snapshot else verify()
