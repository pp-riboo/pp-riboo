"""CPU/stdlib audit of the completed v48 run; no training or model execution.

Run only after training has written frozen.json. All inspected project paths are
explicit related inputs, owned v48 artifacts, or the four preserved app files.
Missing freeze records fail verification; no upload/privacy behavior is inferred
from metadata declarations. Identifier values are never written or printed.
"""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PROJECT = RESEARCH.parent
EVAL = RESEARCH / 'target_v48_eval'
SOURCE = RESEARCH / 'alignment_v24/source/real-records.json'
PARENT = RESEARCH / 'parts_v47_train'
ROLES = ('train', 'selection', 'calibration')
REQUIRED_SOURCES = {'runtime48.py', 'scenes48.py', 'prepare.py', 'train.py'}
APP_FILES = {
    'unity/Builds/guide-v40/yaneodo-dev.apk',
    'unity/Assets/Yaneodo/Runtime/PhotoOverlay38.cs',
    'unity/Assets/Yaneodo/Runtime/ArGuideController.cs',
    'unity/Assets/Yaneodo/Runtime/LegoCorrectionModel.cs',
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def contained(base, name):
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError('path outside declared related directory')
    return path


def identifier_scan():
    values = [os.environ.get(key, '').casefold() for key in
              ('USERPROFILE', 'USERNAME', 'COMPUTERNAME')]
    values = [value for value in values if len(value) >= 2]
    variants = set(values + [value.replace('\\', '/') for value in values])
    variants.update(json.dumps(value, ensure_ascii=True)[1:-1].casefold()
                    for value in tuple(variants))
    files = []
    for folder in (HERE, EVAL):
        if folder.exists():
            for path in folder.rglob('*'):
                if (path.is_file() and path.suffix.lower() in ('.py', '.json', '.md', '.log', '.txt')
                        and path.resolve().is_relative_to(folder.resolve())):
                    files.append(path)
    document = PROJECT / 'docs/target-v48.md'
    if document.is_file():
        files.append(document)
    hits = []
    for path in files:
        text = path.read_text(encoding='utf-8', errors='replace').casefold()
        if any(value in text for value in variants):
            hits.append(path.relative_to(PROJECT).as_posix())
    return dict(scanned_text_files=len(files), matching_files=hits,
                docs_present=document.is_file())


def audit():
    checks, counts = {}, {}

    def check(name, condition):
        checks[name] = bool(condition)

    def digest(name, path, expected):
        valid = isinstance(expected, str) and len(expected) == 64
        check(name, valid and path.is_file() and sha(path) == expected)

    required = {
        'frozen': HERE / 'frozen.json', 'protocol': HERE / 'protocol.json',
        'manifest': HERE / 'manifest.json', 'training': HERE / 'training.json',
        'development': HERE / 'development.json', 'data': HERE / 'data.pt',
        'preserve': HERE / 'preserve.json', 'source_manifest': SOURCE,
        'v47_model': PARENT / 'model.pt', 'v47_frozen': PARENT / 'frozen.json',
        'evaluation_selection_freeze': EVAL / 'selection-frozen.json',
        'evaluation_selection': EVAL / 'evaluation-selection.json',
    }
    for name, path in required.items():
        check('required_file:' + name, path.is_file())
    if not all(checks.values()):
        return checks, counts, 'missing_required_completed_run_artifact'

    try:
        frozen = read(required['frozen'])
        protocol = read(required['protocol'])
        manifest = read(required['manifest'])
        training = read(required['training'])
        source = read(SOURCE)
        parent = read(required['v47_frozen'])
        development = read(required['development'])
        selection = read(required['evaluation_selection_freeze'])
        digest('frozen:protocol', required['protocol'], frozen.get('protocol_sha256'))
        digest('frozen:manifest', required['manifest'], frozen.get('manifest_sha256'))
        digest('frozen:development', required['development'], frozen.get('development_sha256'))
        digest('frozen:selection', required['evaluation_selection_freeze'], frozen.get('selection_sha256'))
        digest('selection:manifest', required['evaluation_selection'], selection.get('selection_sha256'))
        digest('manifest:data', required['data'], manifest.get('cache_sha256'))
        digest('protocol:source_manifest', SOURCE, protocol.get('source_manifest_sha256'))
        digest('manifest:source_manifest', SOURCE, manifest.get('source_sha256'))
        digest('frozen:v47_model', required['v47_model'], frozen.get('v47_model_sha256'))
        digest('protocol:v47_model', required['v47_model'], protocol.get('parent_sha256'))
        digest('parent:v47_model', required['v47_model'], parent.get('model_sha256'))
        check('policy:matches_development', frozen.get('policy') == development.get('policy'))
        check('policy:constraint_status_matches', frozen.get('constraints_satisfied')
              == development.get('constraints_satisfied'))
        check('freeze:source_names', set(frozen.get('sources', {})) == REQUIRED_SOURCES)
        check('manifest:source_names', set(manifest.get('sources', {}))
              == REQUIRED_SOURCES - {'train.py'})
        for label, locked in (('freeze_source', frozen.get('sources', {})),
                              ('manifest_source', manifest.get('sources', {}))):
            for name, expected in locked.items():
                digest(label + ':' + name, contained(HERE, name), expected)
        check('model_records:match_training', frozen.get('models') == training.get('models'))
        models = frozen.get('models', [])
        seeds = protocol.get('model_seeds', [])
        check('models:expected_seeds', sorted(model.get('seed') for model in models) == sorted(seeds)
              and len(seeds) == 3 and len(set(seeds)) == 3)
        check('models:distinct_files', len({model.get('path') for model in models}) == len(models))
        for model in models:
            name = model['path']
            digest('model:' + name, contained(HERE, name), model.get('sha256'))
            check('training_completed:' + name,
                  model.get('epochs') == protocol.get('epochs')
                  and 0 < model.get('selected_epoch', 0) <= model.get('epochs', 0)
                  and model.get('steps', 0) > 0 and model.get('changed_tensors', 0) > 0
                  and model.get('parameters', 0) > 0)
        preserved = read(required['preserve'])
        check('preserved:four_expected_files', set(preserved) == APP_FILES)
        for name in sorted(APP_FILES):
            digest('preserved:' + name, contained(PROJECT, name), preserved.get(name))

        check('source:3909_records', isinstance(source, list) and len(source) == 3909)
        source_splits = defaultdict(set)
        source_path_roles = defaultdict(set)
        roles = protocol['development_roles']
        check('roles:allowed', set(roles.values()) == set(ROLES))
        for row in source:
            sequence = row['sequence']
            source_splits[sequence].add(row['split'])
            for field in ('path', 'mask', 'mesh'):
                path = contained(RESEARCH, row[field])
                if field == 'path':
                    source_path_roles[str(path)].add(roles.get(sequence))
        check('source:sequence_split_disjoint', all(len(v) == 1 for v in source_splits.values()))
        check('source:sequence_role_coverage', set(roles) == set(source_splits))
        train_sequences = sorted(sequence for sequence, split in source_splits.items() if split == {'train'})
        dev_sequences = sorted((sequence for sequence, split in source_splits.items() if split == {'dev'}),
                               key=lambda s: hashlib.sha256(('v48-development:' + s).encode()).hexdigest())
        expected_roles = {sequence: 'train' for sequence in train_sequences}
        expected_roles.update({sequence: 'selection' if i < 10 else 'calibration'
                               for i, sequence in enumerate(dev_sequences)})
        check('roles:predeclared_hash_partition', roles == expected_roles)
        check('source:100_train_20_dev_objects', len(train_sequences) == 100 and len(dev_sequences) == 20)
        check('source:frame_paths_cross_role', all(len(v) == 1 for v in source_path_roles.values()))
        check('source:no_evaluation_images', all('pixie' not in row['path'].casefold() for row in source))
        expected_source_counts = Counter(roles[row['sequence']] for row in source)
        check('source:frame_partition_counts', expected_source_counts
              == dict(train=3429, selection=240, calibration=240))
        check('source:object_partition_counts', Counter(roles.values())
              == dict(train=100, selection=10, calibration=10))

        rows = manifest['rows']
        request_counts = Counter()
        multi_counts = Counter()
        scene_counts = Counter()
        real_indices = {role: [] for role in ROLES}
        frame_roles = defaultdict(set)
        donor_count = 0
        mismatches = Counter()
        seen_requests = set()
        offset = 0
        for row in rows:
            role, kind, target = row['role'], row['kind'], row['target']
            index = row['source_index']
            if role not in ROLES or not isinstance(index, int) or not 0 <= index < len(source):
                mismatches['invalid_role_or_source_index'] += 1
                continue
            original = source[index]
            sequence = original['sequence']
            scene_counts[role] += 1
            request_counts[role + '/' + kind] += 1
            start, end = row['start'], row['end']
            if not (isinstance(start, int) and isinstance(end, int) and start == offset and end >= start):
                mismatches['invalid_feature_span'] += 1
            offset = end
            if end - start > 1:
                multi_counts[role + '/' + kind] += 1
            if row['source_sequence'] != sequence or roles.get(sequence) != role:
                mismatches['source_role_or_sequence'] += 1
            if roles.get(target) != role:
                mismatches['target_role'] += 1
            frame_roles[str(contained(RESEARCH, original['path']))].add(role)
            request_key = (role, kind, index, target)
            if request_key in seen_requests:
                mismatches['duplicate_request'] += 1
            seen_requests.add(request_key)
            metadata = row.get('metadata', {})
            if row.get('synthetic') is not (kind == 'synthetic_clutter'):
                mismatches['synthetic_flag'] += 1
            if kind == 'real':
                real_indices[role].append(index)
                if target != sequence:
                    mismatches['real_target'] += 1
            elif kind == 'wrong_cad_request':
                if target == sequence or row['present'] is not False:
                    mismatches['wrong_cad_semantics'] += 1
            elif kind == 'real_background_crop':
                if (target != sequence or row['present'] is not False
                        or metadata.get('domain') != 'real_background_crop'
                        or metadata.get('target_mask_pixels') != 0
                        or metadata.get('new_capture') is not False):
                    mismatches['background_semantics'] += 1
            elif kind == 'synthetic_clutter':
                donor_count += 1
                donor_index = metadata.get('donor_index')
                if not isinstance(donor_index, int) or not 0 <= donor_index < len(source):
                    mismatches['invalid_donor_index'] += 1
                else:
                    donor = source[donor_index]
                    frame_roles[str(contained(RESEARCH, donor['path']))].add(role)
                    if (metadata.get('donor_sequence') != donor['sequence']
                            or roles.get(donor['sequence']) != role or donor['sequence'] == sequence):
                        mismatches['donor_role_or_sequence'] += 1
                if (target != sequence or metadata.get('domain') != 'synthetic_clutter'
                        or metadata.get('real_capture') is not False
                        or metadata.get('assembly_error_labels') is not False
                        or metadata.get('target_pixels_preserved') is not True
                        or metadata.get('target_mask_changed') is not False):
                    mismatches['clutter_semantics'] += 1
            else:
                mismatches['unexpected_kind'] += 1
        check('groups:no_role_or_semantic_mismatch', not mismatches)
        check('groups:no_cross_role_source_or_donor_frames', all(len(v) == 1 for v in frame_roles.values()))
        check('manifest:request_subset_counts', dict(request_counts) == manifest['request_counts'])
        check('manifest:multi_candidate_subset_counts', dict(multi_counts) == manifest['multi_candidate_counts'])
        check('manifest:feature_span_total', manifest['feature_shape'] == [offset, 238])
        check('training:scene_counts', dict(scene_counts) == training['scene_counts'])
        for role in ROLES:
            expected = {i for i, row in enumerate(source) if roles[row['sequence']] == role}
            actual = real_indices[role]
            check('real_frame_coverage:' + role, set(actual) == expected and len(actual) == len(expected))
        check('protocol:no_gt_proposals', protocol.get('no_ground_truth_proposals') is True)
        check('protocol:native_aspect', protocol.get('native_aspect') is True)
        check('manifest:no_actual_error_labels', manifest.get('actual_error_labels') == 0)
        check('protocol:no_test_training_declared', protocol.get('test_in_training') is False)
        check('protocol:parent_cnn_frozen', protocol.get('cnn_frozen') == 'final v47'
              and training.get('frozen_cnn') is True and training.get('cnn_parent') == 'v47')
        counts.update(source_frames=dict(expected_source_counts), source_objects=dict(Counter(roles.values())),
                      requests=dict(request_counts), multi_candidate_requests=dict(multi_counts),
                      donor_records=donor_count, source_target_donor_mismatches=dict(mismatches),
                      source_frame_cross_role_overlaps=sum(len(v) > 1 for v in frame_roles.values()))
    except (KeyError, TypeError, ValueError, OSError) as error:
        # Exception strings can include personal path values: only the class is retained.
        check('audit:expected_schema_and_readability', False)
        return checks, counts, 'invalid_artifact_schema_or_read:' + type(error).__name__
    return checks, counts, None


def main():
    checks, counts, stopped = audit()
    try:
        privacy = identifier_scan()
        checks['text_scan:no_user_identifiers'] = not privacy['matching_files']
    except OSError as error:
        privacy = dict(scan_error=type(error).__name__)
        checks['text_scan:completed'] = False
    report = dict(all_checks_passed=bool(checks) and all(checks.values()),
                  checks=checks, failed_checks=[name for name, ok in checks.items() if not ok],
                  stopped_reason=stopped, counts=counts, identifier_scan=privacy,
                  scope='frozen artifacts, declared source split bookkeeping, preserved app hashes, owned text identifiers')
    (HERE / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(dict(all_checks_passed=report['all_checks_passed'], check_count=len(checks),
                          failed_checks=report['failed_checks'], stopped_reason=stopped,
                          identifier_match_count=len(privacy.get('matching_files', [])))))
    if not report['all_checks_passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
