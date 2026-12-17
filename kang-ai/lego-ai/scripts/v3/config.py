"""Strict configuration loading, identifiers and deterministic seeds."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re

TYPES = ('missing', 'wrong_position', 'wrong_rotation')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError(f'Invalid identifier: {value!r}')
    return value


def positive_int(value, name, allow_zero=False):
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError(f'{name}: expected integer >= {0 if allow_zero else 1}')
    return value


def stable_seed(*parts):
    raw = json.dumps(parts, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], 'big')


def load_profile(path):
    c = load_json(path)
    if c.get('schema_version') != 1:
        raise ValueError('Unsupported profile schema')
    identifier(c['profile_id'])
    for k in ('resolution', 'samples', 'views_per_stage'):
        positive_int(c[k], k)
    if c['resolution'] % 16:
        raise ValueError('resolution must be divisible by 16 for ViT-B/16')
    if c['stage_selection'] not in ('all', 'early_middle_late'):
        raise ValueError('Invalid stage_selection')
    if set(c['error_budget']) != set(TYPES):
        raise ValueError('error_budget must specify all three error types')
    for k,v in c['error_budget'].items():
        positive_int(v, k, allow_zero=True)
    if type(c['seed']) is not int or c['seed'] < 0:
        raise ValueError('Invalid seed')
    if c['depth'] != {'dtype':'float32','units':'m','definition':'camera_z','invalid':'nan'}:
        raise ValueError('Unexpected depth contract')
    if len(set(c['pilot_targets'])) != len(c['pilot_targets']):
        raise ValueError('Duplicate pilot targets')
    return c


def load_catalog(path):
    c = load_json(path)
    if c.get('schema_version') != 1:
        raise ValueError('Unsupported catalog schema')
    seen_files, seen_ids = set(), set()
    for source in c['sources']:
        filename = source['source_file']
        if Path(filename).name != filename or not filename.lower().endswith('.mpd'):
            raise ValueError(f'Invalid source filename {filename}')
        if filename.casefold() in seen_files:
            raise ValueError(f'Duplicate source {filename}')
        seen_files.add(filename.casefold())
        product = identifier(source['product_id'])
        for target in source['targets']:
            assembly = identifier(target['assembly_id'])
            uid = f'{product}/{assembly}'
            if uid in seen_ids:
                raise ValueError(f'Duplicate assembly ID {uid}')
            seen_ids.add(uid)
            if target['status'] not in ('enabled','deferred','final_only'):
                raise ValueError(f'Invalid target status for {uid}')
            if not target['target'].strip():
                raise ValueError(f'Empty target for {uid}')
    return c
