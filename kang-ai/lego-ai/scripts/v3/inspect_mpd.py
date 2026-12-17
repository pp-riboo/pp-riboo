"""Read-only MPD inspection. No Blender or third-party dependencies."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re


def key(name: str) -> str:
    return name.strip().replace('\\', '/').casefold()


@dataclass
class Block:
    name: str
    stages: list[list[str]] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    step_markers: int = 0
    geometry_lines: int = 0
    authors: list[str] = field(default_factory=list)
    licenses: list[str] = field(default_factory=list)

    def flush(self):
        if self.pending:
            self.stages.append(self.pending)
            self.pending = []

    @property
    def references(self):
        return [ref for step in self.stages for ref in step]

    @property
    def is_part(self):
        return key(self.name).endswith('.dat')


def read_mpd(path: Path):
    raw = path.read_bytes()
    blocks = {}
    current = None
    warnings = []
    for lineno, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        m = re.fullmatch(r'0\s+FILE\s+(.+)', line, re.I)
        if m:
            if current:
                current.flush()
            name = m[1].strip()
            k = key(name)
            if k in blocks:
                raise ValueError(f'{path.name}:{lineno}: duplicate FILE {name}')
            current = blocks[k] = Block(name)
            continue
        if re.fullmatch(r'0\s+NOFILE', line, re.I):
            if current:
                current.flush()
            current = None
            continue
        fields = line.split(maxsplit=14)
        kind = fields[0]
        if current is None:
            if kind in {'1','2','3','4','5'}:
                raise ValueError(f'{path.name}:{lineno}: geometry outside FILE')
            continue
        if re.match(r'^0\s+(STEP|ROTSTEP)(?:\s|$)', line, re.I):
            current.step_markers += 1
            current.flush()
        elif kind == '1':
            if len(fields) != 15 or not fields[14].strip():
                raise ValueError(f'{path.name}:{lineno}: malformed Type 1')
            try:
                numbers = [float(v) for v in fields[2:14]]
            except ValueError as exc:
                raise ValueError(f'{path.name}:{lineno}: invalid transform') from exc
            if not all(math.isfinite(v) for v in numbers):
                raise ValueError(f'{path.name}:{lineno}: nonfinite transform')
            current.pending.append(fields[14])
        elif kind in {'2','3','4','5'}:
            current.geometry_lines += 1
        elif re.match(r'^0\s+Author:', line, re.I):
            current.authors.append(line.split(':', 1)[1].strip())
        elif re.match(r'^0\s+!LICENSE\b', line, re.I):
            current.licenses.append(re.sub(r'^0\s+!LICENSE\s*', '', line, flags=re.I))
    if current:
        current.flush()
    if not blocks:
        raise ValueError(f'{path.name}: no FILE definitions')
    return raw, blocks, warnings


def inspect(path: Path):
    raw, blocks, warnings = read_mpd(path)
    # Check all internal edges (including embedded .dat geometry definitions).
    visiting, visited = set(), set()
    def check_cycle(k):
        if k in visiting:
            raise ValueError(f'{path.name}: circular reference at {blocks[k].name}')
        if k in visited:
            return
        visiting.add(k)
        for ref in blocks[k].references:
            if key(ref) in blocks:
                check_cycle(key(ref))
        visiting.remove(k)
        visited.add(k)
    for k in blocks:
        check_cycle(k)

    def is_assembly_ref(ref):
        return key(ref) in blocks and not blocks[key(ref)].is_part

    @lru_cache(None)
    def leaf_counts(k):
        # Embedded .dat is one physical part reference, not its mesh primitives.
        counts = Counter()
        for ref in blocks[k].references:
            if is_assembly_ref(ref):
                counts.update(leaf_counts(key(ref)))
            else:
                counts[key(ref)] += 1
        return counts

    incoming = Counter(key(r) for b in blocks.values() if not b.is_part
                       for r in b.references if is_assembly_ref(r))
    assemblies = [b for b in blocks.values() if not b.is_part]
    if not assemblies:
        raise ValueError(f'{path.name}: no assembly definitions')
    first = assemblies[0]
    roots = [b for b in assemblies if incoming[key(b.name)] == 0]
    external = sorted({key(r) for b in blocks.values() for r in b.references if key(r) not in blocks})
    unresolved_models = sorted(r for r in external if r.endswith(('.ldr', '.mpd')))
    if unresolved_models:
        warnings.append('External model references require separate resolution: ' + ', '.join(unresolved_models))
    if any(b.geometry_lines for b in assemblies):
        warnings.append('Assembly contains direct geometry; Type 1 counts do not describe all geometry.')

    models = []
    for b in assemblies:
        children = Counter(key(r) for r in b.references if is_assembly_ref(r))
        stage_parts = [sum(sum(leaf_counts(key(r)).values()) if is_assembly_ref(r) else 1 for r in s) for s in b.stages]
        counts = leaf_counts(key(b.name))
        wrapper = len(b.stages) == 1 and bool(children) and sum(children.values()) == len(b.references) and not b.geometry_lines
        models.append({
            'name': b.name, 'top_level_stages': len(b.stages), 'step_markers': b.step_markers,
            'has_multistage': len(b.stages) > 1, 'expanded_part_references': sum(counts.values()),
            'unique_part_references': len(counts), 'max_parts_added_in_stage': max(stage_parts, default=0),
            'parts_added_by_stage': stage_parts, 'direct_part_references': len(b.references) - sum(children.values()),
            'child_assemblies': [{'name': blocks[k].name, 'count': n} for k,n in children.items()],
            'incoming_assembly_references': incoming[key(b.name)], 'direct_geometry_lines': b.geometry_lines,
            'wrapper_candidate': wrapper,
        })
    by_name = {key(m['name']): m for m in models}
    suggestions = []
    def suggest(b):
        m = by_name[key(b.name)]
        if m['wrapper_candidate']:
            for child in m['child_assemblies']:
                suggest(blocks[key(child['name'])])
        elif m['expanded_part_references']:
            suggestions.append(b.name)
    suggest(first)
    suggestions = list(dict.fromkeys(suggestions))
    return {'source_file': path.name, 'sha256': hashlib.sha256(raw).hexdigest(),
            'first_assembly': first.name, 'file_definitions': len(blocks),
            'embedded_part_definitions': [b.name for b in blocks.values() if b.is_part],
            'root_assemblies': [b.name for b in roots], 'suggested_targets': suggestions,
            'authors': sorted({a for b in blocks.values() for a in b.authors}),
            'license_headers': sorted({a for b in blocks.values() for a in b.licenses}),
            'external_references': external, 'unresolved_external_models': unresolved_models,
            'models': models, 'warnings': warnings}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    args = p.parse_args()
    print(json.dumps(inspect(args.input), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
