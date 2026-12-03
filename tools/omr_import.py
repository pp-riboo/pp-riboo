"""Strict offline LDraw/MPD surface importer. No generated geometry or AI inference.

Produces Unity metre-space meshes per physical part instance. Unresolved
dependencies abort export; OMR STEP paths are NOT instruction step numbers.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
import numpy as np


def safe_name(name):
    value = name.replace('\\', '/').lower()
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts or ':' in value:
        raise ValueError('Unsafe LDraw reference')
    return value


class Importer:
    def __init__(self, model, library):
        self.library = Path(library).resolve()
        self.sections, self.hashes, self.parts = {}, {}, []
        self.palette = {}
        config = self.library / 'LDConfig.ldr'
        if config.exists():
            for line in config.read_text(encoding='utf-8-sig').splitlines():
                m=re.search(r'CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})',line)
                if m: self.palette[m[1]]=[int(m[2][i:i+2],16)/255 for i in (0,2,4)]
        text = Path(model).read_text(encoding='utf-8-sig')
        self.model_hash = hashlib.sha256(Path(model).read_bytes()).hexdigest()
        current = None
        for line in text.splitlines():
            if line.startswith('0 FILE '):
                current = safe_name(line[7:].strip())
                if current in self.sections: raise ValueError('Duplicate MPD section')
                self.sections[current] = []
            elif current is not None:
                self.sections[current].append(line)
        if not self.sections:
            self.sections[safe_name(Path(model).name)] = text.splitlines()
        self.root = next(iter(self.sections))

    def lines(self, name):
        name = safe_name(name)
        if name in self.sections: return self.sections[name]
        for sub in ('parts', 'p', ''):
            path = (self.library / sub / name).resolve()
            if not path.is_relative_to(self.library): raise ValueError('Reference escapes library')
            if path.is_file():
                raw = path.read_bytes()
                self.hashes[name] = hashlib.sha256(raw).hexdigest()
                return raw.decode('utf-8-sig').splitlines()
        raise ValueError('Missing LDraw dependency: ' + name)

    def walk(self, name, matrix, color, path, steps, owner=None, stack=()):
        name = safe_name(name)
        if name in stack or len(stack) > 64: raise ValueError('Cyclic/deep LDraw dependency')
        lines = self.lines(name)
        # A referenced DAT begins a physical instance; its subparts remain owned.
        if owner is None and name.endswith('.dat'):
            owner = {'id': path, 'part_file': name, 'step_path': steps,
                     'base_color': self.palette.get(color,[.5,.5,.5]),
                     'vertices': [], 'triangles': [], 'colors': []}
            self.parts.append(owner)
        step = 1
        for index, line in enumerate(lines):
            t = line.split()
            if not t: continue
            if t[:2] in (['0','!TEXMAP'], ['0','!DATA']):
                raise ValueError('Textured/embedded assets require a supported converter')
            if t[:2] in (['0','STEP'], ['0','ROTSTEP']): step += 1
            if t[0] == '1':
                fields = line.split(maxsplit=14)
                if len(fields) != 15: raise ValueError('Invalid reference')
                values = np.array([float(x) for x in fields[2:14]])
                if not np.isfinite(values).all(): raise ValueError('Nonfinite transform')
                m = np.eye(4); m[:3,3] = values[:3]; m[:3,:3] = values[3:].reshape(3,3)
                inherited = color if fields[1] == '16' else fields[1]
                self.walk(fields[14], matrix @ m, inherited, path + '/' + str(index),
                          steps + [step], owner, stack + (name,))
            elif t[0] in ('3', '4'):
                if owner is None: raise ValueError('Model-level geometry needs a physical part mapping')
                n = int(t[0]); coords = np.array([float(x) for x in t[2:]])
                if len(coords) != n*3 or not np.isfinite(coords).all(): raise ValueError('Invalid surface')
                points = np.c_[coords.reshape(n,3), np.ones(n)] @ matrix.T
                points = points[:,:3] * [0.0004, -0.0004, 0.0004]
                base = len(owner['vertices']) // 3
                owner['vertices'].extend(points.flatten().tolist())
                # Both sides retained: BFC winding and mirrored subparts cannot disappear.
                faces = [(0,1,2)] if n == 3 else [(0,1,2),(0,2,3)]
                for a,b,c in faces:
                    owner['triangles'].extend([base+a,base+b,base+c,base+c,base+b,base+a])
                    owner['colors'].extend([color if t[1]=='16' else t[1]]*2)

    def convert(self, key):
        if self.parts: raise ValueError('Importer instances are single use')
        self.walk(self.root, np.eye(4), '16', 'root', [])
        if not self.parts or any(not p['triangles'] for p in self.parts):
            raise ValueError('Empty physical part geometry')
        return {'schema_version': 1, 'model_key': key, 'source_sha256': self.model_hash,
                'units': 'metres', 'instruction_mapping_reviewed': False,
                'parts': self.parts, 'motions': [], 'dependency_sha256': self.hashes}


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('model', type=Path); cli.add_argument('library', type=Path)
    cli.add_argument('output', type=Path); cli.add_argument('--key', required=True)
    a = cli.parse_args()
    if a.output.exists(): raise SystemExit('Choose a new output; existing assets are preserved')
    try: result = Importer(a.model, a.library).convert(a.key)
    except ValueError as exc: raise SystemExit(str(exc))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({'parts':len(result['parts']), 'instruction_mapping_reviewed':False}))
