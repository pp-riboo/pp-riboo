from pathlib import PurePosixPath
import numpy as np
def safe_name(name):
    value = name.replace('\\', '/').lower()
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts or ':' in value:
        raise ValueError('Unsafe LDraw reference')
    return value
class Importer:

    def walk(self, name, matrix, color, path, steps, owner=None, stack=()):
        name = safe_name(name)
        if name in stack or len(stack) > 64:
            raise ValueError('Cyclic/deep LDraw dependency')
        lines = self.lines(name)
        if owner is None and name.endswith('.dat'):
            owner = {'id': path, 'part_file': name, 'step_path': steps, 'base_color': self.palette.get(color, [0.5, 0.5, 0.5]), 'vertices': [], 'triangles': [], 'colors': []}
            self.parts.append(owner)
        step = 1
        for index, line in enumerate(lines):
            t = line.split()
            if not t:
                continue
            if t[:2] in (['0', '!TEXMAP'], ['0', '!DATA']):
                raise ValueError('Textured/embedded assets require a supported converter')
            if t[:2] in (['0', 'STEP'], ['0', 'ROTSTEP']):
                step += 1
            if t[0] == '1':
                fields = line.split(maxsplit=14)
                if len(fields) != 15:
                    raise ValueError('Invalid reference')
                values = np.array([float(x) for x in fields[2:14]])
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite transform')
                m = np.eye(4)
                m[:3, 3] = values[:3]
                m[:3, :3] = values[3:].reshape(3, 3)
                inherited = color if fields[1] == '16' else fields[1]
                self.walk(fields[14], matrix @ m, inherited, path + '/' + str(index), steps + [step], owner, stack + (name,))
            elif t[0] in ('3', '4'):
                if owner is None:
                    raise ValueError('Model-level geometry needs a physical part mapping')
                n = int(t[0])
                coords = np.array([float(x) for x in t[2:]])
                if len(coords) != n * 3 or not np.isfinite(coords).all():
                    raise ValueError('Invalid surface')
                points = np.c_[coords.reshape(n, 3), np.ones(n)] @ matrix.T
                points = points[:, :3] * [0.0004, -0.0004, 0.0004]
                base = len(owner['vertices']) // 3
                owner['vertices'].extend(points.flatten().tolist())
                faces = [(0, 1, 2)] if n == 3 else [(0, 1, 2), (0, 2, 3)]
                for a, b, c in faces:
                    owner['triangles'].extend([base + a, base + b, base + c, base + c, base + b, base + a])
                    owner['colors'].extend([color if t[1] == '16' else t[1]] * 2)
