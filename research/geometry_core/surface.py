"""Correctness-first triangle renderer for future training, not an active model.

Pixel centers have integer coordinates, camera forward is +Z, R is camera-to-
world, and camera coordinates are (world - position) @ R. No vertex cap, point
splats, inpainting, or component removal. This CPU reference is deliberately
separate from frozen v19-v24 experiments; benchmark before large-scale use.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Surface:
    rgb: np.ndarray
    mask: np.ndarray
    depth: np.ndarray
    world: np.ndarray
    face_ids: np.ndarray


def load_ply(path):
    """Load complete binary little-endian triangular PLY, preserving vertex RGB."""
    types = {'float': '<f4', 'double': '<f8', 'uchar': 'u1',
             'uint': '<u4', 'int': '<i4', 'ushort': '<u2', 'short': '<i2'}
    with Path(path).open('rb') as stream:
        lines = []
        for _ in range(1024):
            line = stream.readline(1024).decode('ascii').strip()
            lines.append(line)
            if line == 'end_header':
                break
        else:
            raise ValueError('Invalid PLY header')
        if lines[0] != 'ply' or 'format binary_little_endian 1.0' not in lines:
            raise ValueError('Expected binary little-endian PLY')
        element = None
        dtype = []
        counts = {}
        face_properties = 0
        for line in lines:
            words = line.split()
            if words[:1] == ['element']:
                element = words[1]
                if element not in {'vertex', 'face'} or element in counts:
                    raise ValueError('Unsupported PLY element')
                counts[element] = int(words[2])
            elif words[:1] == ['property']:
                if element == 'vertex':
                    if len(words) != 3 or words[1] not in types:
                        raise ValueError('Unsupported vertex property')
                    if words[2] in {name for name, _ in dtype}:
                        raise ValueError('Duplicate vertex property')
                    dtype.append((words[2], types[words[1]]))
                elif element == 'face':
                    if words not in [['property', 'list', 'uchar', 'uint', 'vertex_indices'],
                                     ['property', 'list', 'uchar', 'int', 'vertex_indices'],
                                     ['property', 'list', 'uchar', 'uint', 'vertex_index'],
                                     ['property', 'list', 'uchar', 'int', 'vertex_index']]:
                        raise ValueError('Unsupported face property')
                    face_properties += 1
                else:
                    raise ValueError('Property without a supported element')
        if list(counts) != ['vertex', 'face'] or any(n < 1 for n in counts.values()) or face_properties != 1:
            raise ValueError('Expected vertices followed by faces')
        vertex_dtype = np.dtype(dtype)
        vertex_bytes = stream.read(vertex_dtype.itemsize * counts['vertex'])
        if len(vertex_bytes) != vertex_dtype.itemsize * counts['vertex']:
            raise ValueError('Truncated vertices')
        data = np.frombuffer(vertex_bytes, dtype=vertex_dtype)
        if not {'x', 'y', 'z'} <= set(data.dtype.names):
            raise ValueError('Missing XYZ')
        vertices = np.stack([data[n] for n in ['x', 'y', 'z']], axis=1).astype(np.float64)
        face_dtype = np.dtype([('count', 'u1'), ('indices', '<u4', (3,))])
        face_bytes = stream.read(face_dtype.itemsize * counts['face'])
        if len(face_bytes) != face_dtype.itemsize * counts['face'] or stream.read(1):
            raise ValueError('Only fixed triangular faces are supported')
        faces = np.frombuffer(face_bytes, dtype=face_dtype)
        if not np.all(faces['count'] == 3):
            raise ValueError('Triangulate mesh before rendering')
        if not np.isfinite(vertices).all() or (faces['indices'] >= len(vertices)).any():
            raise ValueError('Invalid vertex values or face indices')
        colors = np.stack([data[n] for n in ['red', 'green', 'blue']], axis=1) if {'red', 'green', 'blue'} <= set(data.dtype.names) else None
        if colors is not None and (not np.isfinite(colors).all() or colors.min() < 0 or colors.max() > 255):
            raise ValueError('Invalid vertex RGB')
        return vertices, faces['indices'].astype(np.int64), colors


def _near_clip(polygon, near):
    # Vertices carry camera XYZ, world XYZ, and RGB; interpolate all attributes.
    result = []
    previous = polygon[-1]
    for current in polygon:
        a, b = previous[2] >= near, current[2] >= near
        if a != b:
            t = (near - previous[2]) / (current[2] - previous[2])
            result.append(previous + t * (current - previous))
        if b:
            result.append(current)
        previous = current
    return result


def render(vertices, faces, rotation, position, intrinsic, size=(224, 224), near=1e-4, colors=None):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    rotation = np.asarray(rotation, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    dimensions = np.asarray(size)
    if dimensions.shape != (2,) or dimensions.dtype.kind not in 'iu' or np.any(dimensions < 1):
        raise ValueError('Image size must contain two positive integers')
    h, w = map(int, dimensions)
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices)
            or faces.ndim != 2 or faces.shape[1:] != (3,) or faces.dtype.kind not in 'iu'
            or rotation.shape != (3, 3) or position.shape != (3,) or intrinsic.shape != (3, 3)
            or not np.isfinite(near) or near <= 0 or min(h, w) < 1):
        raise ValueError('Invalid mesh or camera dimensions')
    if (not all(np.isfinite(a).all() for a in [vertices, rotation, position, intrinsic])
            or (faces.size and (faces.min() < 0 or faces.max() >= len(vertices)))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)
            or not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-12, rtol=0) or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0):
        raise ValueError('Invalid mesh indices or camera convention')
    if colors is not None:
        colors = np.asarray(colors, dtype=np.float64)
        if colors.shape != vertices.shape or not np.isfinite(colors).all() or colors.min() < 0 or colors.max() > 255:
            raise ValueError('RGB must be vertex-aligned values in [0,255]')
    cam = (vertices - position) @ rotation
    depth = np.full((h, w), np.inf, dtype=np.float64)
    world = np.zeros((h, w, 3), dtype=np.float64)
    rgb = np.full((h, w, 3), 238, dtype=np.uint8)
    ids = np.full((h, w), -1, dtype=np.int64)
    for face_id, indices in enumerate(faces):
        xyz = vertices[indices]
        if colors is None:
            normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
            normal /= max(1e-12, np.linalg.norm(normal))
            shade = 180 * (.35 + .65 * abs(normal @ rotation[:, 2]))
            color = np.full((3, 3), shade)
        else:
            color = colors[indices]
        poly = _near_clip(np.concatenate([cam[indices], xyz, color], axis=1), near)
        for i in range(1, len(poly) - 1):
            tri = np.array([poly[0], poly[i], poly[i + 1]])
            projected = tri[:, :3] @ intrinsic.T
            uv = projected[:, :2] / projected[:, 2, None]
            low = np.maximum(np.ceil(uv.min(axis=0)), [0, 0])
            high = np.minimum(np.floor(uv.max(axis=0)), [w-1, h-1])
            if np.any(low > high):
                continue
            x0, y0 = low.astype(int); x1, y1 = high.astype(int)
            a, b, c = uv
            area = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
            if abs(area) < 1e-12:
                continue
            yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
            u = ((b[1]-c[1])*(xx-c[0]) + (c[0]-b[0])*(yy-c[1])) / area
            v = ((c[1]-a[1])*(xx-c[0]) + (a[0]-c[0])*(yy-c[1])) / area
            bary = np.stack([u, v, 1-u-v], axis=-1)
            covered = (bary >= -1e-9).all(axis=-1)
            inverse = bary / tri[:, 2]
            denominator = inverse.sum(axis=-1)
            distance = np.divide(1., denominator, out=np.full_like(denominator, np.inf), where=denominator > 0)
            take = covered & (distance < depth[y0:y1+1, x0:x1+1])
            py, px = np.where(take)
            if not len(px):
                continue
            weights = inverse[py, px] * distance[py, px, None]
            out_y, out_x = py+y0, px+x0
            depth[out_y, out_x] = distance[py, px]
            world[out_y, out_x] = weights @ tri[:, 3:6]
            rgb[out_y, out_x] = np.clip(weights @ tri[:, 6:9], 0, 255).round().astype(np.uint8)
            ids[out_y, out_x] = face_id
    return Surface(rgb, ids >= 0, depth, world, ids)


def all_component_bounds(mask):
    """Pixel-edge xyxy bounds for the supplied target mask, including small parts."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isfinite(mask).all():
        raise ValueError('Expected a finite 2D target mask')
    yy, xx = np.where(mask > 0)
    if not len(xx):
        return None
    return int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)
