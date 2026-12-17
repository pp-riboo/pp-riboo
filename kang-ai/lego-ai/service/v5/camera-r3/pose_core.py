# Private 31146 alignment adapter derived from Riboo-Team-v1.
from pathlib import Path
from types import SimpleNamespace as NS
from functools import lru_cache
import random, json, math, cv2, torch, raster
import numpy as np
import torch.nn.functional as F
BASE=Path(__file__).resolve().parent
cfg=json.loads((BASE/'config.json').read_bytes())
triangles35=raster.peel
def worker23():
    return raster
def pred28(model, images, flips=False):
    if not flips or images.shape != (1,3,384,384):
        raise ValueError('Single camera image required')
    return model(images.contiguous())

FOCAL29 = 1.516

SEED29 = 291304

ROUGH29 = {'directions': 388, 'rolls': 18, 'width': 32, 'extent': 1.29, 'n': 14500, 'initial_distance': 2.1, 'keep': 16, 'separation': 24.0, 'normal': 0.58, 'edge': 0.09}

LOCAL29 = {'size': 48, 'crop': 1.49, 'iterations': 12, 'antithetic': 5, 'initial': 15, 'final': 6, 'points': 23200, 'normal': 0.52, 'line': 0.14, 'render_batch': 72}

CAM32 = {'base': 2.4, 'lens': [1.49, 2.95, 6.8], 'cycle': 8, 'choices': 4, 'color_weight': 0.26, 'reliability': 'A surface match is a hypothesis. Never use a slot unobserved by the camera to certify the assembly.', 'selection': 'Coarse initialization in full rotation space. Try several focal lengths for each rotation with iterative contour refinement. Optional agreement with nominal surface color. No calibrated camera input or measured pose.'}

FINE30 = {'window': 184, 'extra': 1.38, 'outline': 425, 'interior': 640, 'focus': 1.516, 'cycles': 9, 'candidates': 4, 'fit': 'Image gradients parallel to the rendered edge normal plus predicted foreground and surface discontinuities. Robust least squares on local rigid motion. Score without camera supervision.'}

CONFIG35 = {'window': 296, 'extra': 1.29, 'outline': 680, 'interior': 1024, 'focus': 1.516, 'cycles': 7, 'candidates': 4, 'fit': 'Image gradients parallel to the rendered edge normal plus predicted foreground and surface discontinuities. Robust least squares on local rigid motion. Score without camera supervision.'}

def canvas28(rgb, size=384):
    assert rgb.dtype == np.uint8 and rgb.ndim == 3 and (rgb.shape[2] == 3)
    h, w = rgb.shape[:2]
    ratio = size / max(h, w)
    u, v = (max(round(ratio * w), 1), max(round(ratio * h), 1))
    a = (size - u) // 2
    b = (size - v) // 2
    dst = np.zeros((size, size, 3), 'u1')
    dst[b:b + v, a:a + u] = cv2.resize(rgb, (u, v), interpolation=cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR)
    return (dst, dict(width=w, height=h, size=size, offset=[a, b], dimensions=[u, v], scale=[u / w, v / h]))

def out28(q):

    def compress(x):
        return x.detach().cpu().numpy().astype('f')
    return dict(base=compress(q.base).astype('f2'), detail=compress(q.detail).astype('f2'), combined=compress(q.combined).astype('f2'), broad=compress(q.bbox), box=compress(q.box), focus=compress(q.center), zoom=compress(q.zoom), iou=compress(q.iou), stable=compress(q.stable))

def to_gpu28(x):
    return torch.as_tensor(np.ascontiguousarray(x), device='cuda').permute(0, 3, 1, 2).contiguous().float()

def image28(batch):
    assert batch.ndim == 4 and batch.shape[1:] == (384, 384, 3) and (batch.dtype == np.uint8)
    return to_gpu28(batch) / 255.0

def unit28(a):
    return F.normalize(a.float(), dim=1, eps=1e-05)

def biggest28(prob, threshold=0.44):
    m = np.uint8(prob >= threshold)
    s = m.shape[0]
    assert m.shape == (s, s)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    u, v, b, c = cv2.connectedComponentsWithStats(m, 8)
    area = b[1:, cv2.CC_STAT_AREA]
    primary = int(area.argmax()) + 1
    center = c[primary]
    scale = np.linalg.norm(b[primary, 2:4])
    dist = np.linalg.norm(c - center, axis=1)
    ok = (b[:, 4] > max(3.0, 0.021 * area.max())) & (dist < scale * 0.97)
    ok[0] = False
    ok[primary] = True
    return ok[v]

def extent28(probs, threshold=0.44):
    results = []
    trusted = []
    for p in probs:
        m = biggest28(p, threshold)
        v, u = np.where(m)
        if len(u) < 16:
            results.append([0.0, 0.0, 0.88])
            trusted.append(False)
            continue
        coords = np.column_stack([u, v])
        lo, hi = np.quantile(coords, [0.0025, 0.9975], axis=0)
        mid = (lo + hi + 1.0) / len(m) - 1
        radius = max(5.0, np.max(hi - lo) + 1.0) / len(m)
        results.append([*mid, radius])
        trusted.append(True)
    return (np.float32(results), np.bool_(trusted))

def search28(q):
    a = (0.58 * q[:, 1] + 0.42 * q[:, 0]).cpu().numpy()
    b, ok = extent28(a)
    return (torch.as_tensor(b, device=q.device), torch.as_tensor(ok, device=q.device))

def grid28(im, at):
    return F.grid_sample(im, at, padding_mode='zeros', align_corners=False)

@lru_cache(8)
def plane28(size):
    v = (torch.arange(size, device='cuda') + 0.5) * 2 / size - 1
    return torch.stack(torch.meshgrid(v, v, indexing='ij')[::-1], -1)

def decode28(field, box):
    size = field.shape[2]
    search = (plane28(size)[None] - box[:, None, None, :2]) / box[:, None, None, 2:3]
    return (grid28(field, search), search.abs().amax(-1, keepdim=True).permute(0, 3, 1, 2))

def combine28(q, zoom, sup, allow):
    base = q[:, 1:2] > 0.5
    alt = zoom[:, 1:2] > 0.5
    iou = (base & alt).sum((1, 2, 3)) / (base | alt).sum((1, 2, 3)).clamp_min(1)
    safety = allow & (iou > 0.53)
    w = (0.93 - sup).mul(9.0).clip(0.0, 1.0) * safety[:, None, None, None]
    alpha = q.new_tensor([0.72, 0.71, 0.58, 0.75, 0.74, 0.74, 0.74, 0.74])[None, :, None, None]
    mix = q + w * alpha * (zoom - q)
    mix[:, 5:8] = unit28(mix[:, 5:8])
    return (mix, iou, safety)

@torch.inference_mode()
def observe28(model, photos, flip=True):
    batch = np.stack([canvas28(im)[0] for im in photos])
    images = image28(batch)
    out = pred28(model, images, flip)
    b, ok = search28(out)
    detail = b.clone()
    detail[:, 2] = (b[:, 2] * 1.52).clip(0.16, 1.19)
    zoom = grid28(images, plane28(384)[None] * detail[:, None, None, 2:] + detail[:, None, None, :2])
    qs = pred28(model, zoom, flip)
    aligned, sup = decode28(qs, detail)
    m, iou, safe = combine28(out, aligned, sup, (b[:, 2] < 0.65) & ok)
    recent, good = search28(m)
    return NS(base=out, detail=qs, combined=m, bbox=b, box=recent, center=detail, zoom=safe, iou=iou, stable=good)

@torch.inference_mode()
def many28(model, shots, batch=6):
    pieces = []
    for j in range(0, len(shots), batch):
        pieces.append(out28(observe28(model, shots[j:j + batch])))
    return {k: np.concatenate([item[k] for item in pieces]) for k in pieces[0]}

def see37(images, model=None):
    if model is None:
        raise ValueError('camera required')
    assert images.shape[1:] == (384, 384, 3)
    return many28(model, images)

def confidence34(q):
    a = q['signals'][:, 0]
    rotation = q['rot'][:, 0:1]
    d = np.sum(rotation * q['rot'], axis=(2, 3))
    tie = d < 1.0 + 2.0 * np.cos(np.deg2rad(29.0))
    utility = q['quality']
    margin = utility[:, 0] - np.where(tie, utility, -10.0).max(1)
    return (0.55 * a[:, 1] + 0.2 * np.clip((a[:, 2] + 0.16) / 0.43, 0.0, 1.0) + 0.16 * np.clip(a[:, 3] / 0.55, 0.0, 1.0) + 0.09 * np.clip(margin / 0.13, 0.0, 1.0)).clip(0.0, 1.0)

def f29(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float32)

def reading29(x):
    return NS(combined=f29(x['combined']), box=f29(x['box']), detail=f29(x['detail']), zoom=f29(x['zoom']), center=f29(x['focus']), base=f29(x['base']))

def sphere29(n):
    i = np.arange(n)
    z = (i + 0.5) * 2.0 / n - 1.0
    angle = np.pi * (3.0 - np.sqrt(5.0)) * i
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((r * np.cos(angle), r * np.sin(angle), z))

def packedge29(x, t):
    from scipy.spatial import ConvexHull
    hull = ConvexHull(x)
    u = x[hull.vertices]
    if len(u) < 440:
        return u
    v = np.float32(sphere29(584))
    idx = np.unique((u @ v.T).argmax(0))
    return u[idx]

def samples29(g, n=32000):
    rng = np.random.default_rng(SEED29 + 41)
    tri = g.t
    pts = g.x
    f = pts[tri]
    area = np.linalg.norm(np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]), axis=1).astype('d')
    assert 1e-05 < area.sum() < 500.0
    seq = np.cumsum(area) / area.sum()
    v = (rng.random(n) + np.arange(n)) / n
    i = np.searchsorted(seq, v).clip(0, len(tri) - 1)
    rng.shuffle(i)
    s = rng.random((n, 2))
    r = np.sqrt(s[:, 0])
    w = np.column_stack([1.0 - r, r * (1.0 - s[:, 1]), r * s[:, 1]])
    x = np.einsum('ni,nij->nj', w, f[i]).astype('f')
    data = NS(x=f29(x), normal=f29(g.norm[i]), hull=f29(packedge29(g.x, g.t)), tri=i, color=None if g.color is None else f29(g.color[i]) / 255.0, n=len(x))
    return data

@lru_cache(None)
def rotations29(n=388, m=18):
    z = sphere29(n)
    y = np.repeat(np.array([[0.0, 1.0, 0.0]]), n, 0)
    x = np.cross(y, z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    angles = (np.arange(m)[None] + np.arange(n)[:, None] * 0.61319 % 1) * math.tau / m
    c = np.cos(angles)[:, :, None]
    s = np.sin(angles)[:, :, None]
    x, y = (x[:, None], y[:, None])
    q = np.stack([x * c + y * s, y * c - x * s, np.broadcast_to(z[:, None], (n, m, 3))], -1).reshape(-1, 3, 3)
    assert np.allclose(np.linalg.det(q), 1.0, atol=1e-07)
    return f29(q)

def project29(x, rot, shift, focal=FOCAL29):
    xyz = x @ rot + shift[..., None, :]
    if torch.is_tensor(focal):
        focal = focal[..., None, None]
    return (focal * xyz[..., :2] / xyz[..., 2:].clamp_min(0.025), xyz[..., 2])

def square29(q):
    lower = q.amin(-2)
    upper = q.amax(-2)
    return torch.cat([0.5 * (lower + upper), 0.5 * (upper - lower).amax(-1, keepdim=True)], -1)

def zbuffer29(obj, R, t, box, size=36, limit=13000, focal=FOCAL29, paint=False):
    """Output object occupancy, normal pointing out to the camera, relative depth and optional reference RGB."""
    multiplicity = min(limit, obj.n)
    n = multiplicity
    assert n <= 50000 and size * size < 2 ** 20 and (R.ndim == 3)
    batch = len(R)
    u, d = project29(obj.x[:n], R, t, focal)
    v = (u - box[:, None, :2]) / box[:, None, 2:3]
    pix = ((v + 1) * (0.5 * size)).floor().int()
    ok = (pix.amin(2) >= 0) & (pix.amax(2) < size) & (d > 0.04)
    where = torch.where(ok, pix[:, :, 0] + size * pix[:, :, 1], size * size).long()
    bins = ((d - t[:, None, 2] + 1.0) * 20000.0).clip(0, 40000.0).int()
    codes = bins * n + torch.arange(n, device=R.device, dtype=torch.int)
    dest = torch.full((batch, size * size + 1), 2147483647, dtype=torch.int, device=R.device)
    dest.scatter_reduce_(1, where, codes, reduce='amin')
    dest = dest[:, :-1]
    seen = dest < 2147483647
    idx = (dest % n).long()
    a = obj.normal[idx] @ R
    b = torch.where(a[:, :, 2:] > 0.0, -a, a)
    normal = torch.cat([b[:, :, :2], -b[:, :, 2:]], 2)
    depth = (d - t[:, None, 2]).gather(1, idx)
    parts = [seen[:, :, None].float(), normal, depth[:, :, None]]
    if paint:
        assert obj.color is not None
        parts.append(obj.color[idx])
    z = torch.cat(parts, 2) * seen[:, :, None]
    q = z.view(batch, size, size, -1).permute(0, 3, 1, 2)
    avg = F.avg_pool2d(q, 3, 1, 1)
    fill = (q[:, :1] < 0.5) & (avg[:, :1] > 0.46)
    return torch.where(fill, avg / avg[:, :1].clamp_min(0.02), q)

def fields29(z):
    mask = z[:, 0:1]
    n = z[:, 1:4]
    depth = z[:, 4:5]

    def change(v):
        return F.max_pool2d(v, 3, 1, 1) + F.max_pool2d(-v, 3, 1, 1)
    hard = change(mask)
    edge = torch.maximum(hard, (change(depth) * 16.0).clip(0.0, 1.0))
    seam = (change(n).square().sum(1, keepdim=True) * 0.73).clip(0.0, 1.0)
    edge = torch.maximum(edge, seam) * mask
    return (mask, n, edge)

def coarse_grid29(sampler, config=ROUGH29):
    angles = rotations29(config['directions'], config['rolls'])
    width = config['width']
    off = config['initial_distance']
    length = config['extent']
    a = []
    b = []
    c = []
    d = []
    for r in angles.split(72):
        shift = f29([0.0, 0.0, off]).expand(len(r), 3)
        uv, h = project29(sampler.hull, r, shift)
        box = square29(uv)
        box[:, 2] *= length
        z = zbuffer29(sampler, r, shift, box, width, config['n'])
        m, n, e = fields29(z)
        a.append(m.flatten(1).half())
        b.append(n.flatten(1).half())
        c.append(e.flatten(1).half())
        d.append(box)
    return NS(mask=torch.cat(a), normal=torch.cat(b), edge=torch.cat(c), initial=torch.cat(d), rotation=angles, config=config, source=sampler)

def damp29(b):
    return torch.cat([b[:, :2], b[:, 2:].clip(0.034, 1.15)], 1)

def obs29(arr):
    v, amodal, cover, line, reliable = arr[:, :5].split(1, 1)
    current = (0.62 * v + 0.38 * amodal) * (1.0 - 0.14 * cover)
    context = (0.58 + 0.42 * reliable) * v * (1.0 - cover)
    vnorm = arr[:, 5:8]
    return NS(mask=current, coverage=cover, edge=line, visible=v, quality=context, norm=vnorm)

def local_norm29(norm, rot):
    sign = norm.new_tensor([1.0, 1.0, -1.0])
    n = norm.flatten(2).transpose(1, 2)
    turned = n * sign @ rot.transpose(-2, -1) * sign
    return turned.transpose(1, 2).reshape(norm.shape)

def exp29(w):
    x, y, z = w.unbind(-1)
    t = torch.zeros_like(x)
    skew = torch.stack([t, -z, y, z, t, -x, -y, x, t], -1).reshape(*x.shape, 3, 3)
    a = w.norm(dim=-1, keepdim=True).clamp_min(1e-08).unsqueeze(-1)
    b = torch.sinc(a / math.pi)
    c = 0.5 * torch.sinc(0.5 * a / math.pi).square()
    return torch.eye(3, device=w.device) + b * skew + c * (skew @ skew)

def tilt29(c, f=FOCAL29):
    radii = c.norm(dim=-1)
    a = torch.atan2(radii, torch.ones_like(radii) * f)
    move = a / radii.clamp_min(1e-07)
    return exp29(torch.stack([c[..., 1] * move, -c[..., 0] * move, torch.zeros_like(move)], -1))

def cover29(bank, current, moves):
    field, box = current
    box = damp29(box)
    conf = bank.config
    s = conf['width']
    ctr = box[:, None, :2] + box[:, None, 2:] * moves[None, :, :2]
    rad = box[:, None, 2:] * moves[None, :, 2:]
    lens = rad * conf['extent']
    vec = torch.cat([ctr, rad], 2)
    grid = ctr[:, :, None, None] + plane28(s)[None, None] * lens[:, :, None, None]
    observation = grid28(field, grid.flatten(1, 2)).view(len(field), field.shape[1], len(moves), s, s).transpose(1, 2).reshape(-1, field.shape[1], s, s)
    m = obs29(observation)
    t = obs29(field)
    local = local_norm29(m.norm, tilt29(ctr.reshape(-1, 2)))

    def dot(x, bank):
        return (x.flatten(1).half() @ bank.T).float()
    area = t.mask.sum((1, 2, 3))[:, None] * (s / field.shape[-1]) ** 2 / lens[:, :, 0].square()
    hit = dot(m.mask, bank.mask)
    mass = bank.mask.float().sum(1)[None]
    discounts = dot(m.coverage, bank.mask)
    agree = 2.0 * hit / (area.reshape(-1, 1) + mass - 0.28 * discounts + 0.001)
    observed = dot(local * m.quality, bank.normal)
    weight = dot(m.quality, bank.mask)
    orientation = (observed - 0.64 * weight) / (hit + 0.13 * mass + 4.0)
    details = dot(m.edge, bank.edge)
    contour = (details - 0.36 * dot(m.mask, bank.edge)) / (hit + 6.0)
    gappen = 0.011 * moves[None, :, 2].log().abs() + 0.024 * moves[None, :, :2].norm(dim=2)
    allscore = (agree + conf['normal'] * orientation + conf['edge'] * contour).view(len(box), len(moves), -1) - gappen[:, :, None]
    score, pos = allscore.max(1)
    return (score, pos, vec)

def diverse29(score, angles, limit=16, separation=24.0):
    rays = angles.reshape(len(angles), 9).T.contiguous()
    threshold = 2.0 * math.cos(math.radians(separation)) + 1.0
    values = score.clone()
    used = []
    for i in range(limit):
        top = values.argmax(1)
        dot = rays[:, top].T @ rays
        values.masked_fill_(dot > threshold, -999.0)
        used.append(top)
    return torch.stack(used, 1)

def translation29(hull, rot, bbox, focal=FOCAL29, cycles=4):
    pose = hull @ rot
    span = square29(pose[..., :2])
    focus = focal if not torch.is_tensor(focal) else focal[..., None]
    goal = bbox[..., :2]
    radius = bbox[..., 2:].clip(0.022, 1.85)
    depth = (focus * span[..., 2:] / radius).clip(0.57, 33.0)
    point = goal / focus
    size = focus if not torch.is_tensor(focus) else focus[..., None, :]
    for j in range(cycles):
        z = depth[..., None, :]
        uv = size * (pose[..., :2] + point[..., None, :] * z) / (pose[..., 2:] + z).clip(min=0.04)
        box = square29(uv)
        point = point + ((goal - box[..., :2]) / focus).clip(-0.31, 0.31) * 0.87
        depth = (depth * (0.18 + 0.82 * (box[..., 2:] / radius).clip(0.6, 1.7))).clip(0.57, 33.0)
    return torch.cat([point * depth, depth], -1)

def motions29():
    return f29([[x, y, r] for x in (-0.12, 0.0, 0.12) for y in (-0.12, 0.0, 0.12) for r in (0.85, 1.0, 1.16)])

def coarse29(bank, field, box, focal=FOCAL29):
    config = bank.config
    score, move, candidate = cover29(bank, (field, box), motions29())
    top = diverse29(score, bank.rotation, config['keep'], config['separation'])
    indices = move.gather(1, top)
    boxes = candidate.gather(1, indices[:, :, None].expand(-1, -1, 3))
    rays = tilt29(boxes[:, :, :2], focal)
    rotation = bank.rotation[top] @ rays
    shift = translation29(bank.source.hull, rotation, boxes, focal)
    return NS(rot=rotation, t=shift, score=score.gather(1, top), box=boxes)

def observations29(data, config=LOCAL29):
    box = damp29(data.box)
    patch = box.clone()
    patch[:, 2] *= config['crop']
    n = config['size']
    grid = box[:, None, None, :2] + plane28(n)[None] * patch[:, None, None, 2:]
    broad = grid28(data.combined, grid)
    if hasattr(data, 'detail'):
        mid = data.center[:, None, None, :2]
        scale = data.center[:, None, None, 2:]
        loc = (grid - mid) / scale
        fine = grid28(data.detail, loc)
        safety = (1.0 - loc.abs().amax(-1, keepdim=True)).mul(7.0).clip(0.0, 1.0).permute(0, 3, 1, 2)
        broad = broad + 0.42 * data.zoom[:, None, None, None] * safety * (fine - broad)
        broad[:, 5:] = unit28(broad[:, 5:])
    return NS(target=broad, patch=patch, source=box)

def chosen29(h, k):
    values, order = torch.topk(h.score, k, dim=1, largest=True, sorted=True)
    indices = torch.arange(len(order), device='cuda')[:, None]
    return NS(**{name: a[indices, order] for name, a in vars(h).items()})

def alignment29(z, fields, config=LOCAL29):
    m, n, line = fields29(z)
    reader = obs29(fields)
    area = m.sum((1, 2, 3)).clip(min=4.0)
    covered = (m * reader.coverage).sum((1, 2, 3))
    hit = (m * reader.mask).sum((1, 2, 3))
    true_mass = reader.mask.sum((1, 2, 3))
    dice = 2.0 * hit / (true_mass + area - 0.32 * covered).clip(min=8.0)
    norm = (n * reader.norm).sum(1, keepdim=True).clip(-1.0, 1.0)
    adjusted = (norm - 0.64).clip(-0.99, 0.36)
    score = (m * reader.quality * adjusted).sum((1, 2, 3)) / (hit + 0.13 * area + 4.0)
    observed = 0.6 * reader.edge + 0.4 * F.max_pool2d(reader.edge, 3, 1, 1)
    seam = (line * (observed - 0.43 * reader.mask)).sum((1, 2, 3)) / (hit + 16.0)
    cost = dice + config['normal'] * score + config['line'] * seam
    return torch.stack([cost, dice, score, seam, covered / area], -1)

def score_dynamic29(samples, image, R, box, idx, focal=FOCAL29, config=LOCAL29):
    assert R.ndim == 3 and idx.ndim == 1
    patches = image.patch[idx]
    t = translation29(samples.hull, R, box, focal)
    stats = []
    for j in range(0, len(R), config['render_batch']):
        sl = slice(j, j + config['render_batch'])
        z = zbuffer29(samples, R[sl], t[sl], patches[sl], size=config['size'], limit=config['points'], focal=focal)
        stats.append(alignment29(z, image.target[idx[sl]], config))
    quality = torch.cat(stats, 0)
    span = (box[:, :2] - patches[:, :2]).abs().amax(1) + box[:, 2]
    quality[:, 0] -= (span / patches[:, 2] - 0.97).clip(min=0.0) * 0.32
    return (t, quality)

def noise29(iteration, config=LOCAL29):
    rng = np.random.default_rng(SEED29 + iteration * 31 + 13)
    n = config['antithetic']
    v = rng.normal(size=(n, 6))
    v[0::3, :3] *= 0.1
    v[1::3, 3:] *= 0.15
    v[-1, :] = 0.0
    v[-1, iteration % 6] = 1.5
    v *= np.float32([0.083, 0.083, 0.083, 0.052, 0.052, 0.075]) * (0.11 + 0.89 * (1.0 - iteration / max(1, config['iterations'] - 1)) ** 1.55)
    return f29(np.concatenate([v, -v]))

def evolve29(R, B, delta):
    v = exp29(delta[:, :3])
    rot = R[:, None] @ v[None]
    shift = B[:, None, :2] + B[:, None, 2:] * delta[None, :, 3:5]
    size = B[:, None, 2:] * delta[None, :, 5:6].exp()
    return (rot, torch.cat([shift, size.clip(0.02, 1.3)], -1))

@torch.no_grad()
def advance29(samples, data, raw, focal=FOCAL29, config=LOCAL29):
    image = observations29(data, config)
    state = chosen29(raw, config['initial'])
    row = len(data.box)
    n = config['initial']
    R = state.rot.reshape(-1, 3, 3)
    B = state.box.reshape(-1, 3)
    idx = torch.arange(row, device=R.device)[:, None].expand(row, n).flatten()
    T, statistics = score_dynamic29(samples, image, R, B, idx, focal, config)
    start = statistics[:, 0].clone()

    def stack(z):
        return z.reshape(row, n, *z.shape[1:])
    for j in range(config['iterations']):
        if j in (4, 8):
            left = max(config['final'], n * 2 // 3)
            if left < n:
                s = stack(statistics)[:, :, 0].topk(left, 1).indices
                keep = (s + n * torch.arange(row, device='cuda')[:, None]).flatten()
                R, B, T, statistics, start, idx = [arr[keep] for arr in (R, B, T, statistics, start, idx)]
                n = left
        moves = noise29(j, config)
        d = len(moves)
        test, box = evolve29(R, B, moves)
        shift, metrics = score_dynamic29(samples, image, test.reshape(-1, 3, 3), box.reshape(-1, 3), idx.repeat_interleave(d), focal, config)
        winner, pick = metrics[:, 0].view(-1, d).max(1)
        ok = winner > statistics[:, 0]
        where = torch.arange(len(ok), device='cuda')
        loc = where * d + pick
        R = torch.where(ok[:, None, None], test[where, pick], R)
        B = torch.where(ok[:, None], box[where, pick], B)
        T = torch.where(ok[:, None], shift[loc], T)
        statistics = torch.where(ok[:, None], metrics[loc], statistics)
    result = NS(rot=stack(R), t=stack(T), box=stack(B), score=stack(statistics[:, 0]), dice=stack(statistics[:, 1]), normal=stack(statistics[:, 2]), edge=stack(statistics[:, 3]), hidden=stack(statistics[:, 4]), initial=stack(start))
    assert torch.all(result.score >= result.initial)
    return chosen29(result, config['final'])

def tensors29(z):
    return {k: v.detach().cpu().numpy() for k, v in vars(z).items() if torch.is_tensor(v)}

@torch.inference_mode()
def guess29(g, obs, focal=FOCAL29):
    data = reading29(obs)
    obj = samples29(g)
    bank = coarse_grid29(obj)
    broad = coarse29(bank, data.combined, data.box, focal)
    local = advance29(obj, data, broad, focal)
    p = tensors29(local)
    p.update({'wide_' + name: v for name, v in tensors29(broad).items()})
    assert np.allclose(np.linalg.det(p['rot']), 1.0, atol=1e-05)
    assert np.min(p['t'][:, :, 2]) > 0.49
    return p

def reference30(g):
    num = np.arange(1, len(g.t) + 1)
    assert num.max() < 500000
    tag = np.stack((num % 256, num // 256 % 256, num // 65536), 1).astype('u1')
    return NS(mesh=g, colors=tag, tri=g.t, vertices=g.x, normals=g.norm, anchor=g.x[g.t[:, 0]])

def sample30(a, uv):
    uv = np.ascontiguousarray(uv - 0.5, dtype='f')
    return cv2.remap(a, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

def blur30(x, a):
    return cv2.GaussianBlur(x, (0, 0), a, borderType=cv2.BORDER_REPLICATE)

def vector30(x):
    return x / np.sqrt(np.maximum(1e-10, np.sum(x * x, axis=-1, keepdims=True)))

def tensor30(values, smoothing=0.9):
    a = blur30(values.astype('f'), smoothing)
    dx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    if dx.ndim == 3:
        return np.stack([np.sum(dx ** 2, 2), 2.0 * np.sum(dx * dy, 2), np.sum(dy ** 2, 2)], 2)
    return np.dstack((dx ** 2, 2.0 * dx * dy, dy ** 2))

@lru_cache(12)
def pixels30(n):
    y, x = np.mgrid[:n, :n].astype('f') + 0.5
    return np.stack([x, y], axis=-1)

def window30(photo, data, i, settings=FINE30):
    box = np.float32(data['box'][i]).copy()
    box[2] = np.clip(box[2], 0.04, 1.15) * settings['extra']
    n = settings['window']
    k = 0.5 * n / box[2]
    center = box[:2]
    unit = (pixels30(n) - 0.5 * n) / k + center
    h, w = photo.shape[:2]
    pix = (max(h, w) * unit + np.float32([w, h])) * 0.5
    rgb = photo.astype('f') / 255.0
    target = sample30(rgb, pix)

    def fetch(a, p):
        return np.concatenate([sample30(chunk.transpose(1, 2, 0).astype('f'), p) for chunk in np.split(a, 2)], -1)
    fields = fetch(data['combined'][i], (unit + 1.0) * 96.0)
    if data.get('zoom') is not None and bool(data['zoom'][i]):
        detail = data['focus'][i]
        sub = (unit - detail[:2]) / detail[2]
        close = fetch(data['detail'][i], (sub + 1.0) * 96.0)
        strength = np.clip((0.98 - abs(sub).max(2, keepdims=True)) * 10.0, 0.0, 1.0) * 0.64
        fields += strength * (close - fields)
    v, entire, occ, line, quality = fields[:, :, :5].transpose(2, 0, 1)
    v = v.clip(0.0, 1.0)
    occ = occ.clip(0.0, 1.0)
    fg = 0.6 * v + 0.4 * entire.clip(0.0, 1.0)
    mask = blur30(fg, 1.04)
    normal = vector30(fields[:, :, 5:])
    g = tensor30(target, 0.87)
    g = blur30(g, 0.51)
    magnitude = np.sqrt(np.maximum(g[:, :, 0] + g[:, :, 2], 0.0))
    response = magnitude[mask > 0.35]
    level = max(0.058, float(np.quantile(response, 0.84)) if len(response) else 0.1)
    g = g / (level * level)
    return NS(side=n, scale=float(k), center=center.astype('d'), rgb=target, fg=fg, visible=v, shape=mask, cover=occ, quality=quality, normal=normal, line=line, structure=g, edge=blur30(line, 0.7), fx=settings['focus'] * float(k), focal=settings['focus'], pp=np.float64([n * 0.5, n * 0.5]) - center * float(k))

def projection30(model, q, R, T, drop=()):
    xyz = model.vertices @ np.float32(R) + np.float32(T)
    z = xyz[:, 2]
    assert z.min() > 0.006
    uv = xyz[:, :2] * (q.fx / z[:, None]) + np.float32(q.pp)
    indices = model.tri
    palette = model.colors
    if len(drop):
        cond = ~np.isin(model.mesh.owner, list(drop))
        indices = indices[cond]
        palette = palette[cond]
        assert len(indices)
    render = worker23().render(q.side, uv[indices], 1.0 / z[indices], palette, 0)
    face = render.astype('i') @ np.int32([1, 256, 65536]) - 1
    mask = face >= 0
    c = model.normals @ np.float32(R)
    ids = np.where(mask, model.mesh.owner[face], 0) if model.mesh.owner is not None else None
    dirs = c[face]
    ray = (pixels30(q.side) - np.float32(q.pp)) / q.fx
    plane = np.sum(c * xyz[model.tri[:, 0]], 1)
    den = (dirs[:, :, :2] * ray).sum(-1) + dirs[:, :, 2]
    good = mask & (abs(den) > 1e-06)
    depth = np.where(good, plane[face] / np.where(good, den, 1.0), 0.0)
    depth = np.where(mask, np.clip(depth, z.min(), z.max()), 0.0).astype('f')
    n = np.where((dirs[:, :, 2] > 0.0)[:, :, None], -dirs, dirs)
    n[:, :, 2] *= -1.0
    n *= mask[:, :, None]
    return NS(mask=mask, face=face, depth=depth, norm=n, ids=ids)

def outline30(im):
    mask = im.mask.astype('u1')
    edge = mask > cv2.erode(mask, np.ones((3, 3), 'u1'))
    y, x = np.where(edge)
    field = blur30(mask.astype('f'), 1.23)
    u = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)[y, x]
    v = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)[y, x]
    grad = np.stack([u, v], 1)
    length = np.linalg.norm(grad, axis=1)
    keep = (length > 0.087) & (x > 2) & (y > 2) & (x + 3 < mask.shape[1]) & (y + 3 < mask.shape[0])
    x = x[keep]
    y = y[keep]
    n = vector30(grad[keep])
    shift = ((0.5 - field[y, x]) / length[keep]).clip(-1.03, 0.48)
    uv = np.float32(np.column_stack([x, y]) + 0.5) + shift[:, None] * n
    return (uv, n, im.depth[y, x], np.ones(len(x), 'f'))

def interior30(im, t):
    mask = im.mask.astype('u1')
    ok = cv2.erode(mask, np.ones((5, 5), 'u1')) > 0
    z = np.where(im.mask, im.depth - t[2], 0.0).astype('f')
    tensor = tensor30(z * 8.0, 0.82) + tensor30(im.norm, 0.82) * 0.65
    if im.ids is not None:
        branches = im.ids.astype('f')
        ix = np.where((cv2.erode(branches, None) != cv2.dilate(branches, None)) & ok)
        part = tensor30(branches, 0.77)
        value = part[ix]
        tensor[ix] += value / (value[:, 0:1] + value[:, 2:3] + 9e-05) * 0.038
    a, b, d = tensor.transpose(2, 0, 1)
    gap = np.sqrt(np.maximum((a - d) ** 2 + b * b, 0))
    level = np.sqrt(np.maximum((a + d + gap) * 0.5, 0))
    peak = level >= cv2.dilate(level, np.ones((3, 3), 'u1')) * 0.89
    y, x = np.where(ok & peak & (level > 0.114) & (gap > 0.32 * (a + d)))
    angle = 0.5 * np.arctan2(b[y, x], a[y, x] - d[y, x])
    n = np.column_stack([np.cos(angle), np.sin(angle)])
    uv = np.column_stack([x, y]).astype('f') + 0.5
    w = (level[y, x] * 3.5).clip(0.33, 1.0)
    return (uv, n, im.depth[y, x], w)

def correspondences30(frame, t, settings=FINE30):
    sets = []
    for data, num, tag in [(outline30(frame), settings['outline'], 1.0), (interior30(frame, t), settings['interior'], 0.0)]:
        a, n, z, w = data
        if len(a) > num:
            keep = np.linspace(0, len(a) - 1, num).astype(int)
            a, n, z, w = [v[keep] for v in data]
        sets.append([a, n, z, w, np.full(len(z), tag, 'f')])
    return NS(**dict(_riboo_zip39(['uv', 'vec', 'z', 'weight', 'rim'], [np.concatenate(vals) for vals in _riboo_zip39(*sets, strict=True)], strict=True)))

def direction30(field, n):
    a, b, d = field.transpose(2, 0, 1)
    x, y = n.T
    return np.sqrt(np.maximum(0.0, a * x[:, None] ** 2 + b * (x * y)[:, None] + d * y[:, None] ** 2))

def ribbons30(q, pts, rad, prior):
    axis = np.arange(-rad, rad + 1, dtype='f')
    pos = pts.uv[:, None] + pts.vec[:, None] * axis[None, :, None]
    gradient = direction30(sample30(q.structure, pos), pts.vec)
    response = gradient / (gradient + 0.41)
    span = pts.vec[:, None] * 2.6
    left = sample30(q.shape, pos - span)
    right = sample30(q.shape, pos + span)
    cross = (right - left).clip(0.0, 1.0)
    clear = 1.0 - sample30(q.cover, pos).clip(0.0, 1.0) * 0.92
    ridge = sample30(q.edge, pos)
    rim = pts.rim[:, None]
    cell = (0.6 * response + 0.34 * cross + 0.06 * ridge) * (0.31 + 0.69 * right) * (1.0 - 0.65 * left)
    internal = (0.85 * response + 0.15 * ridge) * (0.33 + 0.67 * np.minimum(left, right))
    evidence = (rim * cell + (1.0 - rim) * internal) * clear
    sigma = max(0.8, rad * prior)
    nearest = np.exp(-0.5 * (axis / sigma) ** 2).astype('f')
    unit = np.maximum(0.0, evidence - evidence.min(1)[:, None] * 0.81)
    likelihood = np.maximum(unit - 0.02, 0.0) ** 2.3 * nearest
    mass = likelihood.sum(1).clip(0.0001)
    move = (likelihood * axis).sum(1) / mass
    uncert = (likelihood * (axis - move[:, None]) ** 2).sum(1) / mass
    rim = pts.rim
    weight = pts.weight * (0.41 + 0.59 * rim) * unit.max(1) ** 1.5 / (1.0 + uncert / (sigma * sigma))
    middle = evidence[:, rad]
    return NS(dx=move, weight=weight, agree=middle, edge=response[:, rad], spread=uncert, confidence=mass)

def evaluation30(frame, q, pts, move):
    m = frame.mask
    if not m.any() or len(pts.uv) < 2:
        return np.float64([-4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    prob = q.fg
    missed = q.cover[m].sum()
    shared = prob[m].sum()
    area = m.sum()
    overlap = 2.0 * shared / max(1.0, area - 0.18 * missed + prob.sum())
    mask = (q.quality[m] * 0.42 + 0.58) * q.visible[m] * (1.0 - q.cover[m])
    signed = np.sum(q.normal[m] * frame.norm[m], 1).clip(-1.0, 1.0)
    angular = (np.clip(signed - 0.59, -0.95, 0.41) * mask).sum() / (shared + 0.11 * area + 2.0)
    rim = pts.rim > 0.5

    def average(a, where):
        return float(np.mean(a[where])) if where.any() else 0.0
    outside = average(move.agree, rim)
    inner = average(move.agree, ~rim)
    agree = average(move.edge, rim)
    inside = average(move.edge, ~rim)
    score = overlap + 0.53 * angular + 0.4 * outside + 0.235 * inner + 0.11 * agree + 0.12 * inside
    return np.float64([score, overlap, angular, outside, inner, agree, inside])

def differential30(q, pts, T):
    ray = (pts.uv - q.pp) / q.fx
    p = np.column_stack([ray, np.ones(len(ray))]) * pts.z[:, None]
    xy = pts.vec * (q.fx / pts.z[:, None].clip(0.025))
    grad = np.column_stack([xy, -(xy * ray).sum(1)])
    return np.column_stack([np.cross(p - T, grad), grad])

def step30(q, pts, R, T, move, iteration):
    if len(pts.z) < 20 or move.weight.sum() < 2.5:
        return (R, T, 0.0)
    jac = differential30(q, pts, T)
    weight = move.weight.astype('d')
    H = jac.T @ (jac * weight[:, None])
    target = jac.T @ (move.dx * weight)
    damp = np.diag(H) * 0.04 + np.float64([6.0, 6.0, 6.0, 35.0, 35.0, 10.0])
    motion = np.linalg.solve(H + np.diag(damp), target)
    dev = np.abs(jac @ motion - move.dx)
    reweight = weight / (1.0 + (dev / max(1.0, 0.83 * np.median(dev) + 0.35)) ** 2)
    step = np.linalg.solve(jac.T @ (jac * reweight[:, None]) + np.diag(0.44 * damp), jac.T @ (reweight * move.dx))
    step *= min(1.22, 0.09 / max(1e-08, np.linalg.norm(step[:3])), 0.1 / max(0.001, np.linalg.norm(step[3:])))
    rotation = R @ cv2.Rodrigues(step[:3])[0].T
    t = T + step[3:]
    if t[2] < 0.52:
        return (R, T, 0.0)
    return (rotation, t, float(np.linalg.norm(step)))

def trace30(model, q, R, T, settings=FINE30):
    paths = []
    r = np.float64(R)
    t = np.float64(T)
    for j in range(settings['cycles'] + 1):
        frame = projection30(model, q, r, t)
        pts = correspondences30(frame, t, settings)
        phase = 1.0 - j / settings['cycles']
        rad = int(round(2.7 + 7.3 * phase ** 1.34))
        if not len(pts.z):
            paths.append((r, t, np.float64([-4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])))
            break
        proposed = ribbons30(q, pts, rad, 0.61)
        grade = evaluation30(frame, q, pts, proposed)
        paths.append((r, t, grade))
        if j >= settings['cycles']:
            break
        r, t, delta = step30(q, pts, r, t, proposed, j)
        if delta < 2.5e-05:
            break
    return paths

def refine30(model, q, rot, t, settings=FINE30):
    origin = []
    result = []
    index = []
    bonus = []
    for r, v in _riboo_zip39(rot[:settings['candidates']], t[:settings['candidates']], strict=True):
        trials = trace30(model, q, r, v, settings)
        start = trials[0]
        k = int(np.argmax([a[2][0] for a in trials]))
        origin.append(start)
        result.append(trials[k])
        index.append(k)
        bonus.append((trials[k][2] - start[2]).tolist())

    def pack(log):
        r, t, p = map(np.stack, zip(*log))
        return dict(rot=r, t=t, signals=p)
    data = pack(result)
    data.update({'before_' + k: v for k, v in pack(origin).items()})
    data['step'] = np.int32(index)
    data['bonus'] = np.float64(bonus)
    return data

def chroma32(p):
    y = p.mean(2, keepdims=True)
    return np.concatenate([(p - y) / (0.26 + y), y * 0.85], 2)

def color32(g, im, q):
    if g.color is None or not im.mask.any():
        return 0.0
    pix = im.mask & (q.visible > 0.32) & (q.cover < 0.45)
    if int(pix.sum()) < 20:
        return 0.0
    intended = g.palette[im.ids] / 255.0
    a = chroma32(intended)[pix]
    b = chroma32(q.rgb)[pix]
    shift = np.median(a - b, 0, keepdims=True).clip(-0.23, 0.23)
    dist = np.linalg.norm(a - b - shift * 0.82, axis=1)
    contrast = (a - np.mean(a, axis=0)) * (b - np.mean(b, axis=0))
    dot = float(contrast.mean() / max(float(np.std(a - a.mean(0)) * np.std(b - b.mean(0))), 0.002))
    return 0.67 * float(np.mean(np.exp(-dist * 3.3))) + 0.33 * np.clip(dot, -1.0, 1.0)

def multilens32(g, images, obs, initial, cfg=CAM32):
    model = reference30(g)
    results = []
    for j, image in enumerate(images):
        pack = []
        for focal in cfg['lens']:
            conf = dict(FINE30, focus=focal, cycles=cfg['cycle'], candidates=cfg['choices'])
            q = window30(image, obs, j, conf)
            t = initial['t'][j].copy()
            t[:, 2] = (t[:, 2] * focal / cfg['base']).clip(0.58, 42.0)
            poses = refine30(model, q, initial['rot'][j], t, conf)
            for i, (rot, v, fit) in enumerate(_riboo_zip39(poses['rot'], poses['t'], poses['signals'], strict=True)):
                local = initial['score'][j, i]
                color = color32(g, projection30(model, q, rot, v), q) if g.color is not None else 0.0
                score = fit[0] + 0.4 * local + cfg['color_weight'] * color
                pack.append(dict(rot=rot, t=v, signals=fit, quality=float(score), focal=focal, initial=float(local), color=float(color), rank=i))
        pack.sort(key=lambda x: -x['quality'])
        assert np.isfinite(pack[0]['quality'])
        results.append({k: np.stack([p[k] for p in pack]) for k in pack[0]})
    merged = {k: np.stack([d[k] for d in results]) for k in results[0]}
    assert np.allclose(np.linalg.det(merged['rot']), 1.0, atol=0.0001)
    return merged

def break35(q, key):
    return {k.split('__', 1)[1]: v for k, v in q.items() if k.startswith(key + '__')}

def camera_keys34(q, k, known):
    quality = q['quality']
    if not known:
        quality = quality - CAM32['color_weight'] * q['color']
    rank = np.argsort(-quality, axis=1, kind='stable')[:, :k]
    rows = np.arange(len(rank))[:, None]
    sample = {name: q[name][rows, rank] for name in ('rot', 't', 'focal', 'rank', 'signals', 'color', 'initial')}
    sample.update(original=rank, quality=quality[rows, rank])
    return sample

def increment35(q, pts, r, t, h):
    if len(pts.z) < 36 or np.sum(h.weight) < 2.0:
        return (r, t, q.focal, False)
    j = differential30(q, pts, t)
    df = ((pts.uv - q.pp) * pts.vec).sum(1) + j[:, 5] * t[2]
    j = np.column_stack([j, df])
    w = h.weight.astype('d') * (0.8 + 0.2 * pts.rim)
    dx = h.dx.astype('d')
    damp = (j * j * w[:, None]).sum(0) * np.float64([0.009, 0.009, 0.009, 0.007, 0.007, 0.007, 0.015]) + np.float64([4.0, 4.0, 4.0, 12.0, 12.0, 10.0, 15.0])

    def solve(a):
        return np.linalg.solve(j.T @ (a[:, None] * j) + np.diag(damp), j.T @ (dx * a))
    step = solve(w)
    for i in range(2):
        diff = np.abs(j @ step - dx)
        w2 = w / (1.0 + (diff / max(0.55, 0.24 + 1.45 * np.median(diff))) ** 2)
        step = solve(w2)
    step *= min(1.36, 0.07 / max(1e-05, np.linalg.norm(step[:3])), 0.13 / max(0.0001, np.linalg.norm(step[3:6])), 0.18 / max(0.001, abs(step[6])))
    focal = np.clip(q.focal * math.exp(step[6]), 1.02, 9.5)
    off = t + step[3:6]
    off[2] *= focal / q.focal
    if off[2] < 0.545 or off[2] > 50.0:
        return (r, t, q.focal, False)
    return (r @ cv2.Rodrigues(step[:3])[0].T, off, float(focal), bool(np.linalg.norm(step) > 0.0003))

def trace35(ref, image, obs, j, rot, t, focal):
    cfg = dict(CONFIG35, focus=focal)
    inp = {k: obs[k] for k in ('box', 'combined')}
    q = window30(image, inp, j, cfg)
    r = np.float64(rot)
    v = np.float64(t)
    best = None
    for k in range(cfg['cycles'] + 1):
        draw = projection30(ref, q, r, v)
        pts = correspondences30(draw, v, cfg)
        rad = [8, 7, 6, 5, 4, 4, 3, 3][k]
        if not len(pts.z):
            if best is None:
                return dict(rot=r, t=v, focal=focal, signals=np.float64([-4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), iteration=0, gain=0.0, weight=0.0)
            break
        h = ribbons30(q, pts, rad, 0.57)
        val = evaluation30(draw, q, pts, h)
        if k == 0:
            origin = val[0]
        score = float(val[0] - 0.0035 * abs(math.log(q.focal / focal)))
        if best is None or score > best[0]:
            best = (score, dict(rot=r, t=v, focal=q.focal, signals=val, iteration=k, gain=score - origin, weight=float(h.weight.sum() / len(h.weight))))
        if k == cfg['cycles']:
            break
        r, v, new, alive = increment35(q, pts, r, v, h)
        if not alive:
            break
        q.fx = q.scale * new
        q.focal = new
    return best[1]

def solve35(g, rgb, obs, details, styles):
    ref = reference30(g)
    index = np.arange(len(rgb))
    out = {}
    memo = {}
    for key in styles:
        ranks = camera_keys34(details, 3, key == 'color')
        picked = ranks['original'][:, 0]
        data = []
        for j, m in enumerate(picked):
            if (j, m) not in memo:
                memo[j, m] = trace35(ref, rgb[j], obs, j, details['rot'][j, m], details['t'][j, m], float(details['focal'][j, m]))
            data.append(memo[j, m])
        row = {k: np.stack([q[k] for q in data]) for k in data[0]}
        row['primary'] = picked
        for k, v in row.items():
            out[key + '__' + k] = v
    return out

def fit38(g, rgb, obs):
    initial = guess29(g, obs, CAM32['base'])
    q = multilens32(g, rgb, obs, initial)
    narrow = break35(solve35(g, rgb, obs, q, ['color']), 'color')
    reduced = camera_keys34(q, 3, True)
    assert np.array_equal(reduced['original'][:, 0], narrow['primary'])
    for k in ['t', 'rot', 'focal']:
        reduced['first_' + k] = reduced[k][:, 0].copy()
        reduced[k][:, 0] = narrow[k]
    reduced['tuned_quality'] = narrow['signals']
    reduced['tuned_gain'] = narrow['gain']
    assert np.isfinite(reduced['t']).all() and np.allclose(np.linalg.det(reduced['rot']), 1.0, atol=0.0001)
    return reduced

def raster29(g, R, t, size=384, focal=FOCAL29, skip=()):
    assert size <= 1024 and np.shape(R) == (3, 3) and (np.shape(t) == (3,))
    x = g.x @ R + np.asarray(t)
    z = x[:, 2]
    keep = z[g.t].min(1) > 0.015
    if len(skip):
        assert g.owner is not None
        keep &= ~np.isin(g.owner, np.asarray(skip))
    u = (1.0 + focal * x[:, :2] / z[:, None].clip(0.015)) * (0.5 * size)
    tags = np.where(keep)[0] + 1
    assert len(tags) < 500000 and len(g.t) < 16777215
    col = np.column_stack((tags % 256, tags // 256 % 256, tags // 65536)).astype('u1')
    tri = g.t[keep]
    if not len(tri):
        return np.full([size, size], -1, 'i')
    canvas = worker23().render(size, u[tri], 1.0 / z[tri], col, 0)
    return canvas.astype('i') @ np.int32([1, 256, 65536]) - 1

def basis23(a=36, e=32, r=0):
    a, b, c = np.deg2rad([a, e, r])
    x = np.float32([np.cos(a), 0, np.sin(a)])
    y = np.float32([-np.sin(b) * np.sin(a), np.cos(b), np.sin(b) * np.cos(a)])
    return np.stack([np.cos(c) * x + np.sin(c) * y, -np.sin(c) * x + np.cos(c) * y, np.cross(x, y)])

def initialize37():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    random.seed(SEED29)
    torch.manual_seed(SEED29)
    np.random.seed(SEED29)

@lru_cache(4)
def model37(key):
    info = cfg['stages'][key]
    with np.load(BASE / 'cad' / (key + '.npz'), allow_pickle=False) as x:
        return NS(**info, **dict(x))

def _riboo_zip39(*args, strict=False):
    if not strict:
        yield from zip(*args)
        return
    from itertools import zip_longest
    marker=object()
    for group in zip_longest(*args,fillvalue=marker):
        if any(item is marker for item in group):
            raise ValueError("zip arguments have different lengths")
        yield group
