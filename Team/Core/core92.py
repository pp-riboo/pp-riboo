from copy import deepcopy as deepcopy
from functools import lru_cache as lru_cache
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list as nested
from scipy.optimize._lsap import linear_sum_assignment as linear_sum_assignment
from types import SimpleNamespace as NS
from types import SimpleNamespace as Space41
import PIL.Image as Image
import base64 as base64
import cv2 as cv2
import io as io
import math as math
import numpy as np
import struct as struct
import subprocess as subprocess
import time as time
import torch as torch
import torch.nn as nn
import torch.nn.functional as F
LAYOUT28=['visible', 'entire', 'cover', 'line', 'quality', 'nx', 'ny', 'nz']
MIN35=8
REGION35={'resolution': 48, 'minimum': 8, 'pad': 1.52, 'least': 26.0, 'channels': 'RGB (3), estimated visible/full/cover/line/quality/world-normal (8), nominal normal/color/depth (7), surface flag (1), after removing this instance normal/color/depth (7), lower flag (1), subject (1).', 'spatial': 'Square around visible projection. UI positions are in the 384x384 original projection, pixel centers. Every reported site belongs to the rendered instance. Unseen surfaces are not candidates.', 'mask': 'Training only. 0 ignore, 1 observed intact, 2 observed change, 3 opaque occluder, 4 wrong projection. Color permutation, wrong pose and scale treatment never depend on evaluation labels.'}
PATCH35=48
RELATE35={'minimum': 28, 'full': 0.087, 'off': 0.24, 'shade': 0.53, 'lower_exposure': 0.62, 'upper_exposure': 1.42, 'selection': 'Compute a separate material agreement weight at every site from the other visible projected instances. Trim dark boundaries, low support and suspected occlusion. Compare chroma and robust exposure. Back off to uncolored evidence when fewer than three reliable neighboring sites or the palette is not supported. The possibly missing site is excluded completely.'}
DEC35={'width': 256, 'sampling': 144, 'point': 'Highest observed change inside the projected part. Every mark resolves to a pixel owned by that instance. A weak score cannot certify a normal assembly.', 'development': {'ordinary': 0.05, 'cautious': 0.02, 'select': 'Among learned responses only. Four-fold product grouped development estimates of correct slot and point, normal false alarms, early partial target accuracy and pair order. Max center at .05 normal budget. Same method for both cuts. Fixed selection separately for nominal color and plain geometry.', 'target': 'One omitted part. Observable >=24 pixels in unoccluded nominal slot, at least 10 pixels with RGB delta >=8 in 384-pixel square. A correct pixel and a correct slot must occur together. No credit for predicting the right answer when the two inputs are identical.', 'controls': 'Report all predictions, including invisible pairs, small and partial. Do not infer assembly approval from missing negative evidence. The final threshold is computed on all nominal development renderings only. Real photo calibration remains unverified.'}}
RESEARCH35={'program': 'Part verification with a common RF-DETR-Seg Small / internal DINOv2 observation and a 48-pixel point head. Upper is the ablation. Behind gets structural evidence under the expected surface. No part, product, view or file IDs pass to the network.', 'dropout_color': 0.44, 'seed': 353041, 'predict': 'Report only a projected site. Combine the learned per-site change logit with the local peak. Re-cut on the same development nominal budget for each method.', 'objective': 'Local intact/changed/occluded/misaligned classification, balanced site evidence, ranking hardest other visible instance per image, point localization. No appearance-only guarantee that an assembly is complete.'}
COMPARE38={'variants': ['refocused', 'neighbor-warm-upper', 'neighbor-warm-behind', 'neighbor-course-upper', 'neighbor-course-behind'], 'placement': ['whole', 'last'], 'definition': 'Repeat the 35 comparison on the supplied manual state, optionally restricting the first prediction to newly installed parts. Always use the corresponding fixed 35 color development threshold, never the earlier personal cases or synthetic comparison.', 'report': 'The primary system is the 35 grouped-dev winner across all slots. Compare the other modes for diagnosis. Another predeclared request-only condition requires high pose support, sufficient area, low predicted obstruction and location stability. It is never used to assert a correct assembly.', 'min_area': 24, 'max_occlusion': 0.45, 'max_outlier': 0.45, 'minimum_pose': 0.7, 'min_margin': 0.03, 'automatic': False}
FOCAL29=1.516
SEED29=291304
ROUGH29={'directions': 388, 'rolls': 18, 'width': 32, 'extent': 1.29, 'n': 14500, 'initial_distance': 2.1, 'keep': 16, 'separation': 24.0, 'normal': 0.58, 'edge': 0.09}
LOCAL29={'size': 48, 'crop': 1.49, 'iterations': 12, 'antithetic': 5, 'initial': 15, 'final': 6, 'points': 23200, 'normal': 0.52, 'line': 0.14, 'render_batch': 72}
CAM32={'base': 2.4, 'lens': [1.49, 2.95, 6.8], 'cycle': 8, 'choices': 4, 'color_weight': 0.26, 'reliability': 'A surface match is a hypothesis. Never use a slot unobserved by the camera to certify the assembly.', 'selection': 'Coarse initialization in full rotation space. Try several focal lengths for each rotation with iterative contour refinement. Optional agreement with nominal surface color. No calibrated camera input or measured pose.'}
FINE30={'window': 184, 'extra': 1.38, 'outline': 425, 'interior': 640, 'focus': 1.516, 'cycles': 9, 'candidates': 4, 'fit': 'Image gradients parallel to the rendered edge normal plus predicted foreground and surface discontinuities. Robust least squares on local rigid motion. Score without camera supervision.'}
CONFIG35={'window': 296, 'extra': 1.29, 'outline': 680, 'interior': 1024, 'focus': 1.516, 'cycles': 7, 'candidates': 4, 'fit': 'Image gradients parallel to the rendered edge normal plus predicted foreground and surface discontinuities. Robust least squares on local rigid motion. Score without camera supervision.'}
SIDE=576
ACTIONS=['missing', 'moveR', 'moveL', 'moveF', 'moveB', 'turn90', 'turn-90', 'turn180']
VIEWS40=[[36, 32], [0, 13], [45, 13], [90, 13], [135, 13], [180, 13], [225, 13], [270, 13], [315, 13], [0, 37], [45, 37], [90, 37], [135, 37], [180, 37], [225, 37], [270, 37], [315, 37], [0, 61], [45, 61], [90, 61], [135, 61], [180, 61], [225, 61], [270, 61], [315, 61], [0, 82]]
PROTOCOL40={'size': 164, 'angles': [[36, 32], [0, 13], [45, 13], [90, 13], [135, 13], [180, 13], [225, 13], [270, 13], [315, 13], [0, 37], [45, 37], [90, 37], [135, 37], [180, 37], [225, 37], [270, 37], [315, 37], [0, 61], [45, 61], [90, 61], [135, 61], [180, 61], [225, 61], [270, 61], [315, 61], [0, 82]], 'focal': 2.4, 'fill': 0.765, 'strategy': 'Select a visible direction for currently added sites or specifically requested parts. Use expected area and normal / material contrast to the object behind each part. Favor newly accessible sites on the second shot and avoid repeated viewing directions. The installed part, not a user photo, defines this preview. Camera position is relative to the digital model.', 'control': 'Fixed 36 degree azimuth and 32 degree elevation. Compare a single planned view and a complementary view at the same nominal framing. Positive elevations only. No camera labels, no CAD motion correction or real-world stability assumptions.', 'verification': 'After locking the angle choices, independently rasterize at 384 and test in perturbed views. At least 24 visible pixels and at least 10 inside the expected part varying by 8 levels after a one-part removal. Report repeated joined assemblies and unique physical slots separately. No automatic approval.'}
IDENTIFY25=48
VIEW21={'side': 384, 'tile_ratio': 0.59, 'nms': 0.48, 'overlap': 0.79, 'padding': 0.0, 'max_detections': 132, 'primary': 'whole image plus four overlapping tiles, per mask boxes, deduplicate with global coordinates, no count prior', 'location': 'Bounding box IoU >=.5. Independent one-to-one matching. Count all predictions including false alerts; cannot measure target pose or installation from a tabletop.'}
CONF={'seed': 810203, 'updates': 96, 'epochs': 5, 'threshold': 0.35, 'real_per_batch': 2, 'public_per_batch': 2, 'augmentation': 'Per update full or detail resampled directly from up-to-720 RGB, one zoom, one public MobileBrick pose, one public CAD scene. Shared rotation, flip, illumination, rectangular partial cover, unknown mask.', 'min_pose': 0.82, 'min_train_area': 60, 'lr': {'rf': 1.9e-05, 'dino': 1.7e-06, 'projector': 6e-06}, 'preserve': 'Fixed .35. Score .34 local sparse box recall + .18 local small recall + .20 full mask recall + .20 public recall + .08 public small recall - off object penalty. No more than .35 extra background boxes/view vs base, at most 3pp drop on public/dev full recall. Retain epoch zero if needed.', 'mask': 'Label only healthy exposed CAD and unaltered parts outside a dilated visual ROI. Projection metadata is not an image feature. Ignore unknowns. Synthetic cover deletes corresponding visible pixels.', 'public': 'train subset v24 camera labels and v25 rendered assemblies. Development first 96 evenly spread by source, disjoint from historical trial.', 'automatic': False}
EXTRA_VIEWS25=[0.57, 0.34]

# device81
def pixels(body):
    if type(body) != bytes or not 0 < len(body) <= 6000000:
        raise ValueError('length')
    with Image.open(io.BytesIO(body), formats=['PNG']) as x:
        w, h = x.size
        if min(w, h) < 64 or max(w, h) > 2048 or max(w, h) > 6 * min(w, h) or (getattr(x, 'n_frames', 1) != 1):
            raise ValueError('dimensions')
        if x.getexif():
            raise ValueError('exif')
        value = np.asarray(x.convert('RGB')).copy()
    if value.astype('f').std((0, 1)).max() < 2.0:
        raise ValueError('empty')
    return value

# guide41
class Bad41(ValueError):
    pass

# inspect47
def validate47(stage, scope, search, part):
    table = registry47()
    if not isinstance(stage, str) or stage not in table or scope not in ('whole', 'last') or (type(search) is not bool):
        raise Bad41('목표 단계와 검사 범위를 확인해 주세요.')
    allowed = table[stage]['focus' if scope == 'last' else 'slots']
    if part is not None and (not isinstance(part, str) or part not in allowed):
        raise Bad41('검사할 범위에 포함된 부품만 선택해 주세요.')
    return table[stage]

# observe28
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

# observe28
def out28(q):

    def compress(x):
        return x.detach().cpu().numpy().astype('f')
    return dict(base=compress(q.base).astype('f2'), detail=compress(q.detail).astype('f2'), combined=compress(q.combined).astype('f2'), broad=compress(q.bbox), box=compress(q.box), focus=compress(q.center), zoom=compress(q.zoom), iou=compress(q.iou), stable=compress(q.stable))

# dense28
def to_gpu28(x):
    return torch.as_tensor(np.ascontiguousarray(x), device='cuda').permute(0, 3, 1, 2).contiguous().float()

# observe28
def image28(batch):
    assert batch.ndim == 4 and batch.shape[1:] == (384, 384, 3) and (batch.dtype == np.uint8)
    return to_gpu28(batch) / 255.0

# dense28
def standard28(x):
    return (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]

# rf09
def runback(net, x):
    return net.backbone(nested(x))[0][0].tensors

# dense28
def unit28(a):
    return F.normalize(a.float(), dim=1, eps=1e-05)

# dense28
@torch.no_grad()
def blocks28(net, x):
    pieces = {}

    def take(m, i, o):
        pieces['mid'] = o[1]
        pieces['last'] = o[-1]
    hook = net.backbone[0].encoder.register_forward_hook(take)
    try:
        proj = runback(net, x)
    finally:
        hook.remove()
    vals = [proj, pieces['last'], pieces['mid']]
    y = torch.cat([unit28(t) * math.sqrt(t.size(1)) for t in vals], dim=1)
    assert y.shape[1:] == (1024, 32, 32)
    return y

# dense28
def dense28(net, head, im):
    x = standard28(im)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        stack = blocks28(net, x)
        z = head(x, stack)
    assert z.shape[1:] == (8, 192, 192)
    return dict(visible=z[:, 0:1], entire=z[:, 1:2], cover=z[:, 2:3], normal=unit28(torch.cat([z[:, 3:5], F.softplus(z[:, 5:6])], 1)), line=z[:, 6:7], quality=z[:, 7:8])

# observe28
def pred28(model, images, flips=False):
    feeds = torch.cat([images, images.flip(3)], 0) if flips else images
    raw = []
    for d in feeds.split(16):
        p = dense28(model.net, model.branch, d)
        a = torch.cat([p[k].sigmoid() for k in LAYOUT28[:5]] + [p['normal']], 1)
        raw.append(a)
    value = torch.cat(raw)
    if flips:
        x, y = value.chunk(2)
        reflected = y.flip(3)
        reflected[:, 5] *= -1
        value = (x + reflected) * 0.5
        value[:, 5:8] = unit28(value[:, 5:8])
    return value

# observe28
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

# observe28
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

# observe28
def search28(q):
    a = (0.58 * q[:, 1] + 0.42 * q[:, 0]).cpu().numpy()
    b, ok = extent28(a)
    return (torch.as_tensor(b, device=q.device), torch.as_tensor(ok, device=q.device))

# observe28
def grid28(im, at):
    return F.grid_sample(im, at, padding_mode='zeros', align_corners=False)

# dense28
@lru_cache(8)
def plane28(size):
    v = (torch.arange(size, device='cuda') + 0.5) * 2 / size - 1
    return torch.stack(torch.meshgrid(v, v, indexing='ij')[::-1], -1)

# observe28
def decode28(field, box):
    size = field.shape[2]
    search = (plane28(size)[None] - box[:, None, None, :2]) / box[:, None, None, 2:3]
    return (grid28(field, search), search.abs().amax(-1, keepdim=True).permute(0, 3, 1, 2))

# observe28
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

# observe28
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

# observe28
@torch.inference_mode()
def many28(model, shots, batch=6):
    pieces = []
    for j in range(0, len(shots), batch):
        pieces.append(out28(observe28(model, shots[j:j + batch])))
    return {k: np.concatenate([item[k] for item in pieces]) for k in pieces[0]}

# reader37
def see37(images, model=None):
    if model is None:
        raise ValueError('camera required')
    assert images.shape[1:] == (384, 384, 3)
    return many28(model, images)

# peeling35
def triangles35(xyz, owner, size):
    global proc35
    assert 4 <= size <= 1024 and xyz.shape == (len(owner), 3, 3) and (1 <= len(owner) <= 750000)
    assert np.isfinite(xyz).all() and owner.min() > 0 and (xyz[:, :, 2].min() > 0)
    if proc35 is None:
        compile35()
        proc35 = subprocess.Popen([str(EXE35)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
    h = proc35
    h.stdin.write(struct.pack('<ii', size, len(owner)))
    h.stdin.write(np.ascontiguousarray(xyz, dtype='<f4').tobytes())
    h.stdin.write(np.ascontiguousarray(owner, dtype='<i4').tobytes())
    h.stdin.flush()
    b = h.stdout.read(8 * size ** 2)
    if len(b) != 8 * size ** 2:
        raise IOError('Incomplete paired rendering')
    return np.frombuffer(b, '<i4').reshape(2, size, size) - 1

# peeling35
def layers35(g, r, t, focal, size=384, principal=None):
    p = g.x @ np.float32(r) + np.float32(t)
    z = p[:, 2]
    assert z.min() > 0.006 and g.owner is not None
    pp = np.float32(principal if principal is not None else [size / 2] * 2)
    uv = p[:, :2] * (focal * size * 0.5 / z[:, None]) + pp
    xyz = np.column_stack([uv, 1.0 / z])[g.t]
    pair = triangles35(xyz, g.owner, size)
    ids = np.where(pair >= 0, g.owner[pair], 0)
    assert not ((ids[1] != 0) & (ids[1] == ids[0])).any()
    assert not ((ids[1] != 0) & (ids[0] == 0)).any()
    return NS(ids=ids, face=pair, xyz=p, pp=pp, fx=focal * size * 0.5)

# crops35
def region35(ids):
    assert ids.shape == (384, 384)
    counts = np.bincount(ids.ravel(), minlength=2)
    counts[0] = 0
    selected = np.flatnonzero(counts >= MIN35)
    if not len(selected):
        return (selected, np.empty((0, 3), 'f'), counts[:0])
    y, x = np.where(ids > 0)
    owner = ids[y, x]
    points = np.stack([x, y], axis=1)
    lo = np.full((len(counts), 2), 384, dtype='i')
    hi = np.zeros_like(lo)
    np.minimum.at(lo, owner, points)
    np.maximum.at(hi, owner, points + 1)
    lo, hi = (lo[selected], hi[selected])
    span = (hi - lo).max(1) * REGION35['pad']
    size = np.maximum(REGION35['least'], span)
    bounds = np.column_stack([0.5 * (lo + hi), size]).astype('f')
    return (selected, bounds, counts[selected])

# crops35
@lru_cache(4)
def plane35(n):
    v = (np.arange(n, dtype='f') + 0.5) / n - 0.5
    a, b = np.meshgrid(v, v)
    return np.dstack([a, b])

# crops35
def cropgrid35(data, n=PATCH35):
    return data[:, None, None, :2] + plane35(n)[None] * data[:, None, None, 2:3]

# crops35
def bilinear35(x, uv):
    n, h, w, _ = uv.shape
    assert n * h < 32766
    ref = uv.reshape(n * h, w, 2)
    val = cv2.remap(x, ref - 0.5, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return val.reshape(n, h, w, -1)

# crops35
def field35(obs):
    a = obs.astype('f').transpose(1, 2, 0)
    a[:, :, 5:] = a[:, :, 5:] * 0.5 + 0.5
    return np.uint8(np.rint(np.clip(a, 0.0, 1.0) * 255.0))

# peeling35
def sample35(g, m, r, t, ix, y, x):
    face = m.face[ix, y, x]
    mask = face >= 0
    ids = m.ids[ix, y, x]
    v = m.xyz[g.t[face, 0]]
    c = g.norm[face] @ np.float32(r)
    ray = np.stack([x + 0.5, y + 0.5], -1).astype('f')
    ray = (ray - m.pp) / m.fx
    den = (c[..., :2] * ray).sum(-1) + c[..., 2]
    depth = np.where(mask & (abs(den) > 1e-06), (v * c).sum(-1) / np.where(abs(den) > 1e-06, den, 1.0), v[..., 2])
    normal = np.where(c[..., 2:] > 0, -c, c)
    normal[..., 2] *= -1.0
    paint = g.color[face] if g.color is not None else np.zeros_like(normal)
    z = ((depth - t[2]) * 248.0 + 128.0)[..., None]
    data = np.concatenate([127.5 + 126.5 * normal, paint, z], axis=-1)
    return np.where(mask[..., None], np.uint8(np.rint(data.clip(0, 255))), 0)

# crops35
def packcrop35(g, im, obs, r, t, f):
    m = layers35(g, r, t, f)
    owner = m.ids[0]
    selected, bounds, counts = region35(owner)
    empty = np.empty((0, PATCH35, PATCH35, 28), 'u1')
    if not len(selected):
        return dict(pixels=empty, box=bounds, area=counts, number=selected)
    q = cropgrid35(bounds)
    x, y = q.clip(0, 383).astype('i').transpose(3, 0, 1, 2)
    ok = (q >= 0).all(-1) & (q < 384).all(-1)
    subject = (owner[y, x] == selected[:, None, None]) & ok
    rear = subject & (m.ids[1, y, x] > 0)
    front = (owner[y, x] > 0) & ok
    pic = bilinear35(im, q)
    hints = field35(obs)
    one = bilinear35(hints[:, :, :4], q * 0.5)
    two = bilinear35(hints[:, :, 4:], q * 0.5)
    present = sample35(g, m, r, t, 0, y, x)
    nextpart = sample35(g, m, r, t, 1, y, x)
    present[~front] = 0
    nextpart[~rear] = 0
    data = np.concatenate([pic, one, two, present, front[..., None] * np.uint8(255), nextpart, rear[..., None] * np.uint8(255), subject[..., None] * np.uint8(255)], axis=3)
    valid = subject.any((1, 2))
    assert data.shape[-1] == 28 and data.dtype == np.uint8
    return dict(pixels=data[valid], box=bounds[valid], area=counts[valid], number=selected[valid])

# crops35
def poolcrop35(rows):
    assert len(rows) > 0
    n = np.int32([len(q['number']) for q in rows])
    out = {k: np.concatenate([q[k] for q in rows]) for k in rows[0]}
    out.update(lengths=n, index=np.repeat(np.arange(len(n), dtype='i'), n))
    assert np.all(np.isfinite(out['box'])) and out['pixels'].shape[1:] == (PATCH35, PATCH35, 28)
    assert np.all(out['area'] >= MIN35)
    return out

# detail81
def zoom(row, raw, meta):
    if not len(row['box']):
        return row
    uv = cropgrid35(row['box'])
    coords = (uv - np.float32(meta['offset'])) / np.float32(meta['scale'])
    patch = bilinear35(raw, coords)
    w = np.clip((132.0 - row['box'][:, 2]) / 72.0, 0.0, 1.0)[:, None, None, None]
    out = dict(row, pixels=row['pixels'].copy())
    x = out['pixels'][..., :3]
    x[:] = np.rint(x * (1 - w) + patch * w).clip(0, 255).astype('u1')
    return out

# palette35
def intensity35(rgb):
    return rgb.mean(-1)

# palette35
def chrome35(x):
    y = x.mean(-1, keepdims=True)
    return (x - y) / (0.25 + y)

# palette35
def colors35(d, width=256):
    properties = d['pixels']
    areas = d['area']
    accepted = (properties[:, :, :, 27] > 0) & (properties[:, :, :, 3] > 107) & (properties[:, :, :, 5] < 100)
    estimates = []
    obs = np.zeros((len(areas), 3), 'f')
    nominal = obs.copy()
    allow = np.zeros(len(obs), bool)
    for i, pix in enumerate(properties):
        if areas[i] < RELATE35['minimum']:
            continue
        inner = cv2.erode(accepted[i].astype('u1'), None, iterations=1) > 0
        if inner.sum() < 8:
            inner = accepted[i]
        if inner.sum() < 6:
            continue
        sample = pix[inner]
        obs[i] = np.median(sample[:, :3], 0) / 255.0
        nominal[i] = np.median(sample[:, 14:17], 0) / 255.0
        allow[i] = True
    n = len(d['lengths'])
    weights = np.zeros((n, width), 'f')
    support = np.zeros((n, width), 'i')
    errors = np.full((n, width), np.float32(-1.0))
    root = 0
    for j, v in enumerate(d['lengths']):
        subset = np.arange(root, root + v)
        root += v
        for slot in subset:
            exterior = subset[allow[subset] & (subset != slot)]
            k = d['number'][slot]
            support[j, k] = len(exterior)
            if len(exterior) < 3:
                continue
            med = obs[exterior]
            ref = nominal[exterior]
            light = np.median((intensity35(med) + 0.04) / (intensity35(ref) + 0.04)).clip(RELATE35['lower_exposure'], RELATE35['upper_exposure'])
            scaled = (ref * light).clip(0.0, 1.0)
            shift = np.median(med - scaled, axis=0).clip(-0.053, 0.053)
            adjusted = (med - shift).clip(0.0, 1.0)
            hue = np.abs(chrome35(adjusted) - chrome35(scaled)).mean(1)
            brightness = abs(intensity35(adjusted) - intensity35(scaled))
            raw = hue + RELATE35['shade'] * brightness
            delta = 0.68 * float(np.median(raw)) + 0.32 * float(np.minimum(0.45, raw).mean())
            errors[j, k] = delta
            matched = (RELATE35['off'] - delta) / (RELATE35['off'] - RELATE35['full'])
            weights[j, k] = np.clip(matched, 0.0, 1.0) * min(1.0, 0.55 + 0.08 * len(exterior))
    return dict(agreement=weights, neighbors=support, material_error=errors)

# detail81
def capture(g, s, fields, cam):
    q = packcrop35(g, s.x, fields, *(cam[k][0, 0] for k in ('rot', 't', 'focal')))
    lo = poolcrop35([q])
    hi = zoom(lo, s.hi, s.meta)
    return NS(lo=lo, hi=hi, context=colors35(hi, max(256, g.count + 1)), pose=cam, stage=g.name, added=g.added, meta=s.meta, truth=s.truth)

# localize35
def map35(r, est, width=256):
    rows = r['index']
    ids = r['number']
    assert np.all((ids > 0) & (ids < width))
    assert len(ids) == len(est['coord']) == len(np.unique(ids + width * rows))
    y, x = np.divmod(est['coord'], PATCH35)
    assert np.all(r['pixels'][np.arange(len(x)), y, x, 27] > 0)
    grid = plane35(PATCH35)[y, x] * r['box'][:, 2:3] + r['box'][:, :2]
    assert ((grid >= 0) & (grid < 384)).all()

    def expand(v, fill=-1.0):
        a = np.full((len(r['lengths']), width), fill, dtype=v.dtype)
        a[rows, ids] = v
        return a
    result = {k: expand(v) for k, v in est.items() if k != 'coord'}
    result['x'] = expand(grid[:, 0].astype('i'), 0)
    result['y'] = expand(grid[:, 1].astype('i'), 0)
    result['area'] = expand(r['area'].astype('i'), 0)
    return result

# expert35
def block35(data, idx, links=None):
    out = {}
    for name in ['pixels', 'area', 'number', 'gold', 'positive', 'weight', 'box']:
        if name not in data:
            continue
        x = torch.as_tensor(data[name][idx], device='cuda')
        if name == 'pixels':
            x = x.permute(0, 3, 1, 2)
        out[name] = x
    if links is not None:
        out['links'] = torch.as_tensor(links, device='cuda', dtype=torch.long)
    return out

# expert35
def metric35(score, field, site):
    pix = field.softmax(1)
    candidate = pix[:, 1:2] * site
    context = F.avg_pool2d(candidate, 3, 1, 1) / F.avg_pool2d(site, 3, 1, 1).clamp_min(0.15)
    key = site * (0.62 * candidate + 0.38 * context)
    peak, loc = key.flatten(1).max(1)
    prob = score.sigmoid()
    value = prob * (0.78 + 0.22 * peak)
    mean = candidate.sum((1, 2, 3)) / site.sum((1, 2, 3)).clamp_min(1.0)
    return dict(confidence=value, coord=loc, prob=prob, peak=peak, mean=mean, obstruction=(pix[:, 2:3] * site).sum((1, 2, 3)) / site.sum((1, 2, 3)).clamp_min(1.0), wrong=(pix[:, 3:4] * site).sum((1, 2, 3)) / site.sum((1, 2, 3)).clamp_min(1.0))

# expert35
def norm35(x):
    return unit28(x * 2.0 - 1.0)

# expert35
def shade35(x):
    lum = x.mean(1, keepdim=True)
    return (x - lum) / (lum + 0.21)

# expert35
def contrast35(x):
    return F.max_pool2d(x, 3, 1, 1) + F.max_pool2d(-x, 3, 1, 1)

# expert35
def input35(raw, scale, area, with_back, with_color, training=False):
    """Input tensor in CHW, RGB and normal fields stored with affine byte encoding."""
    assert raw.shape[1:] == (28, PATCH35, PATCH35)
    z = raw.float() * (1.0 / 255.0)
    n = len(z)
    photo = z[:, :3]
    fg, full, blocked, line, reliability = z[:, 3:8].split(1, 1)
    measured = norm35(z[:, 8:11])
    object_mask = z[:, 18:19]
    normal = norm35(z[:, 11:14]) * object_mask
    nominal = z[:, 14:17]
    depth = (z[:, 17:18] * 2.0 - 1.0) * object_mask
    rear = z[:, 26:27] * float(with_back)
    underneath = norm35(z[:, 19:22]) * rear
    next_color = z[:, 22:25] * float(with_back)
    separation = ((z[:, 25:26] - z[:, 17:18]) * 3.0).clip(0.0, 1.0) * rear
    site = z[:, 27:28]
    available = torch.ones_like(site[:, :, :1, :1]) * float(with_color)
    known = available * float(with_back)
    if training:
        a = torch.rand((n, 10, 1, 1), device=z.device)
        available = available * (a[:, :1] >= RESEARCH35['dropout_color'])
        known = available * float(with_back)
        photo = (photo * (0.86 + 0.27 * a[:, 1:4]) + (0.065 * a[:, 4:5] - 0.032)).clip(0.0, 1.0)
        photo = photo.pow(0.78 + 0.47 * a[:, 5:6])
        photo = (photo + 0.022 * a[:, 6:7].square() * torch.randn_like(photo)).clip(0.0, 1.0)
    a1 = ((scale.log() - 4.36) * 0.7)[:, None, None, None].expand_as(site)
    a2 = ((area.log() - 5.86) * 0.41)[:, None, None, None].expand_as(site)
    mark = available * object_mask
    bottom = known * rear
    choose = (measured * normal).sum(1, keepdim=True) * fg
    agree = (measured * underneath).sum(1, keepdim=True) * fg
    value = photo.mean(1, keepdim=True)
    edge = contrast35(photo).mean(1, keepdim=True)
    gradient = contrast35(normal).abs().mean(1, keepdim=True)
    local = F.avg_pool2d(site, 5, 1, 2)
    diff = shade35(photo) - shade35(nominal)
    reset = shade35(photo) - shade35(next_color)
    tint = (value - nominal.mean(1, keepdim=True)) * mark
    alt = (value - next_color.mean(1, keepdim=True)) * bottom
    d = (0.51 * diff.abs().mean(1, keepdim=True) + 0.49 * tint.abs()) * mark
    b = (0.51 * reset.abs().mean(1, keepdim=True) + 0.49 * alt.abs()) * bottom
    gap = (d - b) * bottom
    direct = (1.0 - fg) * site * (1.0 - blocked)
    evidence = torch.cat([photo * 2.0 - 1.0, edge, fg, full, blocked, line, reliability, measured * fg, normal, depth, object_mask, mark, nominal * mark, diff * mark, tint, choose, gradient, site, local, contrast35(site), direct, a1, a2, d, known * site, underneath, rear, separation, next_color * bottom, reset * bottom, alt, agree, gap, b, (normal * underneath).sum(1, keepdim=True), direct * (1.0 - rear) * float(with_back)], 1)
    return (evidence, site)

# expert35
def run35(head, batch, with_back, with_color, training=False):
    v = batch['pixels']
    axes = []
    if training:
        mask = int(batch.get('turn', 0))
        axes = [d for b, d in [(1, 3), (2, 2)] if mask & b]
        if axes:
            v = v.flip(axes)
            for d in axes:
                t = 3 - d
                for col in [8, 11, 19]:
                    v[:, col + t] = 255 - v[:, col + t]
    z, site = input35(v, batch['box'][:, 2], batch['area'].float(), with_back, with_color, training)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        score, field = head(z, site)
    if axes:
        field = field.flip(axes)
        site = site.flip(axes)
    return (score, field, site)

# localize35
def serial35(head, region, back, color):
    n = len(region['box'])
    pieces = []
    for start in range(0, n, DEC35['sampling']):
        items = block35(region, slice(start, min(n, start + DEC35['sampling'])))
        items = {k: v for k, v in items.items() if k in ('pixels', 'area', 'box')}
        result = metric35(*run35(head, items, back, color))
        pieces.append({k: t.cpu().numpy() for k, t in result.items()})
    if not pieces:
        return {k: np.empty(0, dtype='i' if k == 'coord' else 'f') for k in ['confidence', 'coord', 'prob', 'peak', 'mean', 'obstruction', 'wrong']}
    return {k: np.concatenate([d[k] for d in pieces]) for k in pieces[0]}

# localize35
@torch.inference_mode()
def localize35(head, r, back=True, color=True, width=256):
    head.eval()
    return map35(r, serial35(head, r, back, color), width)

# palette35
def mix35(value, neutral, evidence):
    w = evidence['agreement']
    fields = {k: np.where(w >= 0.5, value[k], neutral[k]) if k in ('x', 'y', 'area') else w * value[k] + (1.0 - w) * neutral[k] for k in value}
    assert np.array_equal(value['area'], neutral['area']) and np.array_equal(value['confidence'] >= 0, fields['confidence'] >= 0)
    return fields

# surface38
@torch.inference_mode()
def direct38(model, back, colors, regions, width):
    aware = localize35(model, regions, back, True, width)
    neutral = localize35(model, regions, back, False, width)
    return dict(color=aware, neutral=neutral, neighbor=mix35(aware, neutral, colors))

# detail81
def single(s, net, detail=True):
    g = model37(s.stage)
    width = max(256, g.count + 1)
    row = s.hi if detail else s.lo
    ctx = s.context if detail else colors35(row, width)
    out = direct38(net, True, ctx, row, width)['neighbor']
    return (out, ctx)

# detail81
def fuse(o, a, weight):
    assert np.array_equal(o['area'], a['area'])
    return {k: np.where(a['confidence'] * weight > o['confidence'] * (1.0 - weight), a[k], x) if k in ['x', 'y', 'area'] else x * (1.0 - weight) + weight * a[k] for k, x in o.items()}

# localize35
def nominate35(score, x, y):
    ok = score >= 0.0
    top = np.argsort(-score, axis=1, kind='stable')[:, :2]
    frame = np.arange(len(score))[:, None]
    keep = ok[frame, top]
    return dict(confidence=np.where(keep, score[frame, top], -1.0), number=np.where(keep, top, 0), x=np.where(keep, x[frame, top], 0), y=np.where(keep, y[frame, top], 0), available=ok.any(1), score_vector=score)

# verify38
def guard38(g, selected, vector, risk, support, x, y, cut, last=False):
    n = len(vector)
    mask = np.zeros(vector.shape, bool)
    mask[:, g.added if last else np.arange(1, g.count + 1)] = True
    score = np.where(mask, vector, -1.0)
    ranked = nominate35(score, x, y)
    ix = np.arange(n)
    j = ranked['number'][:, 0]
    best = ranked['confidence'][:, 0]
    other = ranked['confidence'][:, 1]
    area = risk['area'][ix, j]
    occ = risk['obstruction'][ix, j]
    off = risk['wrong'][ix, j]
    material = risk['agreement'][ix, j]
    assert (j <= g.count).all() and np.all(np.isfinite(best))
    cfg = COMPARE38
    hit = best >= cut['ordinary']
    allowed = (area >= cfg['min_area']) & (occ >= 0.0) & (occ <= cfg['max_occlusion']) & (off >= 0.0) & (off <= cfg['max_outlier']) & (support >= cfg['minimum_pose']) & (best - other >= cfg['min_margin'])
    actual = hit & allowed
    return dict(**{k: ranked[k] for k in ('confidence', 'x', 'y', 'number')}, expected=mask.sum(1), visible=((risk['area'] >= cfg['min_area']) & mask).sum(1), supported=((risk['area'] >= cfg['min_area']) & (risk['obstruction'] <= cfg['max_occlusion']) & (risk['wrong'] <= cfg['max_outlier']) & mask).sum(1), pose=support, area=area, cover=occ, reject=off, color=material, alert=hit, tight=best >= cut['cautious'], marked=actual, slot_valid=allowed)

# forecast34
def confidence34(q):
    a = q['signals'][:, 0]
    rotation = q['rot'][:, 0:1]
    d = np.sum(rotation * q['rot'], axis=(2, 3))
    tie = d < 1.0 + 2.0 * np.cos(np.deg2rad(29.0))
    utility = q['quality']
    margin = utility[:, 0] - np.where(tie, utility, -10.0).max(1)
    return (0.55 * a[:, 1] + 0.2 * np.clip((a[:, 2] + 0.16) / 0.43, 0.0, 1.0) + 0.16 * np.clip(a[:, 3] / 0.55, 0.0, 1.0) + 0.09 * np.clip(margin / 0.13, 0.0, 1.0)).clip(0.0, 1.0)

# detail81
def verdict(s, out, ctx, gate, last=True):
    g = model37(s.stage)
    risk = {k: out[k] for k in ['area', 'wrong', 'obstruction']}
    risk['agreement'] = ctx['agreement']
    checks = guard38(g, '81', out['confidence'], risk, confidence34(s.pose), out['x'], out['y'], gate, last)
    return dict(all=checks, instances=dict(**risk, score=out['confidence'], x=out['x'], y=out['y']))

# geometry29
def f29(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float32)

# pilot29
def reading29(x):
    return NS(combined=f29(x['combined']), box=f29(x['box']), detail=f29(x['detail']), zoom=f29(x['zoom']), center=f29(x['focus']), base=f29(x['base']))

# geometry29
def sphere29(n):
    i = np.arange(n)
    z = (i + 0.5) * 2.0 / n - 1.0
    angle = np.pi * (3.0 - np.sqrt(5.0)) * i
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((r * np.cos(angle), r * np.sin(angle), z))

# geometry29
def packedge29(x, t):
    from scipy.spatial import ConvexHull
    hull = ConvexHull(x)
    u = x[hull.vertices]
    if len(u) < 440:
        return u
    v = np.float32(sphere29(584))
    idx = np.unique((u @ v.T).argmax(0))
    return u[idx]

# geometry29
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

# geometry29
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

# geometry29
def project29(x, rot, shift, focal=FOCAL29):
    xyz = x @ rot + shift[..., None, :]
    if torch.is_tensor(focal):
        focal = focal[..., None, None]
    return (focal * xyz[..., :2] / xyz[..., 2:].clamp_min(0.025), xyz[..., 2])

# geometry29
def square29(q):
    lower = q.amin(-2)
    upper = q.amax(-2)
    return torch.cat([0.5 * (lower + upper), 0.5 * (upper - lower).amax(-1, keepdim=True)], -1)

# geometry29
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

# coarse29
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

# coarse29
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

# coarse29
def damp29(b):
    return torch.cat([b[:, :2], b[:, 2:].clip(0.034, 1.15)], 1)

# coarse29
def obs29(arr):
    v, amodal, cover, line, reliable = arr[:, :5].split(1, 1)
    current = (0.62 * v + 0.38 * amodal) * (1.0 - 0.14 * cover)
    context = (0.58 + 0.42 * reliable) * v * (1.0 - cover)
    vnorm = arr[:, 5:8]
    return NS(mask=current, coverage=cover, edge=line, visible=v, quality=context, norm=vnorm)

# coarse29
def local_norm29(norm, rot):
    sign = norm.new_tensor([1.0, 1.0, -1.0])
    n = norm.flatten(2).transpose(1, 2)
    turned = n * sign @ rot.transpose(-2, -1) * sign
    return turned.transpose(1, 2).reshape(norm.shape)

# geometry29
def exp29(w):
    x, y, z = w.unbind(-1)
    t = torch.zeros_like(x)
    skew = torch.stack([t, -z, y, z, t, -x, -y, x, t], -1).reshape(*x.shape, 3, 3)
    a = w.norm(dim=-1, keepdim=True).clamp_min(1e-08).unsqueeze(-1)
    b = torch.sinc(a / math.pi)
    c = 0.5 * torch.sinc(0.5 * a / math.pi).square()
    return torch.eye(3, device=w.device) + b * skew + c * (skew @ skew)

# geometry29
def tilt29(c, f=FOCAL29):
    radii = c.norm(dim=-1)
    a = torch.atan2(radii, torch.ones_like(radii) * f)
    move = a / radii.clamp_min(1e-07)
    return exp29(torch.stack([c[..., 1] * move, -c[..., 0] * move, torch.zeros_like(move)], -1))

# coarse29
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

# coarse29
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

# geometry29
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

# coarse29
def motions29():
    return f29([[x, y, r] for x in (-0.12, 0.0, 0.12) for y in (-0.12, 0.0, 0.12) for r in (0.85, 1.0, 1.16)])

# coarse29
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

# optimize29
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

# optimize29
def chosen29(h, k):
    values, order = torch.topk(h.score, k, dim=1, largest=True, sorted=True)
    indices = torch.arange(len(order), device='cuda')[:, None]
    return NS(**{name: a[indices, order] for name, a in vars(h).items()})

# optimize29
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

# optimize29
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

# optimize29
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

# optimize29
def evolve29(R, B, delta):
    v = exp29(delta[:, :3])
    rot = R[:, None] @ v[None]
    shift = B[:, None, :2] + B[:, None, 2:] * delta[None, :, 3:5]
    size = B[:, None, 2:] * delta[None, :, 5:6].exp()
    return (rot, torch.cat([shift, size.clip(0.02, 1.3)], -1))

# optimize29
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

# coarse29
def tensors29(z):
    return {k: v.detach().cpu().numpy() for k, v in vars(z).items() if torch.is_tensor(v)}

# pilot29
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

# ribbon30
def reference30(g):
    num = np.arange(1, len(g.t) + 1)
    assert num.max() < 500000
    tag = np.stack((num % 256, num // 256 % 256, num // 65536), 1).astype('u1')
    return NS(mesh=g, colors=tag, tri=g.t, vertices=g.x, normals=g.norm, anchor=g.x[g.t[:, 0]])

# ribbon30
def sample30(a, uv):
    uv = np.ascontiguousarray(uv - 0.5, dtype='f')
    return cv2.remap(a, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

# ribbon30
def blur30(x, a):
    return cv2.GaussianBlur(x, (0, 0), a, borderType=cv2.BORDER_REPLICATE)

# ribbon30
def vector30(x):
    return x / np.sqrt(np.maximum(1e-10, np.sum(x * x, axis=-1, keepdims=True)))

# ribbon30
def tensor30(values, smoothing=0.9):
    a = blur30(values.astype('f'), smoothing)
    dx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    if dx.ndim == 3:
        return np.stack([np.sum(dx ** 2, 2), 2.0 * np.sum(dx * dy, 2), np.sum(dy ** 2, 2)], 2)
    return np.dstack((dx ** 2, 2.0 * dx * dy, dy ** 2))

# ribbon30
@lru_cache(12)
def pixels30(n):
    y, x = np.mgrid[:n, :n].astype('f') + 0.5
    return np.stack([x, y], axis=-1)

# ribbon30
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

# ribbon30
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

# ribbon30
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

# ribbon30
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

# ribbon30
def correspondences30(frame, t, settings=FINE30):
    sets = []
    for data, num, tag in [(outline30(frame), settings['outline'], 1.0), (interior30(frame, t), settings['interior'], 0.0)]:
        a, n, z, w = data
        if len(a) > num:
            keep = np.linspace(0, len(a) - 1, num).astype(int)
            a, n, z, w = [v[keep] for v in data]
        sets.append([a, n, z, w, np.full(len(z), tag, 'f')])
    return NS(**dict(zip(['uv', 'vec', 'z', 'weight', 'rim'], [np.concatenate(vals) for vals in zip(*sets, strict=True)], strict=True)))

# ribbon30
def direction30(field, n):
    a, b, d = field.transpose(2, 0, 1)
    x, y = n.T
    return np.sqrt(np.maximum(0.0, a * x[:, None] ** 2 + b * (x * y)[:, None] + d * y[:, None] ** 2))

# ribbon30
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

# fitline30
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

# ribbon30
def differential30(q, pts, T):
    ray = (pts.uv - q.pp) / q.fx
    p = np.column_stack([ray, np.ones(len(ray))]) * pts.z[:, None]
    xy = pts.vec * (q.fx / pts.z[:, None].clip(0.025))
    grad = np.column_stack([xy, -(xy * ray).sum(1)])
    return np.column_stack([np.cross(p - T, grad), grad])

# ribbon30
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

# fitline30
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

# fitline30
def refine30(model, q, rot, t, settings=FINE30):
    origin = []
    result = []
    index = []
    bonus = []
    for r, v in zip(rot[:settings['candidates']], t[:settings['candidates']], strict=True):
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

# pose32
def chroma32(p):
    y = p.mean(2, keepdims=True)
    return np.concatenate([(p - y) / (0.26 + y), y * 0.85], 2)

# pose32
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

# pose32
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
            for i, (rot, v, fit) in enumerate(zip(poses['rot'], poses['t'], poses['signals'], strict=True)):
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

# refocus35
def break35(q, key):
    return {k.split('__', 1)[1]: v for k, v in q.items() if k.startswith(key + '__')}

# views34
def camera_keys34(q, k, known):
    quality = q['quality']
    if not known:
        quality = quality - CAM32['color_weight'] * q['color']
    rank = np.argsort(-quality, axis=1, kind='stable')[:, :k]
    rows = np.arange(len(rank))[:, None]
    sample = {name: q[name][rows, rank] for name in ('rot', 't', 'focal', 'rank', 'signals', 'color', 'initial')}
    sample.update(original=rank, quality=quality[rows, rank])
    return sample

# refocus35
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

# refocus35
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

# refocus35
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

# expected38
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

# compare81
def front(e, rgb, stage, cam=None):
    x, meta = canvas28(rgb)
    g = model37(stage)
    o = see37(x[None], e.vision)
    if cam is None:
        cam = fit38(g, x[None], o)
    s = capture(g, NS(x=x, hi=rgb, meta=meta, truth=None), o['combined'][0], cam)
    base, oldctx = single(s, e.model, False)
    q, c = single(s, e.extra if e.extra is not None else e.model, True)
    merged = fuse(base, q, e.mix)
    old = verdict(s, base, oldctx, e.gate)
    current = verdict(s, merged, c if e.mix else oldctx, e.gate)
    return (s, old, current)

# map55
def expected55(g, pose, index=0, rank=0):
    r, t, f = (pose[k][index, rank] for k in ('rot', 't', 'focal'))
    lens = NS(side=384, fx=float(f) * 192.0, pp=np.float64([192.0, 192.0]))
    p = projection30(reference30(g), lens, np.float64(r), np.float64(t))
    assert p.ids.shape == (384, 384) and p.ids.min() >= 0 and (p.ids.max() <= g.count)
    return p.ids.astype('uint16')

# guide41
def norm41(meta, x, y):
    a, b = meta['offset']
    w, h = meta['dimensions']
    u = (x + 0.5 - a) / w
    v = (y + 0.5 - b) / h
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    return [round(float(u), 6), round(float(v), 6)]

# compare81
def apply_hint(s, q, hints, cut):
    if not hints or hints[0]['gain'] <= cut:
        return (q, None)
    chosen = hints[0]
    n = chosen['slot']
    if any((x['slot'] != n and chosen['gain'] - x['gain'] < 0.035 for x in hints[1:])):
        return (q, None)
    g = model37(s.stage)
    a, b = chosen['point']
    ids = expected55(g, s.pose)
    if ids[b, a] != n:
        yy, xx = np.where(ids == n)
        if not len(xx):
            return (q, None)
        r = (xx - a) ** 2 + (yy - b) ** 2
        j = int(np.argmin(r))
        if r[j] > 9:
            return (q, None)
        a, b = (int(xx[j]), int(yy[j]))
    if norm41(s.meta, a, b) is None:
        return (q, None)
    out = deepcopy(q)
    out['all']['number'][0, 0] = n
    out['all']['marked'][0] = True
    out['all']['alert'][0] = True
    for k, t in [('x', a), ('y', b)]:
        out['all'][k][0, 0] = t
        out['instances'][k][0, n] = t
    return (out, chosen['kind'])

# decision81
def agree(q, hints):
    d = q['all']
    if int(d['visible'][0]) < 2 or not bool(d['slot_valid'][0]):
        return []
    if not hints or int(d['number'][0, 0]) != hints[0]['slot']:
        return []
    return hints

# guide41
def track41(report, meta, threshold, stage, i, j):
    from core92 import COMPARE38
    from core92 import follow41
    inst = report['instances']
    main = report['all']
    row = follow41(stage, j)
    cfg = COMPARE38
    score = float(inst['score'][i, j])
    marker = norm41(meta, inst['x'][i, j], inst['y'][i, j])
    reasons = []
    if main['pose'][i] < cfg['minimum_pose']:
        reasons.append('pose')
    if inst['area'][i, j] < cfg['min_area']:
        reasons.append('small')
    if not 0 <= inst['obstruction'][i, j] <= cfg['max_occlusion']:
        reasons.append('occlusion')
    if not 0 <= inst['wrong'][i, j] <= cfg['max_outlier']:
        reasons.append('registration')
    if score < 0 or marker is None:
        reasons.append('outside')
    if row['source'] == 'proxy':
        reasons.append('substitute')
    status = 'NOT_VISIBLE' if reasons else 'SIGNAL' if score >= threshold else 'BELOW_THRESHOLD'
    return dict(uid=row['uid'], status=status, reason=reasons, point=marker if status == 'SIGNAL' else None, signal=round(score, 6) if score >= 0 else None)

# compare81
def candidates(s, q, raw, gate):
    if q['all']['pose'][0] < 0.8 or q['all']['marked'][0]:
        return []
    g = model37(s.stage)
    scope = set(map(int, g.added))
    result = []
    for i, x in enumerate(raw):
        if len(x['slots']) != 1 or x['hyp'] == 'missing':
            continue
        n = x['slots'][0]
        if n not in scope or not x['edge'] > 0.085 or x['gain'] < 0.24:
            continue
        competitors = [b['gain'] for j, b in enumerate(raw) if j != i and b['slots'] == x['slots']]
        lead = x['gain'] - max(competitors, default=-1)
        if lead < 0.035:
            continue
        p = track41(q, s.meta, gate['ordinary'], s.stage, 0, n)
        if p['status'] == 'NOT_VISIBLE' or p['reason']:
            continue
        a, b = x['point']
        if not norm41(s.meta, a, b):
            continue
        result.append(dict(gain=round(x['gain'], 7), lead=round(lead, 7), slot=n, kind='orientation' if x['hyp'].startswith('turn') else 'placement', point=x['point']))
    return sorted(result, key=lambda r: -r['gain'])

# geometry81
def edges(gray):
    f = gray.astype('f')
    x = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return np.dstack([x, y])

# geometry81
def magnitude(x):
    if x.ndim == 2:
        return np.abs(x)
    return np.sqrt(np.sum(x * x, axis=2) + 1e-08)

# geometry81
def visual(im):
    a = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    lum = cv2.createCLAHE(2.5, (10, 10)).apply(a)
    v = edges(cv2.GaussianBlur(lum, (3, 3), 0.58).astype('f'))
    strength = magnitude(v)
    grad = np.minimum(1.0, strength / 145.0)
    phase = v / np.maximum(1.0, strength)[..., None]
    ox, oy = phase.transpose(2, 0, 1)
    x = np.dstack([grad, grad * (ox * ox - oy * oy), grad * (2 * ox * oy)])
    smear = cv2.GaussianBlur(x, (7, 7), 1.45)
    soft = cv2.GaussianBlur(x, (15, 15), 3.1)
    weight = 0.2 * x + 0.55 * smear + 0.25 * soft
    return NS(x=weight, im=im.astype('f') / 255.0, strength=grad)

# geometry29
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

# geometry81
def surface(g, r, face):
    ids = np.where(face >= 0, g.owner[face], 0)
    n = g.norm @ r
    n[n[:, 2] > 0] *= -1.0
    n = n[face]
    n[ids == 0] = 0
    rgb = g.palette[ids] / 255.0
    grad = np.zeros_like(ids, dtype='f')
    ox = np.zeros_like(grad)
    oy = np.zeros_like(grad)
    for dim in [0, 1]:
        d = magnitude(n - np.roll(n, 1, dim))
        act = np.maximum((ids != np.roll(ids, 1, dim)).astype('f') * 0.76, np.clip((d - 0.14) * 1.17, 0, 1))
        act = np.maximum(act, np.roll(act, -1, dim))
        grad = np.maximum(grad, act)
        ox += act * (1 if dim else -1)
    return NS(ids=ids, edge=grad.astype('f'), n=n, color=rgb, angle=ox.clip(-1.0, 1.0))

# geometry81
def offset(v, base, ignore):
    k = np.ones((15, 15), 'u1')
    keep = cv2.dilate(ignore.astype('u1'), k) == 0
    model = base.edge * keep
    if model.sum() < 45.0:
        model = base.edge
    if model.sum() < 45.0:
        return (0, 0)
    real = cv2.copyMakeBorder(v.x[:, :, 0], 8, 8, 8, 8, cv2.BORDER_CONSTANT)
    scores = cv2.matchTemplate(real.astype('f'), model.astype('f'), cv2.TM_CCORR) / model.sum()
    grid = np.arange(-8, 9)
    scores -= 0.0008 * (grid[:, None] ** 2 + grid[None, :] ** 2)
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    return (int(y - 8), int(x - 8))

# geometry81
def pull(im, dy, dx):
    return np.roll(im, (-dy, -dx), axis=(0, 1))

# geometry81
def tone(base, img, ignore, g):
    pal = g.palette.copy() / 255.0
    dist = np.clip(0.09 + pal.mean(1) * 0.22, 0.12, 0.25)
    errors = []
    for c, k in zip(*np.unique(g.palette[1:], axis=0, return_index=True)):
        k += 1
        family = np.all(g.palette == c, axis=1)
        ok = family[base.ids] & ~ignore & (base.edge < 0.2) & (base.ids > 0)
        if ok.sum() < 32:
            continue
        obs = img[ok]
        p = np.median(obs, axis=0)
        if magnitude((p - pal[k])[None, None])[0, 0] > 0.65:
            continue
        changed = family & (np.arange(len(family)) != 0)
        pal[changed] = p
        dist[changed] = np.clip(np.median(magnitude((obs - p)[None])) + 0.09, 0.105, 0.32)
    return (pal, dist)

# geometry81
def match(z, v):
    return z.edge * (0.77 * v[:, :, 0] + 0.23 * z.angle * v[:, :, 1])

# geometry81
def compare(old, alt, img, v, excluded, slots, pal, scale):
    here = np.isin(old.ids, slots)
    there = np.isin(alt.ids, slots)
    change = ((old.ids != alt.ids) | (magnitude(old.n - alt.n) > 0.45)) & (here | there)
    valid = change & ~excluded
    if valid.sum() < 22:
        return None
    near = cv2.dilate(valid.astype('u1'), np.ones((5, 5), 'u1')).astype(bool) & ~excluded
    o0 = old.edge * near
    a0 = alt.edge * near
    o = o0 * (1.0 - cv2.dilate(a0, None) * 0.97)
    a = a0 * (1.0 - cv2.dilate(o0, None) * 0.97)
    vo = match(old, v) * near
    va = match(alt, v) * near

    def means(heat, w):
        return float((heat * w).sum() / (w.sum() + 0.1))
    wo = means(vo, o)
    wa = means(va, a)
    score_o = float(vo.sum() / (o0.sum() + 1.0))
    score_a = float(va.sum() / (a0.sum() + 1.0))
    h = old.ids[valid]
    l = alt.ids[valid]
    c = img[valid]
    a_col = pal[h]
    b_col = pal[l]
    gap = np.linalg.norm(a_col - b_col, axis=-1)
    both = (h > 0) & (l > 0) & (gap > 0.165)

    def err(cols, ix):
        return np.minimum(np.linalg.norm(c - cols, axis=1) / scale[ix], 3.2)
    diff = err(a_col, h) - err(b_col, l)
    chroma = float((diff * both).sum() / max(22, both.sum()))
    match_color = float(np.sum((diff > 0.64) & both) / max(20, both.sum()))
    opposite = float(np.sum((diff < -0.64) & both) / max(20, both.sum()))
    count = int(valid.sum())
    conf = min(1.0, np.sqrt(min(a.sum(), o.sum()) / 54.0))
    edge = float((wa - wo) * conf)
    mass = min(1.0, both.sum() / max(20.0, 0.18 * count))
    energy = 0.54 * edge + 0.46 * (score_a - score_o) + 0.155 * chroma * mass
    heat = np.zeros_like(old.edge)
    heat[valid] = np.maximum(diff * both, 0) * 0.35
    heat += va + 0.4 * o * (1.0 - v[:, :, 0])
    heat = cv2.GaussianBlur(heat, (15, 15), 3.0)
    sel = here & near
    if not sel.any():
        return None
    y, x = np.unravel_index(np.where(sel, heat, -1).argmax(), sel.shape)
    return dict(gain=float(energy), edge=edge, all=float(score_a - score_o), actual=float(wa), absent=float(wo), color=chroma, plus=match_color, minus=opposite, coverage=float(mass), count=count, expected=int(here.sum()), point=[int(x), int(y)], difference=float(count / max(1, here.sum())), confidence=float(conf))

# geometry81
def pose(g, slots, operation):
    out = NS(**vars(g))
    take = np.isin(g.owner, slots)
    ii = np.unique(g.t[take])
    out.x = g.x.copy()
    if operation.startswith('move'):
        delta = {'moveR': [20, 0, 0], 'moveL': [-20, 0, 0], 'moveF': [0, 0, 20], 'moveB': [0, 0, -20]}[operation]
        out.x[ii] += np.float32(delta) / g.diameter
    elif operation.startswith('turn'):
        theta = np.deg2rad(int(operation[4:]))
        c, s = (np.cos(theta), np.sin(theta))
        rot = np.float32([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        p = out.x[ii]
        center = (p.min(0) + p.max(0)) * 0.5
        if len(slots) == 1:
            ref = (np.float32(g.rows[int(slots[0]) - 1]['center']) - g.origin) / g.diameter
            if np.linalg.norm((center - ref)[[0, 2]]) * g.diameter <= 5.0:
                center = ref
        out.x[ii] = (p - center) @ rot + center
        out.norm = g.norm.copy()
        out.norm[take] = out.norm[take] @ rot
    else:
        raise ValueError(operation)
    return out

# geometry81
def actions(stage, rgb, cam, all_groups=True):
    g = model37(stage)
    r, t, f = (cam[k][0, 0] for k in ('rot', 't', 'focal'))
    if confidence34(cam)[0] < 0.7:
        return []
    pic, meta = canvas28(rgb, SIDE)
    v = visual(pic)
    face = raster29(g, r, t, SIDE, f)
    base = surface(g, r, face)
    area = np.bincount(base.ids.ravel(), minlength=g.count + 1)
    added = [int(n) for n in g.added]
    ignore = np.isin(base.ids, added)
    dy, dx = offset(v, base, ignore)
    aligned = pull(v.x, dy, dx)
    obs = pull(v.im, dy, dx)
    exclude = np.zeros((SIDE, SIDE), 'u1')
    x, y = meta['offset']
    a, b = meta['dimensions']
    exclude[y + 3:y + b - 3, x + 3:x + a - 3] = 1
    exclude = pull(exclude, dy, dx) == 0
    pal, scale = tone(base, obs, ignore, g)
    groups = [[n] for n in added if area[n] >= 105] if len(added) <= 5 else []
    if all_groups and len(added) > 1 and (area[added].sum() >= 105):
        groups.append(added)
    data = []
    for slots in groups:
        here = np.isin(base.ids, slots)
        xx, yy, w, h = cv2.boundingRect(here.astype('u1'))
        if min(w, h) < 7:
            continue
        pad = int(min(240, max(55, max(w, h) * 0.67)))
        zone = np.s_[max(0, yy - pad):min(SIDE, yy + h + pad), max(0, xx - pad):min(SIDE, xx + w + pad)]
        x0 = zone[1].start
        y0 = zone[0].start
        old = NS(**{k: q[zone] for k, q in vars(base).items()})
        for action in ACTIONS:
            moved = g if action == 'missing' else pose(g, slots, action)
            other = raster29(moved, r, t, SIDE, f, slots if action == 'missing' else ())
            alt = surface(moved, r, other[zone])
            res = compare(old, alt, obs[zone], aligned[zone], exclude[zone], slots, pal, scale)
            if res is None:
                continue
            x, y = res['point']
            res['point'] = [int((x + x0 + 0.5) * 384 / SIDE), int((y + y0 + 0.5) * 384 / SIDE)]
            res.update(slots=slots, hyp=action, dx=dx, dy=dy)
            data.append(res)
    return data

# compare81
def project_hint(s, rgb, q, e):
    if q['all']['marked'][0] or q['all']['pose'][0] < 0.8 or len(s.added) > 5:
        return []
    return candidates(s, q, actions(s.stage, rgb, s.pose, False), e.gate)

# decision81
def selection(s, rgb, q, e):
    d = q['all']
    if int(d['visible'][0]) < 2 or not bool(d['slot_valid'][0]) or d['marked'][0]:
        return []
    return agree(q, project_hint(s, rgb, q, e))

# view40
def evidence40(g, r, t, f, size):
    q = layers35(g, r, t, f, size)
    v = q.ids[0] > 0
    current = q.ids[0][v]
    behind = q.ids[1][v]
    normal = g.norm @ np.float32(r)
    normal[normal[:, 2] > 0] *= -1.0
    n = normal[q.face[0][v]]
    u = normal[q.face[1][v]]
    material = np.float32(g.palette) / 255.0
    shade = np.linalg.norm(material[current] - material[behind], axis=1)
    side = (1.0 - (n * u).sum(1)).clip(0.0, 1.0)
    benefit = np.where(behind == 0, 1.0, (0.2 + 0.59 * np.minimum(1.0, shade / 0.48) + 0.48 * side).clip(0.0, 1.0))
    scale = (384.0 / size) ** 2
    visible = scale * np.bincount(current, minlength=g.count + 1)
    distinct = scale * np.bincount(current, weights=benefit, minlength=g.count + 1)
    return (np.float32(visible), np.float32(distinct))

# view40
def capacity40(amount, ref):
    return 0.28 * (1.0 - np.exp(-amount / 42.0)) + 0.35 * (1.0 - np.exp(-amount / 280.0)) + 0.37 * np.sqrt((amount / ref).clip(0.0, 1.0))

# view40
def merits40(bank, ids):
    v = bank['visible'][:, ids]
    c = bank['contrast'][:, ids]
    score = 0.7 * c + 0.3 * v
    return capacity40(score, score.max(0, keepdims=True).clip(1.0))

# view40
def axes40(r):
    return -np.asarray(r)[..., 2]

# view40
def choose40(bank, ids, previous=None, old=None):
    ids = np.asarray(sorted(set((int(i) for i in ids))))
    assert len(ids) and ids.min() > 0 and (ids.max() < bank['visible'].shape[1])
    enough = merits40(bank, ids)
    if previous is not None:
        old = (bank['rotation'][previous], bank['visible'][previous], bank['contrast'][previous])
    credit = np.zeros(len(VIEWS40), 'f')
    if old is not None:
        r, v, c = old
        base = 0.7 * bank['contrast'][:, ids] + 0.3 * bank['visible'][:, ids]
        before = capacity40(0.7 * c[ids] + 0.3 * v[ids], base.max(0).clip(1.0))
        angles = axes40(bank['rotation']) @ axes40(r)
        benefit = np.maximum(0.0, enough - before)
        utility = 0.22 * enough + 0.78 * benefit
        credit = np.where(angles > 0.88, -1.0, 0.02 * (1.0 - angles))
    else:
        utility = enough
    total = utility.mean(1) + credit
    best = int(np.argmax(total))
    if previous is not None:
        assert best != previous
    return best

# target41
def orient41(stage, ids, previous=None):
    g = model37(stage)
    grid = angle40(stage)
    if previous is None:
        return choose40(grid, ids)
    r, t, f = previous
    visible, contrast = evidence40(g, r, t, f, PROTOCOL40['size'])
    return choose40(grid, ids, old=(r, visible, contrast))

# inspect47
def picture47(engine, g, info, meta, q, pose, i, requested):
    from core92 import COMPARE38
    from core92 import orient41
    stage = g.name
    core = q['all']
    limit = engine.gate['ordinary']

    def evaluate(code):
        if not code:
            return None
        r = track41(q, meta, limit, stage, i, code)
        return {k: v for k, v in r.items() if k in ('uid', 'status', 'reason', 'point')}
    number = int(core['number'][i, 0])
    risk = evaluate(number)
    alarm = bool(core['alert'][i])
    reliable = bool(core['pose'][i] >= COMPARE38['minimum_pose'])
    out = evaluate(info['slots'].index(requested) + 1) if requested else None
    signal = bool(core['marked'][i]) and risk is not None and (risk['status'] == 'SIGNAL')
    if signal:
        status = 'REVIEW_PART'
    elif alarm or not reliable or int(core['supported'][i]) == 0 or (out and out['status'] != 'BELOW_THRESHOLD'):
        status = 'RETAKE'
    else:
        status = 'NO_ALERT'
    uid = risk['uid'] if signal else None
    prior = tuple((pose[k][i, 0] for k in ('rot', 't', 'focal'))) if reliable else None
    focus = uid or requested
    follow = orient41(stage, [info['slots'].index(focus) + 1] if focus else g.added, prior)
    return dict(status=status, alert=alarm, suggested=uid, point=risk['point'] if signal else None, tracked=out, alignment=reliable, estimated_support=int(core['supported'][i]), expected=int(core['expected'][i]), view=int(follow), automatic=False)

# compare81
def camera_notice(s, q, activation, part, e):
    info = validate47(s.stage, 'last', False, part)
    g = model37(s.stage)
    response = picture47(e, g, info, s.meta, q, s.pose, 0, part)
    if activation:
        k = int(q['all']['number'][0, 0])
        uid = info['slots'][k - 1]
        point = norm41(s.meta, q['all']['x'][0, 0], q['all']['y'][0, 0])
        assert point is not None
        view = orient41(s.stage, [k], tuple((s.pose[x][0, 0] for x in ('rot', 't', 'focal'))))
        response.update(suggested=uid, point=point, status='REVIEW_PART', view=int(view), alert=True)
        if part == uid:
            response['tracked'].update(status='SIGNAL', point=point)
    response.update(basis=activation or ('neural' if response.get('suggested') else 'none'))
    return response

# decision81
def runone(e, rgb, stage, part=None, probe=False):
    validate47(stage, 'last', False, part)
    initialize37()
    s, old, q = front(e, rgb, stage)
    use = probe or True
    hints = selection(s, rgb, q, e) if use else []
    check, act = apply_hint(s, q, hints, cfg['cut'])
    return NS(s=s, before=old, trained=q, final=check, act=act, response=camera_notice(s, check, act, part, e))

# device81
def classify(row, last, previous):
    if previous:
        tracked = row['tracked']
        if not tracked or tracked['uid'] != previous or (not row['alignment']):
            return 'UNCERTAIN'
        if tracked['status'] == 'NOT_VISIBLE':
            return 'UNCERTAIN'
        if row['suggested'] and row['suggested'] != previous:
            return 'CONFLICT'
        if tracked['status'] == 'SIGNAL':
            return 'PERSISTS'
        if row['alert'] or row['status'] != 'NO_ALERT':
            return 'UNCERTAIN'
        return 'CLEARED'
    if row['suggested']:
        return 'REVIEW'
    if row['status'] == 'RETAKE' or row['estimated_support'] < row['expected']:
        return 'LIMIT' if last else 'ANGLE'
    return 'QUIET'

# look23
def basis23(a=36, e=32, r=0):
    a, b, c = np.deg2rad([a, e, r])
    x = np.float32([np.cos(a), 0, np.sin(a)])
    y = np.float32([-np.sin(b) * np.sin(a), np.cos(b), np.sin(b) * np.cos(a)])
    return np.stack([np.cos(c) * x + np.sin(c) * y, -np.sin(c) * x + np.cos(c) * y, np.cross(x, y)])

# view40
def camera40(g, yaw, elevation, roll=0.0, focal=2.4, fill=0.765, cx=0.0, cy=0.0):
    r = basis23(yaw, -elevation, roll).T
    xyz = g.x @ r
    z = 0.5 * focal * float(np.ptp(xyz[:, :2], axis=0).max()) / fill
    t = np.float32([0, 0, max(0.61, z)])
    for _ in range(9):
        v = xyz + t
        uv = v[:, :2] * (focal / v[:, 2, None].clip(0.02))
        low = uv.min(0)
        high = uv.max(0)
        t[:2] += 0.85 * (np.float32([cx, cy]) - 0.5 * (low + high)) * t[2] / focal
        size = 0.5 * float((high - low).max())
        t[2] = np.clip((0.35 + 0.65 * size / fill) * t[2], 0.57, 34.0)
    assert t[2] + xyz[:, 2].min() > 0.02
    return (r, t, float(focal))

# target41
def edges41(ids):
    return (ids != cv2.dilate(ids, None)) | (ids != cv2.erode(ids, None))

# target41
def render41(stage, ids, angle, size=512):
    g = model37(stage)
    assert all((1 <= int(j) <= g.count for j in ids)) and 0 <= angle < len(VIEWS40)
    side = 2 * size
    r, t, f = camera40(g, *VIEWS40[angle])
    q = Space41(side=side, fx=f * side * 0.5, pp=np.float64([side * 0.5] * 2))
    p = projection30(reference30(g), q, r, t)
    base = p.mask.astype('f')
    mark = np.isin(p.ids, np.int32(ids))
    n = p.norm.copy()
    k1 = np.float32([-0.45, -0.73, 0.53])
    k1 /= np.linalg.norm(k1)
    k2 = np.float32([0.8, -0.24, 0.32])
    k2 /= np.linalg.norm(k2)
    k3 = np.float32([0.27, 0.94, -0.14])
    a = (n @ k1).clip(0.0, 1.0)
    b = (n @ k2).clip(0.0, 1.0)
    h = k1 + np.float32([0.0, 0.0, 1.0])
    h /= np.linalg.norm(h)
    gloss = 42.0 * np.maximum(0.0, n @ h) ** 20 + 14.0 * np.maximum(0.0, n @ k2) ** 8
    light = 0.62 + 0.39 * a + 0.21 * b - 0.095 * np.maximum(0.0, n @ k3)
    tone = g.palette[p.ids].astype('f')
    if ids:
        medium = tone.mean(2)
        tone = 0.67 * tone + 0.23 * medium[:, :, None] + np.float32([9.0, 11.0, 13.0])
        tone[mark] = np.float32([255, 157, 42])
    seams = cv2.GaussianBlur(edges41(p.ids.astype('u2')).astype('f'), (3, 3), 0.69)
    near = np.where(p.mask, p.depth, p.depth.max() + 4.0)
    scale = side / 1024.0
    relief = np.zeros_like(base)
    for width, level in [(3, 0.24), (9, 0.12), (21, 0.085)]:
        raised = cv2.erode(near, np.ones((width, width), 'u1'))
        relief += np.minimum((near - raised).clip(0.0, 0.04) * 70.0 / width, 1.0) * level
    parts = (tone * light[:, :, None] + gloss[:, :, None]) * (1.0 - 0.29 * seams - relief)[:, :, None]
    uv = np.linspace(-1, 1, side, dtype='f')
    radius = uv[:, None] ** 2 + 0.86 * uv[None, :] ** 2
    back = np.float32([247.0, 250.0, 252.0]) - radius[:, :, None] * 6.0
    shadow = cv2.warpAffine(base, np.float32([[1.0, 0.0, 4.0 * scale], [0.0, 1.0, 11.0 * scale]]), (side, side))
    back = back * (1.0 - 0.17 * cv2.GaussianBlur(shadow, (0, 0), 7.5 * scale))[:, :, None]
    arr = np.where(p.mask[:, :, None], parts, back)
    if np.any(mark):
        binary = mark.astype('u1')
        thick = cv2.dilate(binary, np.ones((9, 9), 'u1')) > 0
        line = cv2.dilate(binary, np.ones((5, 5), 'u1')) > 0
        arr[thick & ~line] = np.float32([255.0, 253.0, 241.0])
        arr[line & ~mark] = np.float32([199.0, 72.0, 6.0])
    screen = cv2.resize(arr.clip(0.0, 255.0).astype('u1'), (size, size), interpolation=cv2.INTER_AREA)
    return (screen, round(float(mark.sum()) * (384.0 / side) ** 2, 2))

# device81
def pack_image(a):
    ok, b = cv2.imencode('.png', a, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    assert ok
    return base64.b64encode(b).decode('ascii')

# device81
@lru_cache(22)
def guide_image(stage, slots, j):
    rgb, area = render41(stage, slots, j, size=328)
    return pack_image(rgb[:, :, ::-1]) if area > 0 else ''

# proposals21
def combine21(p):
    if len(p) == 0:
        return p
    q = p[np.argsort(-p[:, 4], kind='stable')]
    boxes = q[:, :4]
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    kept = []
    pool = np.ones(len(q), bool)
    for j in range(len(q)):
        if not pool[j]:
            continue
        kept.append(j)
        if len(kept) >= VIEW21['max_detections']:
            break
        r = (np.min([boxes[:, 2:], np.broadcast_to(boxes[j, 2:], (len(boxes), 2))], 0) - np.maximum(boxes[:, :2], boxes[j, :2])).clip(0)
        inter = r[:, 0] * r[:, 1]
        overlap = inter / np.minimum(area, area[j])
        iou = inter / (area + area[j] - inter)
        pool[(iou >= VIEW21['nms']) | (overlap >= VIEW21['overlap'])] = False
    return q[kept]

# metrics25
def cap25(proposals, cut, which='center', budget=IDENTIFY25):
    lim = {'base': 5, 'whole': 1, 'center': 7}[which]
    return combine21(proposals[(proposals[:, 4] >= cut) & (proposals[:, 5] < lim)])[:budget]

# focus81
def filtered(p, field, meta):
    prob = 0.68 * field[0].astype('f') + 0.32 * field[1].astype('f')
    if (prob > 0.5).sum() < 70 or not len(p):
        return cap25(p, CONF['threshold'])
    fg = (prob > 0.4).astype('u1')
    sat = cv2.integral(cv2.dilate(fg, np.ones((3, 3), 'u1')))
    uv = (p[:, :4] * np.float32(meta['scale'] * 2) + np.float32(meta['offset'] * 2)) * 0.5
    xx = np.column_stack((np.floor(uv[:, :2]), np.ceil(uv[:, 2:]))).clip(0, len(prob)).astype('i')
    a, b, c, d = xx.T
    ratio = (sat[d, c] + sat[b, a] - sat[b, c] - sat[d, a]) / np.maximum((d - b) * (c - a), 1)
    return cap25(p[ratio >= 0.33], CONF['threshold'])

# evaluate
def pair_iou(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (high - low).clip(min=0).prod(-1)
    union = (a[:, 2:] - a[:, :2]).prod(-1)[:, None] + (b[:, 2:] - b[:, :2]).prod(-1)[None, :] - inter
    return inter / np.maximum(1, union)

# metrics25
def sparse_iou25(gold, boxes):
    a = np.float32([r['box'] for r in gold]).reshape(-1, 4)
    if not len(boxes) or not len(a):
        return np.empty((len(a), len(boxes)), dtype='f')
    return pair_iou(a, boxes[:, :4])

# metrics25
def associate25(iou):
    if not iou.size:
        return (np.zeros(0, 'i'), np.zeros(0, 'i'))
    assert np.isfinite(iou).all()
    left, right = linear_sum_assignment(-(min(iou.shape) + 1.0) * (iou >= 0.5) - iou)
    ok = iou[left, right] >= 0.5
    return (left[ok], right[ok])

# proposals21
def plans21(w, h):
    result = [(0, 0, w, h)]
    tw = math.ceil(w * VIEW21['tile_ratio'])
    th = math.ceil(h * VIEW21['tile_ratio'])
    for x in (0, w - tw):
        for y in (0, h - th):
            result.append((x, y, x + tw, y + th))
    return result

# proposals21
def letter21(x):
    h, w = x.shape[:2]
    side = VIEW21['side']
    s = side / max(w, h)
    a = round(w * s)
    b = round(h * s)
    i = (side - a) // 2
    j = (side - b) // 2
    y = np.full((side, side, 3), 128, 'u1')
    y[j:j + b, i:i + a] = cv2.resize(x, (a, b), interpolation=cv2.INTER_AREA if s <= 1 else cv2.INTER_LINEAR)
    return (y, np.array([i, j, i, j], 'f'), np.array([a / w, b / h, a / w, b / h], 'f'))

# proposals21
def view21(rgb):
    h, w = rgb.shape[:2]
    frames = []
    poses = []
    for x, y, a, b in plans21(w, h):
        pic, off, scale = letter21(rgb[y:b, x:a])
        frames.append(pic)
        poses.append(((x, y, a, b), off, scale))
    return (frames, poses)

# metrics25
def image_views25(rgb, center=True):
    h, w = rgb.shape[:2]
    frames, maps = view21(rgb)
    if center:
        for r in EXTRA_VIEWS25:
            s = min(h, w, int(round(w * r)))
            x = (w - s) // 2
            y = (h - s) // 2
            p, org, scale = letter21(rgb[y:y + s, x:x + s])
            frames.append(p)
            maps.append(((x, y, x + s, y + s), org, scale))
    return (frames, maps)

# proposals21
def deproject21(pred, transforms, wh):
    fullwidth, fullheight = wh
    data = []
    for index, ((scores, masks), (bounds, off, scale)) in enumerate(zip(pred, transforms, strict=True)):
        left, top, right, bottom = bounds
        limit = np.array([right - left, bottom - top] * 2, 'f')
        for score, m in zip(scores, masks.cpu().numpy(), strict=True):
            if m.sum() < 12:
                continue
            x, y, w, h = cv2.boundingRect(m.astype('u1'))
            loc = ((np.float32([x, y, x + w, y + h]) - off) / scale).clip(0.0, limit)
            if min(loc[2:] - loc[:2]) < 3:
                continue
            if index > 0:
                if left > 0 and loc[0] * scale[0] < 3 or (top > 0 and loc[1] * scale[1] < 3):
                    continue
                if right < fullwidth and (limit[2] - loc[2]) * scale[2] < 3:
                    continue
                if bottom < fullheight and (limit[3] - loc[3]) * scale[3] < 3:
                    continue
            box = loc + np.float32([left, top, left, top])
            data.append([*box, score, index])
    return np.asarray(data, 'f').reshape(-1, 6)

# metrics25
@torch.inference_mode()
def camera25(net, images, threshold=0.2, center=True):
    views = [image_views25(im, center) for im in images]
    pred = iter(predictions(net, [v for f, m in views for v in f], threshold))
    results = []
    for (frames, poses), rgb in zip(views, images, strict=True):
        picks = [next(pred) for _ in frames]
        p = deproject21(picks, poses, (rgb.shape[1], rgb.shape[0]))
        results.append(p)
    return results

# device81
@torch.inference_mode()
def matches(model, rgb, meta, ids):
    original = canvas28(rgb)[0]
    field = many28(model, original[None])['combined'][0]
    proposals = filtered(camera25(model.net, [rgb], 0.35)[0], field, meta)
    labels = []
    numbers = []
    x, y = meta['offset']
    a, b = meta['scale']
    for n in np.flatnonzero(np.bincount(ids.ravel()) >= 60):
        if not n:
            continue
        u, v, w, h = cv2.boundingRect(np.uint8(ids == n))
        if min(w, h) < 3:
            continue
        labels.append(dict(box=[(u - x) / a, (v - y) / b, (u + w - x) / a, (v + h - y) / b]))
        numbers.append(int(n))
    iou = sparse_iou25(labels, proposals)
    idx, _ = associate25(iou)
    return (len(proposals), [numbers[j] for j in idx])

# device81
def outline(ids, n):
    m = np.uint8(ids == n)
    if m.sum() < 24:
        return ''
    ring = cv2.dilate(m, np.ones((5, 5), 'u1')) > cv2.erode(m, np.ones((3, 3), 'u1'))
    c = np.zeros((*m.shape, 4), 'u1')
    c[m > 0] = [40, 145, 255, 84]
    c[ring] = [22, 95, 254, 255]
    c[(cv2.dilate(ring.astype('u1'), None) > 0) & ~ring & (m == 0)] = [255, 255, 255, 245]
    return pack_image(c)

# device81
def analyze(e, raw, stage, mode='first', previous='', require_reference=False):
    if stage not in catalog() or mode not in ('first', 'angle', 'again'):
        raise ValueError('stage')
    entry = catalog()[stage]
    slots = entry['slots']
    ids = entry['ids']
    if (mode == 'again') != (previous != '') or (previous and previous not in ids):
        raise ValueError('position')
    rgb = pixels(raw)
    s0 = time.monotonic()
    from core92 import process
    y = runone(e, rgb, stage, previous or None)
    s = y.s
    row = process(e, y, rgb, previous, require_reference)
    state = classify(row, mode == 'angle', previous)
    if any(entry['uncertain']):
        if previous and entry['uncertain'][ids.index(previous)]:
            raise ValueError('unsupported prior')
        hit = row.get('suggested')
        if hit and entry['uncertain'][ids.index(hit)] or (not previous and state == 'QUIET'):
            row = dict(row, suggested=None, basis='approximate', point=None, alert=True, estimated_support=min(row['estimated_support'], len(ids) - sum(entry['uncertain'])))
            state = 'UNCERTAIN' if previous else 'LIMIT'
    uid = previous or row['suggested'] or ''
    code = ids.index(uid) if uid else -1
    slot = slots[code] if code >= 0 else 0
    overlay = ''
    design = ''
    matched = []
    candidates = 0
    if uid:
        if entry['uncertain'][code]:
            raise ValueError('proxy')
        design = entry['parts'][code]
    main = y.final['all']
    loc = y.final['instances']
    reliable = bool(row['alignment'])
    if reliable:
        geom = expected55(model37(stage), s.pose)
        candidates, matched = matches(e.detect, rgb, s.meta, geom)
        if slot and state in ('REVIEW', 'PERSISTS', 'CLEARED'):
            u, v = s.meta['offset']
            w, h = s.meta['dimensions']
            overlay = outline(geom[v:v + h, u:u + w], slot)
    if state in ('REVIEW', 'PERSISTS', 'CLEARED') and (not overlay):
        state = 'UNCERTAIN'
    needed = [n for n in slots if loc['area'][0, n] < 24 or not 0 <= loc['obstruction'][0, n] <= 0.45 or (not 0 <= loc['wrong'][0, n] <= 0.45)]
    highlight = [slot] if slot else needed or slots
    if reliable:
        past = tuple((s.pose[x][0, 0] for x in ('rot', 't', 'focal')))
        angle = int(orient41(stage, highlight, past))
    else:
        angle = int(orient41(stage, highlight))
    guide = guide_image(stage, tuple(highlight), angle)
    if not guide:
        angle = int(orient41(stage, slots))
        guide = guide_image(stage, tuple(slots), angle)
    where = row['point'] if state in ('REVIEW', 'PERSISTS') and row['point'] else [-1.0, -1.0]
    if state == 'QUIET' and (not matched or not reliable):
        state = 'LIMIT' if mode == 'angle' else 'ANGLE'
    if state == 'CLEARED' and (not matched):
        state = 'UNCERTAIN'
    return dict(version=81, stage=stage, mode=mode, state=state, part=uid, design=design, slot=slot, index=code, basis=row['basis'], support=int(row['estimated_support']), expected=len(ids), page=entry['manual'], proposals=candidates, matched=len(matched), near=sum((n in matched for n in slots)), confidence=bool(reliable), which=[i for i, n in enumerate(slots) if n in matched and (not entry['uncertain'][i])], x=float(where[0]), y=float(where[1]), guide=guide, overlay=overlay, yaw=int(VIEWS40[angle][0]), tilt=int(VIEWS40[angle][1]), automatic=False, bindings=rd(BIND)['binding'], ms=int(1000 * (time.monotonic() - s0)))

# dense28
def branch28(u, v, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(u, v, k, stride, k // 2, bias=False), nn.GroupNorm(8, v), nn.SiLU(inplace=False))

# dense28
class Body28(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.op = nn.Sequential(branch28(d, d), nn.Conv2d(d, d, 3, 1, 1, bias=False), nn.GroupNorm(8, d))

    def forward(self, z):
        return F.silu(self.op(z) + z)

# expert35
class Local35(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.sense = nn.Sequential(branch28(channels, 24, 3), Body28(24))
        self.ctx = nn.Sequential(branch28(24, 40, 3, 2), Body28(40))
        self.deep = nn.Sequential(branch28(40, 64, 3, 2), Body28(64))
        self.top = nn.Sequential(branch28(64, 96, 3, 2), Body28(96), Body28(96))
        self.coarse = nn.Sequential(branch28(160, 64, 1), Body28(64))
        self.mid = nn.Sequential(branch28(104, 48, 1), Body28(48))
        self.at = nn.Sequential(branch28(72, 32, 1), branch28(32, 24, 3), nn.Conv2d(24, 4, 1))
        self.vote = nn.Sequential(nn.Linear(288, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 40), nn.SiLU(), nn.Linear(40, 1))

    def forward(self, z, site):

        def join(a, b):
            return torch.cat([F.interpolate(a, scale_factor=2, mode='nearest'), b], 1)
        a = self.sense(z)
        b = self.ctx(a)
        c = self.deep(b)
        last = self.top(c)
        small = self.coarse(join(last, c))
        mid = self.mid(join(small, b))
        point = self.at(join(mid, a))
        focus = F.avg_pool2d(site, 8, 8)
        maps = last.float()
        flat = torch.cat([maps.mean((2, 3)), (maps * focus).sum((2, 3)) / focus.sum((2, 3)).clamp_min(0.01), (maps * focus.clamp(0.02, 1.0).sqrt()).amax((2, 3))], 1)
        score = self.vote(flat)[:, 0]
        return (score.float(), point.float())

# dense28
class Surface28(nn.Module):

    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(branch28(1024, 144, 1), Body28(144), Body28(144))
        self.tokens = nn.Sequential(nn.Conv2d(144, 432, 1), nn.PixelShuffle(3), nn.GroupNorm(8, 48), nn.SiLU())
        self.pixels = nn.Sequential(branch28(3, 24, 5, 2), branch28(24, 40, 3, 2), Body28(40))
        self.connect = nn.Sequential(branch28(88, 64), Body28(64), Body28(64))
        self.out = nn.Sequential(nn.Conv2d(64, 32, 1), nn.PixelShuffle(2))

    def forward(self, x, stack):
        z = self.tokens(self.input(stack))
        g = self.pixels(x)
        return self.out(self.connect(torch.cat([z, g], 1))).float()

# stability81
def jitter(rgb, side):
    h, w = rgb.shape[:2]
    a = cv2.getRotationMatrix2D((w / 2, h / 2), side * 4.0, 0.965)
    values = cv2.warpAffine(rgb, a, (w, h), borderMode=cv2.BORDER_REFLECT101)
    return np.uint8((values.astype('f') * (1.0 + side * 0.095)).clip(0, 255))

# stability81
def block(row):
    row.update(status='RETAKE', basis='unstable', suggested=None, alert=True, point=None)
    if row['tracked']:
        row['tracked'].update(status='NOT_VISIBLE', point=None)
    return row

# stability81
def stable(e, y, rgb, idx, previous=''):
    row, details = advise(e, y, rgb, idx, previous)
    if not row['suggested'] or int(y.final['all']['visible'][0]) > 1:
        return (row, None)
    old = y.s.pose['rot'][0, 0][:, 2]
    seen = []
    for side in (-1, 1):
        crop = jitter(rgb, side)
        repeat = runone(e, crop, y.s.stage, previous or None)
        same = repeat.response['suggested'] == row['suggested']
        angle = float(old @ repeat.s.pose['rot'][0, 0][:, 2])
        seen.append((bool(same), round(angle, 3)))
        if not same or angle < 0.95:
            return (block(row), seen)
    return (row, seen)
from pathlib import Path
import random, os, json, atexit, depth
from safetensors.torch import load_file
from rfdetr.config import RFDETRSegSmallConfig, SegmentationTrainConfig
from rfdetr.models.lwdetr import build_model_from_config
from importlib.metadata import version
BASE=Path(__file__).resolve().parent
BIND=BASE/'Bindings.json'
EXE35=BASE/'Peel35.exe'
proc35=None
cfg=json.loads((BASE/'config.json').read_bytes())
def rd(p):return json.loads(p.read_bytes())
def registry47():return cfg['registry']
@lru_cache(1)
def catalog():return {x['stage']:x for x in rd(BIND)['items']}
def worker23():return depth
def compile35():
    if not EXE35.exists():raise RuntimeError('Compile helpers before running')
@atexit.register
def close_render():
    if proc35 is not None:
        proc35.stdin.close();proc35.wait(timeout=12)
def initialize37():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False
    random.seed(SEED29);torch.manual_seed(SEED29);np.random.seed(SEED29)
@lru_cache(4)
def model37(key):
    info=cfg['stages'][key]
    with np.load(BASE/'cad'/(key+'.npz'),allow_pickle=False) as x:
        return NS(**info,**dict(x))
@lru_cache(4)
def angle40(key):
    if key not in catalog():raise ValueError('Unknown stage')
    with np.load(BASE/'cad'/('view-'+key+'.npz'),allow_pickle=False) as x:return dict(x)
def follow41(stage,number):
    if not 1<=number<=len(registry47()[stage]['slots']):raise ValueError('Invalid slot')
    row=model37(stage).rows[number-1]
    assert row['uid']==registry47()[stage]['slots'][number-1]
    return row
def normalize(frames):
    x=torch.from_numpy(np.stack(frames)).cuda().permute(0,3,1,2).contiguous().float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
@torch.inference_mode()
def predictions(net,frames,floor):
    with torch.autocast("cuda",dtype=torch.bfloat16):out=net(normalize(frames))
    for i,score in enumerate(out["pred_logits"].float().sigmoid()[:,:,0]):
        chosen=(score>=floor).nonzero().flatten()
        masks=F.interpolate(out["pred_masks"][i,chosen].float()[:,None],size=(384,384),mode="bilinear",align_corners=False)[:,0]>0
        yield score[chosen].cpu().numpy(),masks
def advise(e,y,rgb,idx,previous):
    # No personal reference images or per-image features in the portable edition.
    return deepcopy(y.response),[]
def process(e,y,rgb,previous='',require_reference=False):
    if require_reference:raise ValueError('Reference evidence unavailable')
    return stable(e,y,rgb,{},previous)[0]
def boot():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Requires a BF16-capable CUDA GPU')
    if version('rfdetr')!='1.13.2':raise RuntimeError('Requires rfdetr==1.13.2')
    initialize37()
    def load(name,m):
        state=load_file(str(BASE/'weights'/(name+'.safetensors')))
        m.load_state_dict(state,strict=True)
        return m.eval().requires_grad_(False).cuda()
    def rf(name):
        opt=RFDETRSegSmallConfig(num_classes=1,group_detr=3,device='cpu',pretrain_weights=None)
        return load(name,build_model_from_config(opt,SegmentationTrainConfig(dataset_dir='.',output_dir='.')))
    surface=load('surface',Surface28())
    return NS(vision=NS(net=rf('camera'),branch=surface),detect=NS(net=rf('riboo-v81'),branch=surface),
        model=load('local',Local35(cfg['channels'])),extra=load('expert',Local35(cfg['channels'])),gate=cfg['gate'],mix=cfg['mix'])
