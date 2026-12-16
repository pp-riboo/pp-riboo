from types import SimpleNamespace as NS
import numpy as np,cv2,math
from scipy.spatial.transform import Rotation
import raster
from cad import build
SIZE32=384
def raster29(g,r,t,size,f,omit):
    x=g.x@r+t
    u=(1.+f*x[:,:2]/x[:,2:])*(size*.5)
    keep=np.flatnonzero(~np.isin(g.owner,omit))
    tri=g.t[keep]
    ids,_=raster.faces(size,u[tri],1./x[tri,2])
    return np.where(ids<0,-1,keep[ids])
def alter39(g,parts,n,after):
    rows=parts.copy();rows[n-1]=after
    m=build(g.lib,dict(parts=rows,added=[]))
    m.x=((m.x.astype('d')*m.diameter+m.origin-g.origin)/g.diameter).astype('f')
    m.palette=g.palette;m.color=g.palette[m.owner]
    return m
COLOR21 = np.float32([[158, 28, 30], [33, 42, 53], [31, 33, 37], [210, 215, 211], [250, 244, 235], [98, 102, 108], [151, 162, 167], [95, 96, 97], [50, 122, 181], [243, 197, 72], [211, 120, 69], [41, 123, 95], [109, 151, 146], [36, 37, 38], [128, 55, 39]])
def palette25(m, rng, idx):
    palette = m.rgb.copy()
    if idx % 4 == 1:
        l = rng.integers(0, len(COLOR21), len(palette))
        palette = COLOR21[l].copy()
    elif idx % 4 == 2:
        num = rng.integers(1, 4)
        subset = COLOR21[rng.integers(len(COLOR21), size=num)]
        palette = subset[rng.integers(num, size=len(palette))].copy()
    palette = np.clip((palette + 5) * np.float32(rng.uniform(0.93, 1.07, (len(palette), 1))), 9.0, 248.0)
    return palette
def basis23(a=36, e=32, r=0):
    a, b, c = np.deg2rad([a, e, r])
    x = np.float32([np.cos(a), 0, np.sin(a)])
    y = np.float32([-np.sin(b) * np.sin(a), np.cos(b), np.sin(b) * np.cos(a)])
    return np.stack([np.cos(c) * x + np.sin(c) * y, -np.sin(c) * x + np.cos(c) * y, np.cross(x, y)])
def camera32(g, rng, mode):
    if rng.random() < 0.32 or mode == 'back':
        r = Rotation.random(random_state=rng).as_matrix()
    else:
        a = rng.uniform(-180, 180)
        e = rng.uniform(8, 65)
        roll = rng.uniform(-165, 165) if mode == 'angled' else rng.uniform(-23, 23)
        r = basis23(a, -e, roll).T
    r = np.float32(r)
    f = float(np.exp(rng.uniform(np.log(1.22), np.log(6.9))))
    radius = rng.uniform(0.36, 0.84)
    if mode in ('distant', 'thin'):
        radius = rng.uniform(0.19, 0.46)
    if mode in ('large', 'clipped'):
        radius = rng.uniform(0.64, 0.9)
    center = (rng.uniform(-1.0, 1.0, 2) * (0.86 * (1.0 - radius))).astype('f')
    if mode == 'clipped':
        center[rng.integers(0, 2)] = rng.choice([-1.0, 1.0]) * (1.0 - radius + rng.uniform(0.035, 0.18))
    xyz = g.x @ r
    z = float(np.max(np.ptp(xyz[:, :2], axis=0)) * 0.5 * f / radius)
    t = np.float32([0.0, 0.0, max(z, 0.6)])
    for i in range(8):
        v = xyz + t
        uv = v[:, :2] * (f / v[:, 2:].clip(0.01))
        lo = uv.min(0)
        hi = uv.max(0)
        ctr = (lo + hi) * 0.5
        span = float((hi - lo).max() * 0.5)
        t[:2] += (center - ctr) * (0.87 * t[2] / f)
        t[2] = np.clip(t[2] * (0.28 + 0.72 * span / radius), 0.59, 32.0)
    assert (xyz[:, 2] + t[2]).min() > 0.025
    return (r, t, f)
def raster32(g, rot, trans, focal, omit=(), size=SIZE32):
    ix = raster29(g, rot, trans, size, focal, omit)
    mask = ix >= 0
    ids = np.where(mask, g.owner[ix], 0).astype('u1')
    norm = g.norm @ rot
    norm[norm[:, 2] > 0] *= -1.0
    norm[:, 2] *= -1.0
    return NS(ids=ids, index=ix, fg=mask, norm=norm, face=ix)
def focus82(kind, actions, areas, g, safe, mode, rng):
    if kind in actions:
        items = actions[kind]
    else:
        items = [dict(slot=i) for i in range(1, len(areas)) if areas[i] >= 30]
    if not items:
        return None
    good = [q for q in items if areas[q['slot']] >= 30]
    if not good:
        return None

    def quality(q):
        n = q['slot']
        area = int(areas[n])
        same = (np.linalg.norm(g.palette[1:] - g.palette[n], axis=1) < 28.0) & (areas[1:] > 18)
        bonus = 0.64 * float(n in safe) if kind == 'missing' else 0.0
        if mode == 'small':
            bonus -= abs(np.log(area / 127.0))
        elif mode == 'partial':
            bonus -= abs(np.log(area / 460.0))
        elif mode == 'similar':
            bonus += 0.38 * np.log1p(same.sum())
        else:
            bonus += min(1.0, area / 160.0)
        return bonus + rng.uniform(-0.65, 0.65)
    return max(good, key=quality)
def disorder39(g, parts, ref, r, t, f, kind, candidate, rng):
    n = candidate['slot']
    if kind in ('missing', 'occluded'):
        return (g, raster32(g, r, t, f, [n]))
    if kind == 'paint':
        diff = np.linalg.norm(COLOR21 - g.palette[n], axis=1)
        pool = np.where(diff > 112.0)[0]
        if not len(pool):
            pool = np.argsort(-diff)[:3]
        color = COLOR21[rng.choice(pool)]
        other = NS(**vars(g))
        other.palette = g.palette.copy()
        other.palette[n] = color
        other.color = other.palette[g.owner]
        return (other, ref)
    moved = alter39(g, parts, n, candidate['after'])
    replacement = raster32(moved, r, t, f)
    unexpected = (replacement.ids != n) & (ref.ids != n) & (replacement.ids != ref.ids)
    assert unexpected.sum() < 12
    return (moved, replacement)
def change82(g, row, ref, r, t, f, kind, option, rng):
    if kind == 'covered':
        return (g, ref)
    return disorder39(g, row['part'], ref, r, t, f, kind, option, rng)
def tables35():
    # No third-party photographs. Procedural RGB textures, unlike the original bank.
    rng=np.random.default_rng(9835)
    return [np.clip(cv2.resize(rng.normal(rng.uniform(60,190),19,(15,15,3)),(128,128)),0,255).astype('u1') for _ in range(32)]
def surroundings35(a, b, front, alternate, rng):
    if rng.random() > 0.56:
        return
    bank = tables35()
    bg = cv2.resize(bank[rng.integers(len(bank))], (384, 384), interpolation=cv2.INTER_LINEAR)
    bg = np.rot90(bg, rng.integers(4))
    k = float(rng.uniform(0.4, 0.88))
    for frame, v in ((a, front), (b, alternate)):
        m = (~v.fg).astype('f')
        w = (k * cv2.GaussianBlur(cv2.erode(m, None), (5, 5), 0.9))[:, :, None]
        frame[:] = np.uint8(np.rint(frame * (1.0 - w) + bg * w))
def veil32(q, image, alternative, used, mode, rng):
    screen = np.zeros(q.fg.shape, 'u1')
    y, x = np.where(used)
    if mode == 'occluded_control' and (not len(y)):
        return screen
    if mode in ('external_partial', 'center_partial', 'occluded_control'):
        if mode == 'occluded_control':
            delta = np.any(image != alternative, 2) | used
            yy, xx = np.where(delta)
            p = int(rng.integers(2, 9))
            a, b = (xx.min() - p, yy.min() - p)
            c, d = (xx.max() + p, yy.max() + p)
            cv2.rectangle(screen, (int(a), int(b)), (int(c), int(d)), 1, -1)
        else:
            theta = rng.uniform(-np.pi, np.pi)
            normal = np.array([np.cos(theta), np.sin(theta)])
            dx, dy = normal
            level = x * dx + y * dy
            boundary = np.quantile(level, rng.uniform(0.53, 0.85))
            aim = np.float64([x.mean(), y.mean()])
            p = aim + normal * (boundary - aim @ normal)
            ortho = np.array([-dy, dx])
            h = max(22.0, float(np.ptp(level)) * 0.86)
            w = rng.uniform(0.1, 0.43) * SIZE32
            poly = np.int32(np.rint([p - h * ortho, p + h * ortho, p + h * ortho - normal * w, p - h * ortho - normal * w]))
            cv2.fillConvexPoly(screen, poly, 1)
    elif mode in ('angled', 'large') and rng.random() < 0.42:
        p = rng.integers(25, SIZE32 - 25, 2)
        v = int(rng.integers(15, 48))
        cv2.circle(screen, tuple(p), v, 1, -1)
    if screen.any():
        a = screen > 0
        medium = np.float32(rng.uniform([36, 32, 31], [223, 207, 235]))
        texture = (medium + rng.normal(0, 3, (int(a.sum()), 3))).clip(0, 255).astype('u1')
        image[a] = texture
        alternative[a] = texture
    return screen
def jpg37(x, q):
    ok, body = cv2.imencode('.jpg', x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    return cv2.imdecode(body, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
def drift35(r, t, f, rng):
    sigma = float(rng.choice([0.22, 0.46, 0.64, 1.04, 1.82, 3.8]))
    r1 = r @ Rotation.from_rotvec(rng.normal(0, 0.0071 * sigma, 3)).as_matrix()
    crop = t[:2] * f / t[2]
    c = crop + rng.normal(0, sigma / 212.0, 2)
    ratio = math.exp(rng.normal(0, 0.042 * sigma))
    f1 = float(np.clip(f * ratio, 1.0, 9.5))
    z1 = np.clip(t[2] * f1 / f * math.exp(rng.normal(0.0, 0.0041 * sigma)), 0.59, 34.0)
    t1 = np.r_[c * z1 / f1, z1]
    return (r1, t1, f1)
def material21(rng, sz):
    tone = np.float32(rng.choice([[224, 212, 195], [190, 156, 119], [200, 177, 150], [79, 88, 89], [208, 212, 212], [241, 241, 239], [35, 35, 40], [134, 159, 160], [151, 164, 187]]))
    tone = np.clip(tone + rng.normal(0, 12, 3), 12, 250).astype('f')
    light = cv2.resize(rng.normal(0, 16, (3, 3)).astype('f'), (sz, sz), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.5:
        grain = cv2.resize(rng.normal(0, 6, (240, 6)).astype('f'), (sz, sz))
        if rng.random() < 0.4:
            grain = grain.T
        light += grain
    img = tone + light[:, :, None]
    if rng.random() < 0.24:
        step = int(rng.integers(14, 72))
        shade = (tone * rng.uniform(0.38, 0.9)).tolist()
        for i in range(int(rng.integers(step)), sz, step):
            cv2.line(img, (i, 0), (i, sz), shade, 1)
            cv2.line(img, (0, i), (sz, i), shade, 1)
    if rng.random() < 0.28:
        for _ in range(int(rng.integers(1, 5))):
            x, y = rng.integers(20, sz - 20, 2)
            side = int(rng.integers(14, 45))
            c = rng.uniform(28.0, 242.0, 3)
            cv2.rectangle(img, (x, y), (x + side, y + side), tuple(c), -1)
            if rng.random() < 0.65:
                cv2.rectangle(img, (x + 3, y + 3), (x + side - 3, y + side - 3), (228.0, 228.0, 228.0), 2)
    return img
def lighting37(g, r, t, m, face, seed, change=0, paint=None):
    rng = np.random.default_rng(seed)
    ids = np.where(face >= 0, g.owner[face], 0).astype('u2')
    uv = np.linspace(-1, 1, 384, dtype='f')
    mask = face >= 0
    normal = g.norm @ np.float32(r)
    normal[normal[:, 2] > 0.0] *= -1.0
    normal[:, 2] *= -1.0
    color = g.color.copy()
    if change and paint is not None:
        color[g.owner == change] = paint
    lamp = np.float32([rng.uniform(-1.0, 1.0), rng.uniform(-1.2, 0.2), rng.uniform(0.45, 1.2)])
    lamp /= np.linalg.norm(lamp)
    side = lamp * np.float32([-0.8, -0.41, 0.63])
    refl = 2.0 * (normal @ lamp) * normal[:, 2] - lamp[2]
    diffuse = 0.54 + 0.1 * normal[:, 2] - 0.1 * normal[:, 1] + 0.42 * np.clip(normal @ lamp, 0.0, 1.0) + 0.14 * np.clip(normal @ side, 0.0, 1.0)
    gloss = rng.uniform(42, 98) * np.maximum(0.0, refl) ** rng.uniform(4.0, 28.0)
    albedo = color * (diffuse[:, None] * rng.uniform(0.88, 1.1, (1, 3))) + gloss[:, None]
    penumbra = np.zeros((384, 384), 'f')
    for length, blur, level in [(2.0, 2.0, 0.3), (12.0, 7.0, 0.19), (18.0, 21.0, 0.12)]:
        offset = np.float32([[1, 0, -lamp[0] * length], [0, 1, -lamp[1] * length]])
        shade = cv2.warpAffine(mask.astype('f'), offset, (384, 384))
        penumbra += cv2.GaussianBlur(shade, (0, 0), blur) * level
    bg = material21(rng, 384) * (1.0 - penumbra[:, :, None])
    support = mask.astype('f')
    ring = cv2.GaussianBlur((cv2.dilate(ids, None) != cv2.erode(ids, None)).astype('f'), (3, 3), 0.61)
    softness = cv2.GaussianBlur(support, (7, 7), 1.65)
    ink = albedo[face] * (1.0 - rng.uniform(0.045, 0.23) * ring - 0.17 * (1.0 - softness))[:, :, None]
    frame = np.where(mask[:, :, None], ink, bg)
    bias = uv[None, :] * rng.uniform(-0.11, 0.11) + uv[:, None] * rng.uniform(-0.11, 0.11) + rng.uniform(0.91, 1.12)
    frame = (frame * bias[:, :, None] / 255.0).clip(0.0, 1.0) ** rng.uniform(0.8, 1.17) * 255.0
    spread = rng.uniform(0.45, 1.12)
    rgb = cv2.GaussianBlur(frame.astype('f'), (0, 0), spread)
    rgb += rng.standard_normal(rgb.shape, dtype='f') * rng.uniform(1.0, 4.0)
    return np.uint8(rgb.clip(0.0, 255.0))
def lamp32(n, rng):
    light = rng.uniform([-0.88, -1.0, 0.15], [0.88, 0.45, 1.1])
    light /= np.linalg.norm(light)
    half = light + [0.0, 0.0, 1.0]
    half /= np.linalg.norm(half)
    env = rng.uniform(0.38, 0.72) + n[:, 2] * rng.uniform(0.05, 0.24) - n[:, 1] * rng.uniform(0.04, 0.26)
    amount = env + np.maximum(0, n @ light) * rng.uniform(0.29, 0.66)
    gloss = (n @ half).clip(0.0, 1.0)
    return (light, np.float32(amount).clip(0.22, 1.23), np.float32(rng.uniform(8.0, 56.0) * gloss ** rng.uniform(14.0, 80.0) + 8.0 * gloss ** 6))
def blurred32(q, sigma):
    return cv2.GaussianBlur(q, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
def optics32(g, q, seed):
    rng = np.random.default_rng(seed)
    s = SIZE32
    light, amt, gloss = lamp32(q.norm, rng)
    col = (g.color * amt[:, None] + gloss[:, None] + rng.uniform(-1.0, 9.0)).clip(0.0, 250.0)
    bg = material21(rng, s)
    ix = q.ids
    gap = (ix != cv2.dilate(ix, None)) | (ix != cv2.erode(ix, None))
    edge = cv2.GaussianBlur(gap.astype('f'), (3, 3), rng.uniform(0.56, 0.91))
    normal = np.where(q.fg[:, :, None], q.norm[q.index], 0.0)
    ao = blurred32(np.maximum(0.0, cv2.dilate(normal[:, :, 2], np.ones((7, 7), 'u1')) - normal[:, :, 2]), 1.4)
    ink = col[q.index] * (1.0 - edge * rng.uniform(0.06, 0.32) - ao * rng.uniform(0.08, 0.25))[:, :, None]
    u, v = light[:2] * -rng.uniform(3, 19)
    shadow = cv2.warpAffine(q.fg.astype('f'), np.float32([[1, 0, u], [0, 1, v]]), (s, s))
    shadow = blurred32(shadow, rng.uniform(2.0, 9.0))
    result = bg * (1.0 - rng.uniform(0.08, 0.44) * shadow[:, :, None])
    result[q.fg] = ink[q.fg]
    result *= rng.uniform(0.87, 1.14, (1, 1, 3))
    grain = rng.standard_normal(result.shape, dtype='f') * rng.uniform(0.0, 5.0)
    return blurred32(result + grain, rng.uniform(0.36, 1.1)).clip(0.0, 255.0).astype('u1')
def pair82(original, row, key, actions, safe):
    kind, seed = key
    rng = np.random.default_rng(seed)
    mode = str(rng.choice(['small', 'small', 'similar', 'partial', 'partial', 'ordinary', 'wide']))
    styles = ['front', 'large', 'large', 'angled', 'front', 'interior', 'back', 'clipped']
    for attempt in range(16):
        proj = str(rng.choice(styles + (['distant'] if mode == 'small' else [])))
        g = NS(**vars(original))
        if mode == 'similar' or rng.random() < 0.18:
            g.palette = palette25(NS(rgb=original.palette), rng, 2 if mode == 'similar' else 1)
            g.color = g.palette[g.owner]
        r, t, f = camera32(g, rng, proj)
        a = raster32(g, r, t, f)
        area = np.bincount(a.ids.ravel(), minlength=g.count + 1)
        edit = focus82(kind, actions, area, g, safe, mode, rng)
        if edit is None:
            continue
        n = edit['slot']
        try:
            actual, b = change82(g, row, a, r, t, f, kind, edit, rng)
        except AssertionError as exc:
            if str(exc):
                raise
            continue
        before = a.ids == n
        if kind == 'missing':
            assert not (b.ids == n).any() and np.array_equal(a.ids[~before], b.ids[~before])
        seedlight = int(rng.integers(10, 2 ** 31 - 1))
        style = 'cast' if rng.random() < 0.54 else 'optical'

        def take(geom, info):
            if style == 'cast':
                return lighting37(geom, r, t, None, info.face, seedlight)
            return optics32(geom, info, seedlight)
        x = take(g, a)
        y = x.copy() if kind == 'covered' else take(actual, b)
        if rng.random() < 0.62:
            surroundings35(x, y, a, b, rng)
        cover = np.zeros_like(a.ids, bool)
        if kind == 'covered':
            assert np.array_equal(x, y)
            cover = veil32(a, y.copy(), y, before, 'occluded_control' if rng.random() < 0.5 else 'center_partial', rng) > 0
            if not (cover & before).any():
                continue
        elif mode == 'partial' or rng.random() < 0.15:
            cover = veil32(a, x, y, before, 'external_partial', rng) > 0
        common = np.zeros_like(cover) if kind == 'covered' else cover
        quality = int(rng.integers(57, 98))
        x, y = (jpg37(x, quality), jpg37(y, quality))
        diff = np.max(np.abs(x.astype('i2') - y.astype('i2')), axis=2)
        visible = before & ~cover
        evidence = visible & (diff >= 8) & (kind != 'covered')
        count = int(visible.sum())
        sig = int(evidence.sum())
        if kind != 'covered' and (count < 24 or sig < max(10, 0.08 * count)):
            continue
        if np.array_equal(x, y):
            continue
        q = drift35(r, t, f, rng)
        label = dict(slot=n, kind=kind, mode=mode, camera_mode=proj, style=style, seed=seed, attempt=attempt, design=g.design[n], after=edit.get('after'), rgb_after=actual.palette[n].tolist() if kind == 'paint' else None, before=int(before.sum()), visible=count, signal=sig, measurable=kind != 'covered', small=count < 256, partial=bool(0 < count < 0.6 * before.sum()), supported=n in safe, similar=int(((np.linalg.norm(g.palette[1:] - g.palette[n], axis=1) < 28.0) & (area[1:] > 18)).sum()) > 1)
        raw = dict(image=np.stack([x, y]), truth=a.ids, observed=np.stack([np.where(common, 0, a.ids), np.where(cover, 0, b.ids)]), cover=np.packbits(cover, axis=1), delta=np.packbits(evidence, axis=1), blocked=np.packbits((b.ids == n) & ~before, axis=1), ref_color=g.palette, camera=r, offset=t, lens=f, perturbed=q[0], moved=q[1], initial=q[2])
        return (raw, label)
    return None
