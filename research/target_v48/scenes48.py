"""CPU-only clutter augmentation from caller-supplied public train/dev images.

The caller must choose base and donor from the SAME split and DIFFERENT object
sequences. No files, split tables, model weights, or evaluation answers are read
here. Output is synthetic clutter, never a new real capture or assembly error.
Coordinates are integer half-open (left, top, right, bottom) rectangles.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

GUARD_PIXELS = 8
MIN_BACKGROUND_SIDE = 24


def _validate(image, mask):
    image = np.asarray(image)
    mask = np.asarray(mask)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('image must be uint8 RGB [height,width,3]')
    if mask.ndim != 2 or mask.shape != image.shape[:2]:
        raise ValueError('mask must have the same height and width as image')
    if not all(image.shape[:2]):
        raise ValueError('empty images are not supported')
    return image, mask.astype(bool, copy=False)


def _box(mask):
    yy, xx = np.where(mask)
    if not len(xx):
        return None
    return (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1)


def _guard(box, width, height):
    if box is None:
        return None
    left, top, right, bottom = box
    return (max(0, left - GUARD_PIXELS), max(0, top - GUARD_PIXELS),
            min(width, right + GUARD_PIXELS), min(height, bottom + GUARD_PIXELS))


def _intersects(a, b):
    return (max(a[0], b[0]) < min(a[2], b[2])
            and max(a[1], b[1]) < min(a[3], b[3]))


def _placement(width, height, canvas_width, canvas_height, occupied, rng):
    if width > canvas_width or height > canvas_height:
        return None
    # Try random placement, then corners/edge midpoints for sparse free strips.
    positions = [(int(rng.integers(canvas_width - width + 1)),
                  int(rng.integers(canvas_height - height + 1))) for _ in range(48)]
    positions.extend((x, y) for x in (0, (canvas_width - width) // 2, canvas_width - width)
                     for y in (0, (canvas_height - height) // 2, canvas_height - height))
    for x, y in positions:
        box = (x, y, x + width, y + height)
        if not any(_intersects(box, other) for other in occupied):
            return box
    return None


def _resize_rgb(image, width, height):
    return np.array(Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR))


def make_scene(imageRGB, maskBool, donorRGB, donorMaskBool, rng):
    """Add one intact donor cutout and 1–2 synthetic marker fragments if space permits.

    Native canvas size, target pixels, target bounding box + 8px margin, and the
    target mask are preserved. Donors retain aspect ratio and are never mirrored.
    Markers cannot cover either the target or an already placed donor. No object
    is clipped to fit the canvas. A failed placement is recorded rather than forced.
    """
    image, mask = _validate(imageRGB, maskBool)
    donor, donor_mask = _validate(donorRGB, donorMaskBool)
    canvas = image.copy()
    height, width = mask.shape
    target_box = _box(mask)
    protected = _guard(target_box, width, height)
    occupied = [] if protected is None else [protected]
    metadata = dict(
        domain='synthetic_clutter', real_capture=False, assembly_error_labels=False,
        requires_same_split_donor=True, requires_different_donor_sequence=True,
        canvas_size=[width, height], target_bbox=target_box, protected_bbox=protected,
        guard_pixels=GUARD_PIXELS, target_mask_changed=False, placements=[], skipped=[],
    )

    donor_box = _box(donor_mask)
    if donor_box is None:
        metadata['skipped'].append(dict(kind='donor', reason='empty_donor_mask'))
    else:
        left, top, right, bottom = donor_box
        crop = donor[top:bottom, left:right]
        alpha = donor_mask[top:bottom, left:right]
        long_side = int(rng.integers(60, 141))
        scale = long_side / max(crop.shape[:2])
        out_width = max(1, round(crop.shape[1] * scale))
        out_height = max(1, round(crop.shape[0] * scale))
        cutout = _resize_rgb(crop, out_width, out_height)
        resized_mask = np.array(Image.fromarray(alpha.astype(np.uint8) * 255).resize(
            (out_width, out_height), Image.Resampling.NEAREST)) > 0
        box = _placement(out_width, out_height, width, height, occupied, rng)
        if box is None or not resized_mask.any():
            metadata['skipped'].append(dict(kind='donor', reason=(
                'no_nonoverlapping_space' if box is None else 'empty_resized_mask'),
                requested_size=[out_width, out_height]))
        else:
            x0, y0, x1, y1 = box
            region = canvas[y0:y1, x0:x1]
            region[resized_mask] = cutout[resized_mask]
            occupied.append(box)
            metadata['placements'].append(dict(
                kind='real_donor_cutout', bbox=box, source_bbox=donor_box,
                source_size=[crop.shape[1], crop.shape[0]],
                output_size=[out_width, out_height], long_side=long_side,
                mirrored=False, clipped=False, alpha_pixels=int(resized_mask.sum())))

    marker_count = int(rng.integers(1, 3))
    metadata['requested_marker_count'] = marker_count
    for _ in range(marker_count):
        cells_y, cells_x = int(rng.integers(3, 8)), int(rng.integers(3, 8))
        cell_pixels = int(rng.integers(4, 10))
        kind = 'procedural_checkerboard' if rng.random() < .5 else 'procedural_marker_fragment'
        if kind == 'procedural_checkerboard':
            pattern = np.indices((cells_y, cells_x)).sum(0) % 2
        else:
            pattern = rng.integers(0, 2, (cells_y, cells_x))
            pattern[0, :] = 0
            pattern[:, 0] = 0
        pattern = np.repeat(np.repeat(pattern, cell_pixels, axis=0), cell_pixels, axis=1)
        dark, light = int(rng.integers(0, 45)), int(rng.integers(210, 256))
        pixels = np.repeat(np.where(pattern, light, dark).astype(np.uint8)[:, :, None], 3, axis=2)
        patch_height, patch_width = pattern.shape
        box = _placement(patch_width, patch_height, width, height, occupied, rng)
        if box is None:
            metadata['skipped'].append(dict(kind=kind, reason='no_nonoverlapping_space',
                                            requested_size=[patch_width, patch_height]))
            continue
        x0, y0, x1, y1 = box
        canvas[y0:y1, x0:x1] = pixels
        occupied.append(box)
        metadata['placements'].append(dict(kind=kind, bbox=box,
                                            generated_pattern=True, actual_marker_id=None))

    if protected is not None:
        x0, y0, x1, y1 = protected
        assert np.array_equal(canvas[y0:y1, x0:x1], image[y0:y1, x0:x1])
    assert np.array_equal(canvas[mask], image[mask])
    metadata['target_pixels_preserved'] = True
    metadata['placed_donor_count'] = sum(p['kind'] == 'real_donor_cutout' for p in metadata['placements'])
    metadata['placed_marker_count'] = sum(p['kind'] != 'real_donor_cutout' for p in metadata['placements'])
    return canvas, mask.copy(), metadata


def background_crop(imageRGB, maskBool, rng):
    """Return a safe real background strip, preserving aspect ratio and max side640.

    No inpainting, target erasure, or synthetic texture is used. The original
    target-mask intersection must be zero. None means no sufficiently wide strip.
    This is a derived crop of an existing photo, not an additional captured photo.
    """
    image, mask = _validate(imageRGB, maskBool)
    height, width = mask.shape
    target = _guard(_box(mask), width, height)
    if target is None:
        strips = [(0, 0, width, height)]
    else:
        left, top, right, bottom = target
        strips = [(0, 0, width, top), (0, bottom, width, height),
                  (0, 0, left, height), (right, 0, width, height)]
    strips = [box for box in strips if min(box[2] - box[0], box[3] - box[1]) >= MIN_BACKGROUND_SIDE]
    strips = [box for box in strips if not mask[box[1]:box[3], box[0]:box[2]].any()]
    if not strips:
        return None
    areas = np.array([(r - l) * (b - t) for l, t, r, b in strips], dtype=float)
    box = strips[int(rng.choice(len(strips), p=areas / areas.sum()))]
    left, top, right, bottom = box
    pixels = image[top:bottom, left:right].copy()
    assert not mask[top:bottom, left:right].any()
    native_height, native_width = pixels.shape[:2]
    scale = min(1., 640 / max(native_height, native_width))
    if scale < 1.:
        pixels = _resize_rgb(pixels, max(1, round(native_width * scale)),
                             max(1, round(native_height * scale)))
    metadata = dict(domain='real_background_crop', new_capture=False,
                    source_bbox=box, source_size=[native_width, native_height],
                    output_size=[pixels.shape[1], pixels.shape[0]],
                    target_mask_pixels=0, guard_pixels=GUARD_PIXELS,
                    mirrored=False, inpainted=False, target_erased=False)
    return pixels, metadata
