"""Canonical EXIF display decoding, with the provider-K convention explicit.

This is a posthoc frame-convention sensitivity experiment, not a certified
physical-camera correction. No pose/assembly labels enter this module.
"""
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def pixel_sha(rgb):
    rgb = np.ascontiguousarray(rgb)
    digest = hashlib.sha256(np.asarray(rgb.shape, dtype='<u8').tobytes())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def canonical_rgb(blob):
    with Image.open(io.BytesIO(blob)) as original:
        orientation = original.getexif().get(274)
        assert orientation is None or orientation in range(1, 9)
        original_size = list(original.size)
        # Only the standardized source tag selects a transform; never GT.
        oriented = ImageOps.exif_transpose(original)
        rgb = np.array(oriented.convert('RGB')).copy()
        metadata = dict(exif_orientation=orientation, original_dimensions_wh=original_size,
                        canonical_dimensions_wh=list(oriented.size))
    return rgb, metadata


def decode(blob, calibration, long_edge=640, previous_dimensions_wh=None):
    rgb, metadata = canonical_rgb(blob)
    h, w = rgb.shape[:2]
    intrinsic = np.asarray(calibration['intrinsics_mtx'], dtype=float)
    distortion = np.asarray(calibration['dist_coeffs'], dtype=float)
    assert intrinsic.shape == (3, 3) and np.isfinite(intrinsic).all()
    # Deliberately keep provider K/D. Its coordinate convention is unverified.
    # Do not rotate camera axes, GT pose, or choose K to fit an answer.
    rgb = cv2.undistort(rgb, intrinsic, distortion)
    if previous_dimensions_wh is None:
        size = (round(w*long_edge/max(w, h)), round(h*long_edge/max(w, h)))
    else:
        size = tuple(previous_dimensions_wh)
        assert max(size) == long_edge
        if metadata['exif_orientation'] in [5, 6, 7, 8]:
            size = size[::-1]
    scaled = intrinsic.copy()
    scaled[0] *= size[0]/w
    scaled[1] *= size[1]/h
    result = cv2.resize(rgb, size)
    metadata['processed_dimensions_wh'] = list(size)
    return result, scaled, metadata


def save_clean_png(path, rgb):
    Image.fromarray(rgb).save(path)
    with Image.open(path) as result:
        assert not result.getexif()
        assert not any(key.lower() in ['exif', 'icc_profile', 'xmp'] for key in result.info)


def validate_protocol():
    lock = read(HERE/'protocol-frozen.json')
    assert sha(HERE/'protocol.json') == lock['protocol_sha256']
    protocol = read(HERE/'protocol.json')
    for name, digest in protocol['source_hashes'].items():
        assert sha(HERE/name) == digest
    for name, digest in protocol['immutable_inputs'].items():
        path = (RESEARCH/name).resolve()
        assert path.is_relative_to(RESEARCH.resolve())
        assert sha(path) == digest
    return protocol, lock
