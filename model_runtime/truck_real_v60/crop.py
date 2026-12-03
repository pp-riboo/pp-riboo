"""Metadata-free crop for this desk-capture pilot; not a general detector."""
import cv2
import numpy as np
from PIL import Image, ImageOps

def object_crop(source):
    image = ImageOps.exif_transpose(source).convert('RGB')
    w, h = image.size
    scale = 480 / max(w, h)
    frame = np.asarray(image.resize((round(w * scale), round(h * scale))))
    sh, sw = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    mask = (hsv[:, :, 2] < 118) | (hsv[:, :, 1] > 85) & (hsv[:, :, 2] < 215)
    mask[:int(0.265 * sh)] = False
    mask[int(0.84 * sh):] = False
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, _, stats, centers = cv2.connectedComponentsWithStats(closed)
    eligible = [i for i in range(1, count) if abs(centers[i, 0] / sw - 0.5) < 0.44 and 0.32 < centers[i, 1] / sh < 0.78 and (stats[i, 4] > 0.003 * sw * sh)]
    if not eligible:
        raise ValueError('Truck crop unavailable; supply a closer photo')
    x, y, bw, bh, _ = stats[max(eligible, key=lambda i: stats[i, 4])]
    box = [max(0, (x - 0.09 * bw) / sw), max(0, (y - 0.12 * bh) / sh), min(1, (x + 1.09 * bw) / sw), min(1, (y + 1.12 * bh) / sh)]
    crop = image.crop(tuple((round(e * s) for e, s in zip(box, (w, h, w, h)))))
    crop.thumbnail((720, 720), Image.Resampling.LANCZOS)
    return (Image.frombytes('RGB', crop.size, crop.tobytes()), box)
