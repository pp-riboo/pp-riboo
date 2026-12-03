"""Read-only, train-only YCB-V backgrounds/cutouts for synthetic LEGO scenes.

No network, GPU, downloads, writes, dev RGB reads, CAD loads, or implicit labels.
These generic objects are NEVER LEGO or assembly-error positives. Each load
checks the frozen bytes. The only allowed source root is the prepared subset.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
DATA = RESEARCH / 'sources_v49/ycbv_scene_subset'
LOCK = HERE / 'data-lock.json'
TRAIN_SCENES = frozenset(['000000', '000001', '000002'])
DEV_SCENES = frozenset(['000003'])


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative(name):
    if not isinstance(name, str) or not name or ':' in name or '\\' in name:
        raise ValueError('Expected a source-relative POSIX path')
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ['..', '.'] for part in name.split('/')):
        raise ValueError('Source path traversal is forbidden')
    if any(not part for part in name.split('/')):
        raise ValueError('Empty source path components are forbidden')
    return path


def data_path(name):
    relative = safe_relative(name)
    result = (DATA / Path(*relative.parts)).resolve()
    if not result.is_relative_to(DATA.resolve()):
        raise ValueError('Source path escapes the prepared data root')
    return result


def validate_rows(train, dev):
    """Check metadata only; no evaluation image or mask pixels are opened."""
    expected = [('train', train, TRAIN_SCENES, 52, 12),
                ('dev', dev, DEV_SCENES, 15, 4)]
    image_sets = []
    for role, rows, scenes, count, images_count in expected:
        if len(rows) != count:
            raise ValueError('Prepared visible-instance count changed')
        if {r['scene'] for r in rows} != scenes:
            raise ValueError('Scene roles differ from the prepared split')
        if len({r['mask'] for r in rows}) != count:
            raise ValueError('Duplicate visible-instance masks')
        images = {r['image'] for r in rows}
        if len(images) != images_count:
            raise ValueError('Prepared image count changed')
        for row in rows:
            if row['role'] != role or row['domain'] != 'generic_non_lego':
                raise ValueError('Generic data role/domain violation')
            if row['LEGO'] is not False or row['assembly_error_label'] is not None:
                raise ValueError('Generic data cannot carry LEGO/error labels')
            if row['license'] != 'MIT':
                raise ValueError('Reviewed source license changed')
            for key, folder in [('image', 'rgb'), ('mask', 'mask_visib')]:
                path = safe_relative(row[key])
                if len(path.parts) != 3 or path.parts[:2] != (row['scene'], folder):
                    raise ValueError('Image/mask disagrees with declared scene')
        image_sets.append(images)
    if image_sets[0] & image_sets[1] or TRAIN_SCENES & DEV_SCENES:
        raise ValueError('Train and held-out generic scenes overlap')


class GenericTrainBank:
    """Twelve training backgrounds and 52 visible generic distractor cutouts.

    Do not treat the returned array as a LEGO-positive target. Store resulting
    composites as synthetic; only the inserted LEGO target defines its label.
    """
    def __init__(self):
        lock = json.loads(LOCK.read_text(encoding='utf-8'))
        if lock['allowed_train_scenes'] != sorted(TRAIN_SCENES):
            raise ValueError('Frozen scene allowlist changed')
        if lock['generic_dev_images_used'] or lock['LEGO'] or lock['assembly_error_labels']:
            raise ValueError('Unexpected data use in frozen loader contract')
        for name, expected in lock['source_metadata'].items():
            relative = safe_relative(name)
            path = (RESEARCH / Path(*relative.parts)).resolve()
            if not path.is_relative_to((RESEARCH / 'sources_v49').resolve()):
                raise ValueError('Metadata leaves the prepared source folder')
            if sha(path) != expected:
                raise ValueError('Prepared source metadata hash changed')
        self.image_names = tuple(sorted(lock['images']))
        self.instances = tuple(lock['instances'])
        self._images = lock['images']
        self._masks = lock['masks']
        if len(self.image_names) != 12 or len(self.instances) != 52:
            raise ValueError('Unexpected training bank size')
        if {safe_relative(name).parts[0] for name in self.image_names} != TRAIN_SCENES:
            raise ValueError('Training bank contains a non-training image')
        for instance in self.instances:
            if instance['image'] not in self._images or instance['mask'] not in self._masks:
                raise ValueError('Instance is outside the frozen training allowlist')

    def load_image(self, name):
        if name not in self._images:
            raise ValueError('Only the twelve frozen training RGB images are allowed')
        path = data_path(name)
        if sha(path) != self._images[name]['sha256']:
            raise ValueError('Training RGB hash changed')
        with Image.open(path) as source:
            image = np.array(source.convert('RGB'))
        if image.shape != (480, 640, 3) or image.dtype != np.uint8:
            raise ValueError('Unexpected prepared RGB format')
        return image

    def load_cutout(self, index):
        if not isinstance(index, int) or not 0 <= index < len(self.instances):
            raise ValueError('Generic cutout index outside training allowlist')
        instance = self.instances[index]
        image = self.load_image(instance['image'])
        path = data_path(instance['mask'])
        if sha(path) != self._masks[instance['mask']]:
            raise ValueError('Training mask hash changed')
        with Image.open(path) as source:
            mask = np.array(source.convert('L')) > 0
        if mask.shape != image.shape[:2] or not mask.any():
            raise ValueError('Generic mask must be visible and match the RGB')
        y, x = np.where(mask)
        box = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
        if box != instance['box_xyxy']:
            raise ValueError('Generic visible-mask box changed')
        x1, y1, x2, y2 = box
        metadata = dict(instance, domain='generic_non_lego', LEGO=False,
                        assembly_error_label=None, role='train',
                        real_capture=False, source_real_capture=True,
                        intended_use='synthetic_background_or_distractor_only',
                        visible_mask_only=True, amodal_silhouette=False)
        return image[y1:y2, x1:x2].copy(), mask[y1:y2, x1:x2].copy(), metadata
