"""Fetch only preselected public RGBs after the complete inference freeze."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import urllib.request

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def acquire(model_freeze):
    model_freeze = Path(model_freeze).resolve()
    assert model_freeze.is_relative_to(RESEARCH.resolve()) and model_freeze.is_file()
    frozen_hash = sha(model_freeze)
    assert read(model_freeze)['evaluation_selection_sha256'] == sha(HERE/'selection-frozen.json')
    selection = read(HERE / 'evaluation-selection.json')
    lock = read(HERE / 'selection-frozen.json')
    assert sha(HERE / 'evaluation-selection.json') == lock['selection_sha256']
    assert selection['total_original_bytes'] <= selection['download_cap_bytes']
    # The freeze hash binds the chosen model, proposal algorithm and policy.
    if (HERE / 'eval-acquisition.json').exists():
        previous = read(HERE / 'eval-acquisition.json')
        assert previous['model_freeze_sha256'] == frozen_hash
        for row in previous['rows']:
            assert sha(RESEARCH / row['image']) == row['processed_sha256']
        return previous['rows']
    import cv2
    import numpy as np
    from PIL import Image
    destination = HERE / 'eval-images'
    destination.mkdir(exist_ok=True)
    write(HERE / 'acquisition-start.json', dict(model_freeze_sha256=frozen_hash,
          selection_sha256=sha(HERE / 'evaluation-selection.json'), answers_read=False))
    rows = []
    total = 0
    for item in selection['fresh_cases']:
        assert sha(model_freeze) == frozen_hash
        url = f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{selection["commit"]}/{item["path"]}'
        with urllib.request.urlopen(url, timeout=60) as response:
            blob = response.read(item['size'] + 1)
        assert len(blob) == item['size']
        assert hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest() == item['blob_sha']
        total += len(blob)
        assert total <= selection['download_cap_bytes']
        rgb = np.array(Image.open(io.BytesIO(blob)).convert('RGB'))
        h, w = rgb.shape[:2]
        calibration = read(RESEARCH / 'resources_v42/sources' / f'{item["model"]}-calibration.json')
        intrinsic = np.array(calibration['intrinsics_mtx'], dtype=float)
        rgb = cv2.undistort(rgb, intrinsic, np.array(calibration['dist_coeffs']))
        size = (round(w*640/max(w, h)), round(h*640/max(w, h)))
        intrinsic[0] *= size[0]/w
        intrinsic[1] *= size[1]/h
        path = destination / (item['id'] + '.png')
        Image.fromarray(cv2.resize(rgb, size)).save(path)
        with Image.open(path) as image:
            assert not image.getexif()
        rows.append(dict(item, image=path.relative_to(RESEARCH).as_posix(),
                         source=item['path'], scope='fresh16_v50', intrinsic=intrinsic.tolist(),
                         processed_sha256=sha(path), exif_removed=True))
        print('v50 public RGB', len(rows), '/', len(selection['fresh_cases']), flush=True)
    write(HERE / 'eval-acquisition.json', dict(
        rows=rows, original_bytes=total, model_freeze_sha256=frozen_hash,
        selection_sha256=sha(HERE / 'evaluation-selection.json'),
        answers_read=False, new_products=False, new_source=False))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-freeze', required=True)
    args = parser.parse_args()
    acquire(args.model_freeze)
