"""CPU-only independent black-box audit of the new synthetic scene generator."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from generic_data import HERE, RESEARCH, sha

sys.dont_write_bytecode = True


def main():
    path = RESEARCH/'target_v50/scenes50.py'
    spec = importlib.util.spec_from_file_location('audited_scenes50', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Deliberately asymmetric shapes and unique colours make coordinate/mask
    # errors observable without any real scene or evaluation label.
    rgb = np.zeros((144, 192, 3), np.uint8); rgb[:] = [230, 20, 20]
    mask = np.zeros((144, 192), bool)
    mask[20:125, 30:90] = True; mask[85:125, 30:166] = True
    donor = np.zeros((160, 130, 3), np.uint8); donor[:] = [20, 220, 30]
    donor_mask = np.zeros((160, 130), bool)
    donor_mask[20:140, 25:100] = True
    background = np.full((480, 640, 3), 120, np.uint8)
    original = [x.copy() for x in [rgb, mask, donor, donor_mask, background]]
    result = []; source_sha = sha(path)
    for mode in ['relocated', 'occluded']:
        rows = []
        for seed in range(100):
            image, full, visible, info = module.scene(
                rgb, mask, donor, donor_mask, background, np.random.default_rng(seed), mode)
            assert image.dtype == np.uint8 and image.shape == (480, 640, 3)
            assert full.dtype == bool and visible.dtype == bool
            assert full.shape == visible.shape == (480, 640)
            assert full.any() and visible.any() and np.all(~visible | full)
            assert np.all(image[visible] == [230, 20, 20])
            assert np.all(image[full & ~visible] == [20, 220, 30])
            assert not ((image == [230, 20, 20]).all(2) & ~full).any()
            fraction = float(visible.sum()/full.sum())
            assert .65 <= fraction <= 1 and abs(fraction-info['visible_fraction']) < 1e-12
            for item, key in [(full, 'full_target_bbox'), (visible, 'visible_target_bbox')]:
                y, x = np.where(item)
                assert [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)] == info[key]
            assert info['assembly_error_labels'] is False and info['real_capture'] is False
            assert info['visible_mask_used_for_target_quality'] is False
            assert info['mirrored'] is False
            assert all(np.array_equal(before, after) for before, after in
                       zip(original, [rgb, mask, donor, donor_mask, background]))
            rows.append(dict(seed=seed, visible_fraction=fraction,
                             full_bbox=info['full_target_bbox'], skipped_donors=info['skipped_donors']))
        result.append(dict(mode=mode, count=len(rows), min_visible=min(r['visible_fraction'] for r in rows),
                           max_visible=max(r['visible_fraction'] for r in rows),
                           actual_occluded_count=sum(r['visible_fraction'] < 1 for r in rows),
                           fully_visible_count=sum(r['visible_fraction'] == 1 for r in rows),
                           unique_full_boxes=len({tuple(r['full_bbox']) for r in rows}),
                           rows=rows))
    assert sha(path) == source_sha
    output = dict(scene_source='target_v50/scenes50.py', scene_source_sha256=source_sha,
                  total_generated=200, synthetic_coloured_probe_only=True,
                  real_training_pixels_read=False, evaluation_pixels_read=False, gpu_executed=False,
                  input_arrays_unchanged=True, pixel_mask_consistency_passed=True,
                  visibility_floor_passed=True, source_code_unmodified=True,
                  full_mask_definition='2D source cutout transformed before synthetic occluders; not amodal 3D truth',
                  mode_is_requested_not_guaranteed_actual_occlusion=True, summary=result)
    (HERE/'scene-audit.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k != 'summary'}))
    print(json.dumps([{k:v for k,v in row.items() if k != 'rows'} for row in result]))


if __name__ == '__main__':
    main()
