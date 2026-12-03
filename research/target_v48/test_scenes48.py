import unittest
import numpy as np

from scenes48 import make_scene, background_crop, _intersects


class SceneGeometryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((480, 640, 3), 170, dtype=np.uint8)
        self.mask = np.zeros((480, 640), dtype=bool)
        self.mask[180:290, 260:380] = True
        self.image[self.mask] = (20, 210, 70)
        self.donor = np.zeros((80, 120, 3), dtype=np.uint8)
        self.donor[:, :60] = (230, 30, 20)
        self.donor[:, 60:] = (10, 40, 240)
        self.donor_mask = np.ones((80, 120), dtype=bool)

    def test_preserves_target_guard_inputs_and_unoccupied_pixels(self):
        before = [a.copy() for a in (self.image, self.mask, self.donor, self.donor_mask)]
        scene, mask, meta = make_scene(self.image, self.mask, self.donor, self.donor_mask,
                                      np.random.default_rng(48))
        self.assertTrue(np.array_equal(mask, self.mask))
        self.assertEqual(meta['placed_donor_count'], 1)
        self.assertGreaterEqual(meta['placed_marker_count'], 1)
        x0, y0, x1, y1 = meta['protected_bbox']
        self.assertTrue(np.array_equal(scene[y0:y1, x0:x1], self.image[y0:y1, x0:x1]))
        allowed = np.zeros(self.mask.shape, dtype=bool)
        boxes = [meta['protected_bbox']]
        for placement in meta['placements']:
            box = placement['bbox']
            self.assertFalse(any(_intersects(box, other) for other in boxes))
            boxes.append(box)
            x0, y0, x1, y1 = box
            allowed[y0:y1, x0:x1] = True
        self.assertTrue(np.array_equal(scene[~allowed], self.image[~allowed]))
        for old, current in zip(before, (self.image, self.mask, self.donor, self.donor_mask)):
            self.assertTrue(np.array_equal(old, current))

    def test_donor_keeps_ratio_and_left_right_orientation(self):
        scene, _, meta = make_scene(self.image, self.mask, self.donor, self.donor_mask,
                                   np.random.default_rng(4802))
        donor = next(p for p in meta['placements'] if p['kind'] == 'real_donor_cutout')
        width, height = donor['output_size']
        self.assertLessEqual(max(width, height), 140)
        self.assertGreaterEqual(max(width, height), 60)
        self.assertLessEqual(abs(width - height * 120 / 80), 1.)
        x0, y0, x1, y1 = donor['bbox']
        self.assertGreater(scene[(y0+y1)//2, x0, 0], scene[(y0+y1)//2, x0, 2])
        self.assertLess(scene[(y0+y1)//2, x1-1, 0], scene[(y0+y1)//2, x1-1, 2])
        self.assertFalse(donor['mirrored'])

    def test_full_target_skips_all_additions(self):
        image = self.image[:40, :50].copy()
        mask = np.ones(image.shape[:2], dtype=bool)
        scene, returned_mask, meta = make_scene(image, mask, self.donor, self.donor_mask,
                                                np.random.default_rng(4803))
        self.assertTrue(np.array_equal(scene, image))
        self.assertTrue(np.array_equal(returned_mask, mask))
        self.assertEqual(meta['placements'], [])
        self.assertEqual(len(meta['skipped']), 1 + meta['requested_marker_count'])
        self.assertIsNone(background_crop(image, mask, np.random.default_rng(4803)))

    def test_background_strip_contains_no_target_and_has_native_ratio(self):
        crop, meta = background_crop(self.image, self.mask, np.random.default_rng(4804))
        x0, y0, x1, y1 = meta['source_bbox']
        self.assertFalse(self.mask[y0:y1, x0:x1].any())
        self.assertTrue(np.array_equal(crop, self.image[y0:y1, x0:x1]))
        large = np.repeat(np.repeat(self.image, 3, axis=0), 3, axis=1)
        large_mask = np.repeat(np.repeat(self.mask, 3, axis=0), 3, axis=1)
        crop, meta = background_crop(large, large_mask, np.random.default_rng(4805))
        self.assertLessEqual(max(crop.shape[:2]), 640)
        width, height = meta['source_size']
        self.assertLessEqual(abs(crop.shape[1] - crop.shape[0] * width / height),
                             max(1., width / height))

    def test_empty_donor_is_reported_and_rng_reproduces_scene(self):
        args = (self.image, self.mask, self.donor, np.zeros_like(self.donor_mask))
        first = make_scene(*args, np.random.default_rng(4806))
        second = make_scene(*args, np.random.default_rng(4806))
        self.assertTrue(np.array_equal(first[0], second[0]))
        self.assertEqual(first[2], second[2])
        self.assertEqual(first[2]['skipped'][0]['reason'], 'empty_donor_mask')


if __name__ == '__main__':
    unittest.main()
