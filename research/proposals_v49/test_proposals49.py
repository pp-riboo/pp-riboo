"""CPU-only proposal contracts. SAM inference and checkpoint loading are not run."""
import unittest
import copy

import numpy as np

from proposals49 import ProposalGenerator, bbox, box_iou, pixel_sha256, FRAME_AREA


def rectangle(left, top, right, bottom):
    mask = np.zeros((256, 256), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def proposal(mask):
    return dict(mask=mask, box=bbox(mask), mean_probability=.9)


class ProposalContracts(unittest.TestCase):
    def setUp(self):
        self.native = np.zeros((300, 600, 3), dtype=np.uint8)

    def test_baseline_preserved_without_mutating_inputs(self):
        mask = rectangle(20, 50, 45, 90)
        base = [proposal(mask)]
        original = copy.deepcopy(base)
        probability = mask.astype('float32')*.9
        output = ProposalGenerator(False).generate(self.native, probability, base)
        self.assertEqual(output[0]['box'], original[0]['box'])
        self.assertTrue(np.array_equal(output[0]['mask'], original[0]['mask']))
        output[0]['mask'][50, 20] = False
        self.assertTrue(np.array_equal(base[0]['mask'], original[0]['mask']))
        self.assertEqual(base[0]['box'], original[0]['box'])
        self.assertNotIn('source', base[0])

    def test_nearby_pair_and_triple_unions_retain_separate_masks(self):
        masks = [rectangle(40, 80, 60, 120), rectangle(63, 80, 83, 120),
                 rectangle(86, 80, 106, 120)]
        probability = np.logical_or.reduce(masks).astype('float32')*.9
        output = ProposalGenerator(False).generate(self.native, probability, [proposal(m) for m in masks])
        unions = [r for r in output if r['source'] == 'component_union']
        self.assertTrue(any(r['component_count'] == 2 for r in unions))
        self.assertTrue(any(r['component_count'] == 3 for r in unions))
        self.assertTrue(any(np.array_equal(r['mask'], np.logical_or.reduce(masks)) for r in unions))
        self.assertTrue(all(not r['precise_cad_mask'] for r in unions))

    def test_distant_components_are_not_combined(self):
        masks = [rectangle(10, 10, 30, 30), rectangle(200, 200, 220, 220)]
        probability = np.logical_or.reduce(masks).astype('float32')*.9
        rows = ProposalGenerator(False).generate(self.native, probability, [proposal(m) for m in masks])
        self.assertFalse(any(r['source'] == 'component_union' for r in rows))

    def test_empty_and_large_maps_do_not_produce_full_frame_fallback(self):
        for probability in [np.zeros((256, 256), 'float32'), np.ones((256, 256), 'float32')]:
            rows = ProposalGenerator(False).generate(self.native, probability, [])
            self.assertEqual(rows, [])

    def test_bbox_context_is_rectangular_and_native_aspect_coordinates_stay_canonical(self):
        mask = rectangle(64, 80, 100, 120)
        output = ProposalGenerator(False).generate(self.native, mask.astype('float32')*.9, [proposal(mask)])
        row = next(r for r in output if r['source'] == 'bbox_context')
        left, top, right, bottom = map(int, row['box'])
        self.assertTrue(np.array_equal(row['mask'], rectangle(left, top, right, bottom)))
        self.assertTrue(np.all(row['mask'][mask]))
        # Canonical x=64 is native x=150 for the 600px image, not an unscaled pixel coordinate.
        self.assertEqual(64*600/256, 150)
        self.assertLessEqual(right, 256)
        self.assertLessEqual(bottom, 256)

    def test_budget_bbox_dedup_and_determinism_with_fake_sam(self):
        masks = [rectangle(8+x*38, 8+y*38, 28+x*38, 28+y*38)
                 for y in range(5) for x in range(5)]
        base = [proposal(m) for m in masks[:20]]
        probability = np.logical_or.reduce(masks).astype('float32')*.9
        fake = [dict(mask=m, predicted_iou=.95, stability_score=.98) for m in masks]
        # Lazy inference is replaced with known masks; no GPU or model import occurs.
        generator = ProposalGenerator(True)
        generator._sam_masks = lambda native: fake
        first = generator.generate(self.native, probability, base, cache_key='ignored')
        second = generator.generate(self.native, probability, base, cache_key='another-ignored-key')
        self.assertLessEqual(len(first)-len(base), 40)
        self.assertEqual([r['box'] for r in first], [r['box'] for r in second])
        for i in range(len(base), len(first)):
            self.assertFalse(any(box_iou(first[i]['box'], r['box']) > .98 for r in first[:i]))
            box = first[i]['box']
            self.assertLessEqual((box[2]-box[0])*(box[3]-box[1]), .65*FRAME_AREA)
        self.assertLessEqual(generator.last_stats['added_by_kind']['sam'], 16)
        self.assertLessEqual(generator.last_stats['added_by_kind']['multithreshold'], 8)
        self.assertLessEqual(generator.last_stats['added_by_kind']['union'], 10)
        self.assertLessEqual(generator.last_stats['added_by_kind']['bbox_context'], 6)

    def test_bad_inputs_fail_without_sam(self):
        generator = ProposalGenerator(False)
        with self.assertRaises(ValueError):
            generator.generate(self.native, np.zeros((128, 256)), [])
        with self.assertRaises(ValueError):
            generator.generate(self.native, np.full((256, 256), np.nan), [])
        with self.assertRaises(ValueError):
            generator.generate(self.native, np.zeros((256, 256)),
                               [proposal(rectangle(1, 1, 2, 2)) for _ in range(21)])

    def test_cache_identity_uses_pixels_and_shape(self):
        a = np.zeros((4, 8, 3), dtype=np.uint8)
        b = a.copy()
        b[0, 0, 0] = 1
        self.assertNotEqual(pixel_sha256(a), pixel_sha256(b))
        self.assertNotEqual(pixel_sha256(a), pixel_sha256(a.reshape(8, 4, 3)))
        self.assertEqual(pixel_sha256(a), pixel_sha256(a.copy()))


if __name__ == '__main__':
    unittest.main()
