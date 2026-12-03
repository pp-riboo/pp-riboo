import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
import generic_data as data


class TrainBankTests(unittest.TestCase):
    def test_path_escape_rejected(self):
        for name in ['../secret', '/outside.png', 'C:/outside.png',
                     '000000/../../outside', '000000\\rgb\\1.png', 'a//b']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                data.safe_relative(name)

    def test_dev_and_unknown_images_rejected_before_open(self):
        bank = data.GenericTrainBank()
        with patch.object(data.Image, 'open', side_effect=AssertionError('must not read')):
            for name in ['000003/rgb/000001.png', '../outside.png']:
                with self.assertRaises(ValueError):
                    bank.load_image(name)

    def test_source_metadata_hash_is_enforced(self):
        with patch.object(data, 'sha', return_value='invalid'):
            with self.assertRaisesRegex(ValueError, 'metadata hash'):
                data.GenericTrainBank()

    def test_role_or_label_contamination_rejected(self):
        source = data.RESEARCH/'sources_v49'
        read = lambda name: [json.loads(line) for line in (source/name).read_text(encoding='utf-8').splitlines()]
        train, dev = read('ycbv-train.jsonl'), read('ycbv-dev.jsonl')
        for key, value in [('role', 'dev'), ('LEGO', True), ('assembly_error_label', 'missing')]:
            changed = copy.deepcopy(train)
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                data.validate_rows(changed, dev)

    def test_all_training_masks_match_real_pixels(self):
        bank = data.GenericTrainBank()
        self.assertEqual(len(bank.image_names), 12)
        self.assertEqual(len(bank.instances), 52)
        self.assertEqual({name.split('/')[0] for name in bank.image_names}, data.TRAIN_SCENES)
        for index in range(len(bank.instances)):
            rgb, mask, metadata = bank.load_cutout(index)
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(rgb.shape[:2], mask.shape)
            self.assertTrue(mask.any())
            self.assertFalse(metadata['LEGO'])
            self.assertIsNone(metadata['assembly_error_label'])
            self.assertEqual(metadata['role'], 'train')
            self.assertTrue(metadata['visible_mask_only'])


if __name__ == '__main__':
    unittest.main()
