import unittest
from runtime48 import *


class RuntimeContracts(unittest.TestCase):
    def test_none_class_for_empty_and_single_scene(self):
        zero = scene_probabilities(torch.empty(2, 0), torch.empty(2, 0, dtype=torch.bool))
        self.assertTrue(torch.equal(zero, torch.ones(2, 1)))
        one = scene_probabilities(torch.tensor([[2., 7.]]), torch.tensor([[True, False]]))
        self.assertGreater(float(one[0, 0]), float(one[0, -1]))
        self.assertEqual(float(one[0, 1]), 0.)

    def test_candidate_permutation_keeps_choices(self):
        model = ChoiceNet().eval()
        x = torch.randn(2, 4, FEATURE_DIM)
        order = torch.tensor([2, 0, 3, 1])
        with torch.inference_mode():
            before, _ = model(x)
            after, _ = model(x[:, order])
        self.assertTrue(torch.allclose(before[:, order], after, atol=1e-6))

    def test_native_descriptors_match_frozen_cnn_global(self):
        setup(4801)
        m = TargetRegions48(load_head=False)
        row = read(RESEARCH/'alignment_v24/source/real-records.json')[0]
        rgb = np.array(Image.open((RESEARCH/row['path']).resolve()).convert('RGB'))
        mask = np.array(Image.open((RESEARCH/row['mask']).resolve()).convert('L')) > 0
        image, cropped_mask = old.crop(rgb, mask)
        images = tensor(image)[None]
        masks = torch.from_numpy(cropped_mask)[None]
        for reference in [False, True]:
            with torch.inference_mode():
                expected = m.cnn(images.cuda().float(), 'reference' if reference else 'query')
                actual = m.describe(images, masks, reference)['global']
            self.assertTrue(torch.allclose(expected, actual, atol=1e-6))


if __name__ == '__main__':
    unittest.main()
