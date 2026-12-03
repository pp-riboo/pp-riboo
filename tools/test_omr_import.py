import tempfile
import unittest
from pathlib import Path
from omr_import import Importer


class ImportTests(unittest.TestCase):
    def test_instance_identity_transform_inheritance_and_steps(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root=Path(folder); model=root/'test.mpd'
            model.write_text('0 FILE main.ldr\n1 4 20 -24 0 1 0 0 0 1 0 0 0 1 part.dat\n0 STEP\n1 1 0 0 0 1 0 0 0 1 0 0 0 1 part.dat\n0 FILE part.dat\n3 16 0 0 0 20 0 0 0 20 0\n')
            data=Importer(model,root).convert('test-only')
            a,b=data['parts']; self.assertNotEqual(a['id'],b['id'])
            self.assertEqual(a['step_path'],[1]); self.assertEqual(b['step_path'],[2])
            self.assertAlmostEqual(a['vertices'][0],.008)
            self.assertAlmostEqual(a['vertices'][1],.0096)
            self.assertEqual(a['colors'],['4','4'])
            self.assertFalse(data['instruction_mapping_reviewed'])

    def test_missing_and_unsafe_and_cycle_rejected(self):
        for ref,section in [('missing.dat',''),('../escape.dat',''),('main.ldr','')]:
            with self.subTest(ref=ref), tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
                root=Path(folder); model=root/'test.mpd'
                model.write_text('0 FILE main.ldr\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 '+ref+'\n'+section)
                with self.assertRaises(ValueError): Importer(model,root).convert('test-only')


if __name__=='__main__': unittest.main()
