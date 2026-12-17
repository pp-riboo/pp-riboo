import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from v3.geometry.parse_parts import parse_parts
from v3.geometry_preflight import check_library
from build_geometry_v3 import validate_parts

class GeometryTests(unittest.TestCase):
    def test_instance_paths_and_transforms(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.mpd'
            p.write_text('0 FILE Main.ldr\n1 4 20 0 0 1 0 0 0 1 0 0 0 1 Sub.ldr\n0 NOFILE\n0 FILE Sub.ldr\n1 16 0 10 0 1 0 0 0 1 0 0 0 1 A.dat\n0 NOFILE\n')
            parts=parse_parts(p)
            self.assertEqual(len(parts),1)
            self.assertEqual(parts[0]['instance_id'],'root/001/001')
            self.assertEqual(parts[0]['position'],[20,10,0])
            self.assertEqual(parts[0]['color'],'4')
            self.assertEqual(parts[0]['part_id'],'a.dat')
            self.assertEqual(len(validate_parts(parts,p)),1)

    def test_library_dependencies(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); l=root/'ldraw'; s=root/'shadow'
            for p in [l/'parts',l/'p',s/'parts']: p.mkdir(parents=True)
            (l/'LDConfig.ldr').write_text('0 test\n')
            (l/'parts/a.dat').write_text('1 16 0 0 0 1 0 0 0 1 0 0 0 1 b.dat\n')
            mpd=root/'test.mpd'; mpd.write_text('0 FILE test.ldr\n0 NOFILE\n')
            parts=[{'part_id':'a.dat'}]
            r=check_library(mpd,parts,l,s)
            self.assertEqual(r['status'],'FAIL')
            self.assertTrue(r['missing_geometry'])
            (l/'p/b.dat').write_text('3 16 0 0 0 1 0 0 0 1 0\n')
            r=check_library(mpd,parts,l,s)
            self.assertEqual(r['status'],'PASS')
            self.assertEqual(r['direct_shadow_hits'],0)
            (s/'parts/a.dat').write_text('0 test shadow\n')
            changed=check_library(mpd,parts,l,s)
            self.assertNotEqual(r['geometry_fingerprint'],changed['geometry_fingerprint'])
            self.assertEqual(changed['direct_shadow_hits'],1)

    def test_embedded_part_precedence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); l=root/'ldraw'; s=root/'shadow'
            for p in [l/'parts',l/'p',s/'parts']: p.mkdir(parents=True)
            (l/'LDConfig.ldr').write_text('0 test\n')
            (l/'parts/a.dat').write_text('1 16 0 0 0 1 0 0 0 1 0 0 0 1 missing.dat\n')
            mpd=root/'test.mpd'; mpd.write_text('0 FILE test.ldr\n0 NOFILE\n0 FILE a.dat\n3 16 0 0 0 1 0 0 0 1 0\n0 NOFILE\n')
            self.assertEqual(check_library(mpd,[{'part_id':'a.dat'}],l,s)['status'],'PASS')

if __name__=='__main__': unittest.main()
