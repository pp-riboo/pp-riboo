import sys,tempfile,unittest
from pathlib import Path
from PIL import Image
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/v3'))
from build_v32_review import check_camera,inside,sheet
from canonical_v32 import camera

class ReviewTest(unittest.TestCase):
    def test_camera(self):check_camera(camera([[-.01,-.01,-.01],[.01,.01,.01]],45,35))
    def test_bad_camera(self):
        c=camera([[-.01,-.01,-.01],[.01,.01,.01]],45,35);c['world_to_camera_opencv'][0][3]+=1
        with self.assertRaises(ValueError):check_camera(c)
    def test_path(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):inside(Path(d),'../escape')
    def test_sheet(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);Image.new('RGBA',(512,512),(100,120,140,200)).save(p/'rgb.png');Image.new('RGB',(256,256),(210,100,48)).save(p/'mask.png');sheet([dict(stage_id='test/one/step_001',candidate_id='az000_el15',status='PASS',covered=1,target_count=1,rgb='rgb.png',mask='mask.png')],p);self.assertTrue((p/'review_sheet.png').is_file())
if __name__=='__main__':unittest.main()
