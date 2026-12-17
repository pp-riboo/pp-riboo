import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/v3'))
from canonical_v32 import camera,metrics,shortlist,select_views

class TestViews(unittest.TestCase):
    def test_camera(self):
        corners=np.array([[x,y,z] for x in [-.2,.2] for y in [-.1,.1] for z in [0,.3]])
        for az in range(0,360,15):
            for el in [15,35,55,75]:
                c=camera(corners,az,el);w=np.array(c['world_to_camera_opencv']);k=np.array(c['intrinsic_matrix']);pts=np.c_[corners,np.ones(8)]@w.T;uv=pts[:,:3]@k.T;uv=uv[:,:2]/uv[:,2:];self.assertTrue((pts[:,2]>0).all());self.assertTrue((uv>=512*.055).all());self.assertTrue((uv<=511-512*.055).all());self.assertAlmostEqual(np.linalg.det(np.array(c['camera_to_world_blender'])[:3,:3]),1)
    def test_scale(self):
        self.assertEqual(metrics({'a':25},['a'],256)['covered'],['a']);self.assertEqual(metrics({'a':24},['a'],256)['covered'],[])
    def test_coverage(self):
        a={'candidate_id':'a','covered':['a'],'score':.8};b={'candidate_id':'b','covered':['b'],'score':.7};self.assertEqual(select_views([a,b],['a','b']),([a,b],[]))
    def test_uncovered(self):
        a={'candidate_id':'a','covered':['a'],'score':.8};self.assertEqual(select_views([a],['a','b']),([a],['b']))
    def test_full_first(self):
        a={'candidate_id':'a','covered':['a'],'score':.99};b={'candidate_id':'b','covered':['a','b'],'score':.8};self.assertEqual(select_views([a,b],['a','b']),([b],[]))
    def test_shortlist_rare(self):
        a={'candidate_id':'a','score':.9,'estimated_visible_pixels_512':{'a':500,'b':0}};b={'candidate_id':'b','score':.1,'estimated_visible_pixels_512':{'a':0,'b':100}};self.assertEqual(len(shortlist([a,b],['a','b'],1)),2)
    def test_no_hits(self):
        r=metrics({},['a'],96);self.assertEqual(r['score'],0);self.assertEqual(r['covered'],[])

if __name__=='__main__':unittest.main()
