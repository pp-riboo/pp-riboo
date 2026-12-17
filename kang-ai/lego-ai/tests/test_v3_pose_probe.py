import unittest, sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3.pose_probe import perturb_frame, FLIP

class ProbeTest(unittest.TestCase):
    def test_angles(self):
        m=np.eye(4);m[:3,3]=[0,0,2];w=np.linalg.inv(m)
        f={'view_id':'p/s/view_0000','camera':{'camera_to_world_blender':m.tolist(),'world_to_camera_blender':w.tolist(),'world_to_camera_opencv':(FLIP@w).tolist(),'location':[0,0,2],'target':[0,0,0],'intrinsic_matrix':np.eye(3).tolist()},'reference_environment':{'seed':1},'query_environment':{'seed':2}}
        for deg in (2,5,10,15):
            for direction in (0,90,180,270,47):
                q=perturb_frame(f,deg,direction);c=q['camera'];v=np.asarray(c['location']);M=np.asarray(c['camera_to_world_blender']);W=np.asarray(c['world_to_camera_opencv']);self.assertAlmostEqual(math.degrees(math.acos(v[2]/np.linalg.norm(v))),deg,places=9);self.assertAlmostEqual(np.linalg.norm(v),2);np.testing.assert_allclose(M[:3,:3].T@M[:3,:3],np.eye(3),atol=1e-12);np.testing.assert_allclose(W@M,FLIP,atol=1e-12);np.testing.assert_allclose(M[:3,2],v/2,atol=1e-12);self.assertEqual(c['intrinsic_matrix'],f['camera']['intrinsic_matrix']);self.assertEqual(q['reference_environment'],f['reference_environment']);self.assertEqual(q['query_environment'],f['query_environment'])
        self.assertEqual(f['camera']['location'],[0,0,2]);self.assertEqual(f['view_id'],'p/s/view_0000')
if __name__=='__main__':unittest.main()
