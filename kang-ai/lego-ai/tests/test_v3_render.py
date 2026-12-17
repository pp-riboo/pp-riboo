import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3.render_common import *
from build_render_v3 import expected_paths, verify_sample, pair_rows

PROFILE={'resolution':512,'samples':32,'camera_contract':{'azimuth_deg':[0,360],'elevation_deg':[10,75],'roll_deg':[-10,10]}}
STAGE={'stage_id':'31066/rover/step_005','step':5,'product_id':'31066','assembly_id':'rover'}
VIEW={'view_id':STAGE['stage_id']+'/view_0000','camera_id':'test_camera','camera_seed':42,'reference_environment_seed':10,'query_environment_seed':11}
CORNERS=np.array([[x,y,z] for x in (-.1,.1) for y in (-.025,.025) for z in (0,.03)])
PARTS=[{'instance_id':'root/001','part_id':'3001.dat','color':'4','position':[0,0,0],'matrix':[[1,0,0],[0,1,0],[0,0,1]]}]

class Tests(unittest.TestCase):
    def test_camera_framing(self):
        for seed in range(100):
            camera,*_=camera_plan(CORNERS,{**VIEW,'camera_seed':seed},PROFILE)
            uv,z=project(CORNERS,camera);self.assertTrue((z>0).all());self.assertTrue((uv>=512*.07).all());self.assertTrue((uv<=511-512*.07).all())
            R=np.asarray(camera['camera_to_world_blender'])[:3,:3];np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-10);self.assertAlmostEqual(np.linalg.det(R),1.)
    def test_reprojection(self):
        camera,*_=camera_plan(CORNERS,VIEW,PROFILE);uv,z=project(CORNERS,camera);k=np.asarray(camera['intrinsic_matrix']);w=np.asarray(camera['world_to_camera_opencv']);xyz=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(k).T*z[:,None];world=np.c_[xyz,np.ones(len(uv))]@np.linalg.inv(w).T;np.testing.assert_allclose(world[:,:3],CORNERS,atol=1e-10)
    def test_environment_independent(self):
        a=build_frames(CORNERS,STAGE,PROFILE,[VIEW]);b=build_frames(CORNERS,STAGE,PROFILE,[VIEW]);self.assertEqual(a,b);self.assertNotEqual(a[0]['reference_environment'],a[0]['query_environment'])
    def test_mask_validation(self):
        rgb=np.zeros((4,4,3),np.uint8);seg=np.zeros((4,4),np.uint16);seg[1:3,1:3]=1;depth=np.full((4,4),np.nan,np.float32);depth[seg>0]=.2;self.assertEqual(validate_arrays(rgb,seg,depth,[1],4).sum(),4)
        bad=seg.copy();bad[0,0]=2
        with self.assertRaises(RuntimeError):validate_arrays(rgb,bad,depth,[1],4)
        depth[1,1]=np.nan
        with self.assertRaises(RuntimeError):validate_arrays(rgb,seg,depth,[1],4)
    def test_expected_files(self):
        self.assertEqual(len(expected_paths([VIEW],True)),11);self.assertEqual(len(expected_paths([VIEW],False)),6)
    def test_logical_matrix(self):
        p={**PARTS[0],'position':[10,20,30]};m=logical_matrix(p);np.testing.assert_allclose(m[:3,3],[.004,.012,-.008]);np.testing.assert_allclose(m[:3,:3],C)
    def test_pair_masks(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);normal=out/'normal';err=out/'error';ref=normal/'reference/view_0000';nq=normal/'normal_query/view_0000';eq=err/'error_query/view_0000'
            for d in (ref,nq,eq):d.mkdir(parents=True)
            frames=build_frames(CORNERS,STAGE,PROFILE,[VIEW]);write(normal/'frames.json',{'frames':frames});label=out/'label.json';write(label,{'instance_id':'root/001','error_type':'wrong_position'})
            ns=np.zeros((32,32),np.uint16);ns[2:14,2:14]=1;es=np.zeros_like(ns);es[15:27,15:27]=1
            for d,seg in ((nq,ns),(eq,es)):
                Image.fromarray(seg).save(d/'instance_mask.png');Image.fromarray(np.repeat((seg*100).astype(np.uint8)[...,None],3,axis=-1)).save(d/'rgb.png')
            write(eq/'annotation.json',{'target_mask_id':1});rows=pair_rows(STAGE,[VIEW],normal,[('wrong_position_001',label,err)],PROFILE,out);self.assertEqual(len(rows),1);self.assertEqual(rows[0]['expected_pixels'],144);self.assertEqual(rows[0]['actual_pixels'],144);self.assertEqual(rows[0]['quality_status'],'usable_candidate')
            with Image.open(out/rows[0]['correction_mask_path']) as im:self.assertEqual(int((np.asarray(im)>0).sum()),288)
if __name__=='__main__':unittest.main()
