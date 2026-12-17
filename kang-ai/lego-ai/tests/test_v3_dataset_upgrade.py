import sys, tempfile, unittest
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3.render_v31_common import *
from build_render_v31 import pair_rows, expected_paths, verify_sample

PROFILE={'resolution':512,'samples':32,'camera_contract':{'azimuth_deg':[0,360],'elevation_deg':[10,75],'roll_deg':[-10,10]}}
STAGE={'stage_id':'31066/rover/step_005','step':5,'product_id':'31066','assembly_id':'rover'}
def views(seed,n=8):return [{'view_id':STAGE['stage_id']+f'/view_{i:04d}','camera_id':f'cam_{i}','camera_seed':seed*100+i,'reference_environment_seed':seed*100+i+1000,'query_environment_seed':seed*100+i+2000} for i in range(n)]
CORNERS=np.array([[x,y,z] for x in (-.1,.1) for y in (-.025,.025) for z in (0,.03)])

class Tests(unittest.TestCase):
    def test_angles_and_framing(self):
        for seed in range(40):
            for c in (CORNERS,CORNERS*[.05,3,9],CORNERS*.05):
                vs=views(seed);fs=build_frames_v31(c,{**STAGE,'view_plans':vs},PROFILE,vs)
                self.assertEqual(Counter(f['angle_bin'] for f in fs),{'0-0':2,'2-10':2,'10-20':2,'20-30':2})
                for f in fs:
                    a,b=pose_angles(f['reference_camera'],f['camera']);self.assertLessEqual(max(a,b),30+1e-8);self.assertAlmostEqual(a,b,places=6)
                    lo,hi=map(float,f['angle_bin'].split('-'));self.assertGreaterEqual(a,lo-1e-7);self.assertLessEqual(a,hi+1e-7)
                    for cam in (f['camera'],f['reference_camera']):
                        uv,z=project(c,cam);self.assertTrue((z>0).all() and (uv>=512*.055-1e-6).all() and (uv<=511-512*.055+1e-6).all());r=np.asarray(cam['camera_to_world_blender'])[:3,:3];np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-9)
                        self.assertAlmostEqual(np.linalg.det(r),1);self.assertGreaterEqual(cam['elevation'],10-1e-6);self.assertLessEqual(cam['elevation'],75+1e-6)
                    self.assertEqual(f['camera']['intrinsic_matrix'],f['reference_camera']['intrinsic_matrix']);self.assertEqual(f['camera']['distance'],f['reference_camera']['distance'])
    def test_deterministic_and_prefix(self):
        vs=views(1);stage={**STAGE,'view_plans':vs};fn=lambda cam:{1:3,2:1};full=build_frames_v31(CORNERS,stage,PROFILE,vs,fn);self.assertEqual(full,build_frames_v31(CORNERS,stage,PROFILE,vs,fn));self.assertEqual(full[:2],build_frames_v31(CORNERS,stage,PROFILE,vs[:2],fn));self.assertEqual(full[0]['normal_view_selection']['visible_instance_count'],2)
    def test_selection(self):
        vs=views(1,1);answers=iter([{1:1},{1:4,2:4,3:4},{1:1}]);f=build_frames_v31(CORNERS,STAGE,PROFILE,vs,lambda _:next(answers))[0];self.assertEqual(f['normal_view_selection']['chosen'],1)
    def test_augmentation(self):
        f=build_frames_v31(CORNERS,STAGE,PROFILE,views(1,1))[0];a=f['reference_environment'];b=f['query_environment'];self.assertNotEqual(a,b);rgb=np.full((32,32,3),100,np.uint8);x=augment_rgb(rgb,b);np.testing.assert_array_equal(x,augment_rgb(rgb,b));self.assertFalse(np.array_equal(x,augment_rgb(rgb,a)));self.assertEqual(x.dtype,np.uint8);self.assertEqual(x.shape,rgb.shape)
    def test_quality(self):
        for kind,e,a,mae,want in [('missing',100,0,3,'usable_candidate'),('wrong_position',100,100,2,'usable_candidate'),('wrong_position',100,0,3,'partial_evidence'),('wrong_rotation',0,100,3,'partial_evidence'),('wrong_rotation',99,99,10,'review_visibility'),('missing',200,0,1.9,'review_visibility')]:
            q=quality_v31(kind,e,a,mae);self.assertEqual(q['quality_status'],want);self.assertEqual(q['four_class_eligible'],want=='usable_candidate')
        self.assertEqual(quality_v31('missing',100,0,3,768)['quality_status'],'review_visibility');self.assertEqual(quality_v31('missing',225,0,3,768)['quality_status'],'usable_candidate')
    def test_pair_uses_clean_rgb_and_angle(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);normal=out/'normal';err=out/'error';v=views(1,4)[1];frames=build_frames_v31(CORNERS,STAGE,PROFILE,views(1,4));f=frames[1];name=v['view_id'].rsplit('/',1)[-1];ref=normal/'reference'/name;nq=normal/'normal_query'/name;eq=err/'error_query'/name
            for d in (ref,nq,eq):d.mkdir(parents=True)
            write(normal/'frames.json',{'frames':[f]});label=out/'label.json';write(label,{'instance_id':'root/001','error_type':'wrong_position'})
            ns=np.zeros((32,32),np.uint16);ns[2:14,2:14]=1;es=np.zeros_like(ns);es[20:22,20:22]=1
            for d,seg in ((nq,ns),(eq,es)):
                Image.fromarray(seg).save(d/'instance_mask.png');Image.fromarray(np.repeat((seg*100).astype(np.uint8)[...,None],3,axis=-1)).save(d/'rgb_clean.png');Image.fromarray(np.zeros((32,32,3),np.uint8)).save(d/'rgb.png')
            write(eq/'annotation.json',{'target_mask_id':1});r=pair_rows(STAGE,[v],normal,[('wrong_position_001',label,err)],PROFILE,out)[0];self.assertEqual(r['quality_status'],'partial_evidence');self.assertAlmostEqual(r['pair_angle_deg'],f['pair_angle_deg']);self.assertEqual(r['local_mae'],100.)
            with Image.open(out/r['correction_mask_path']) as im:self.assertEqual(int((np.asarray(im)>0).sum()),148)
    def test_role_camera_validation(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t);vs=views(1,4);f=build_frames_v31(CORNERS,STAGE,PROFILE,vs)[1];n=512;seg=np.zeros((n,n),np.uint16);seg[2:14,2:14]=1;rgb=np.zeros((n,n,3),np.uint8);depth=np.full((n,n),np.nan,np.float32);depth[seg>0]=.2
            for name,arr in [('rgb.png',rgb),('rgb_clean.png',rgb),('instance_mask.png',seg),('object_mask.png',(seg>0).astype(np.uint8)*255)]:Image.fromarray(arr).save(path/name)
            np.save(path/'depth.npy',depth);ann={'stage_id':STAGE['stage_id'],'view_id':f['view_id'],'variant':'reference','resolution':[n,n],'camera':f['reference_camera'],'environment':f['reference_environment'],'source_error_label':None,'dataset_version':VERSION,'parts':[{'instance_id':'x','mask_id':1,'visible_pixels':144,'visible':True}],'object_bbox_xywh':[2,2,12,12],'depth':{'raycast_check':{'status':'PASS'}}};write(path/'annotation.json',ann);verify_sample(path,STAGE,'reference',f['view_id'],[{'instance_id':'x'}],None,f,PROFILE);ann['camera']=f['camera'];write(path/'annotation.json',ann)
            with self.assertRaises(RuntimeError):verify_sample(path,STAGE,'reference',f['view_id'],[{'instance_id':'x'}],None,f,PROFILE)
    def test_expected_paths(self):
        self.assertEqual(len(expected_paths(views(1,1),True)),13);self.assertEqual(len(expected_paths(views(1,1),False)),7)
if __name__=='__main__':unittest.main()
