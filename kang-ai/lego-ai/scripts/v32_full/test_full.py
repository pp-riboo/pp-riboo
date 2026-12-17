import unittest, numpy as np
from unittest.mock import patch
from build_render_v32 import blenderproc_command, run_worker, BlenderWorkerFailure
import os, tempfile
from types import SimpleNamespace as S
from v3.full_safety import transform_delta, configure_optix, configure_metal
from v3.render_common import logical_matrix
from v3.render_v32_common import expand_views,build_frames_v32,verify_frames_v32,pose_angles
from v3.canonical_v32 import camera
from v3.plan_dataset import build_plan
from generate import EXPECTED
from v3.config import load_profile
from pathlib import Path

class FullTests(unittest.TestCase):
    def test_profile(self):
        p=load_profile(Path(__file__).with_name('profile.json'))
        self.assertEqual(p['stage_selection'],'all');self.assertEqual(len(p['pilot_targets']),9);self.assertEqual(sum(EXPECTED.values()),312)
        self.assertEqual(312*p['views_per_stage']*(2+sum(p['error_budget'].values())),9984)
    def test_plan(self):
        p=load_profile(Path(__file__).with_name('profile.json'))
        targets=[dict(uid=k,status='enabled',top_level_stages=n,source_sha256='a'*64,product_id=k.split('/')[0],assembly_id=k.split('/')[1],source_file='x.mpd',target='x.ldr',parts_added_by_stage=[1]*n) for k,n in EXPECTED.items()]
        plan=build_plan(targets,p);self.assertEqual(plan['summary']['max_error_states'],1872);self.assertEqual(plan['summary']['selected_stages'],312)
    def test_delta_position(self):
        old={'position':[10,20,30],'matrix':np.eye(3).tolist()};new=dict(old,position=[30,20,30]);d=transform_delta(old,new)
        np.testing.assert_allclose(d[:3,3],[.008,0,0]);np.testing.assert_allclose(d@logical_matrix(old),logical_matrix(new))
    def test_delta_rotation_compound(self):
        old={'position':[10,20,30],'matrix':np.eye(3).tolist()};new={'position':[10,20,40],'matrix':[[0,0,1],[0,1,0],[-1,0,0]]};d=transform_delta(old,new)
        comp=np.eye(4);comp[:3,3]=[.002,.001,-.001];np.testing.assert_allclose(d@logical_matrix(old)@comp,logical_matrix(new)@comp,atol=1e-10)
    def test_frames(self):
        corners=np.array([[x,y,z] for x in (-.04,.04) for y in (-.02,.02) for z in (0,.03)])
        for el in (15,35,55,75):
            stage={'stage_id':'31048/lakeside_lodge/step_001','canonical':{'camera':camera(corners,225,el)},'view_plans':[{'camera_seed':42+i,'reference_environment_seed':123+i,'query_environment_seed':234+i} for i in range(4)]}
            v=expand_views(stage,4);self.assertEqual(len(v),4)
            frames=build_frames_v32(corners,stage,{'resolution':512,'samples':32},v);verify_frames_v32(frames,v,stage)
            for f,want in zip(frames,[5,1.25,2.5,3.75]):
                a,r=pose_angles(f['reference_camera'],f['camera']);self.assertAlmostEqual(a,want,places=5);self.assertAlmostEqual(r,want,places=5)
    def gpu(self,extra=False):
        dev=[S(type='CUDA',id='CUDA_NVIDIA_0000:02:00',use=True,name='GPU'),S(type='CPU',id='CPU',use=True,name='CPU'),S(type='OPTIX',id='CUDA_NVIDIA_0000:02:00_OptiX',use=False,name='GPU')]
        if extra:dev.append(S(type='OPTIX',id='CUDA_NVIDIA_0000:01:00_OptiX',use=False,name='other'))
        prefs=S(devices=dev,refresh_devices=lambda:None,compute_device_type='CUDA');scene=S(render=S(engine='CYCLES'),cycles=S(device='CPU'));bpy=S(context=S(preferences=S(addons={'cycles':S(preferences=prefs)}),scene=scene));return bpy,dev
    def test_gpu_isolation(self):
        bpy,dev=self.gpu();configure_optix(bpy,'02:00');self.assertEqual([d.use for d in dev],[False,False,True]);configure_optix(bpy,'02:00',check_only=True)
    def test_gpu_reject_extra(self):
        bpy,dev=self.gpu(True)
        with self.assertRaises(RuntimeError):configure_optix(bpy,'02:00')

    def test_mac_cli_path(self):
        with patch.dict(os.environ, {'LEGO_FULL_BACKEND':'METAL','LEGO_FULL_INSTALL_ROOT':'/home/test/blender','LEGO_FULL_TEMP':'/tmp/test'}, clear=True):
            self.assertEqual(blenderproc_command('blenderproc','probe.py'), ['blenderproc','run','--blender-install-path','/home/test/blender','--temp-dir','/tmp/test','probe.py'])
    def test_linux_cli_path(self):
        with patch.dict(os.environ, {'LEGO_FULL_BACKEND':'OPTIX','LEGO_FULL_BLENDER_DIR':'/home/test/blender/blender-4.2.1-linux-x64'}, clear=True):
            self.assertEqual(blenderproc_command('blenderproc','worker.py','--job','job.json')[2:4], ['--custom-blender-path','/home/test/blender/blender-4.2.1-linux-x64'])
    def test_worker_failure_propagates(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'LEGO_FULL_BACKEND':'METAL','LEGO_FULL_INSTALL_ROOT':'/home/test/blender'}, clear=True), patch('build_render_v32.subprocess.Popen') as popen:
            popen.return_value.stdout=['fake failure\n'];popen.return_value.wait.return_value=1
            with self.assertRaises(BlenderWorkerFailure):run_worker('blenderproc','job.json',Path(tmp)/'test.log')
    def test_metal(self):
        bpy,dev=self.gpu();dev[:]=[S(type='METAL',id='APPLE_M3',use=False),S(type='CPU',id='CPU',use=True)]
        configure_metal(bpy,'APPLE_M3');self.assertEqual([d.use for d in dev],[True,False]);configure_metal(bpy,'APPLE_M3',True)
        with self.assertRaises(RuntimeError):configure_metal(bpy,'OTHER')
    def test_metal_reject_extra(self):
        bpy,dev=self.gpu();dev[:]=[S(type='METAL',id='APPLE_M3',use=False),S(type='METAL',id='OTHER',use=False)]
        with self.assertRaises(RuntimeError):configure_metal(bpy,'APPLE_M3')

if __name__=='__main__':unittest.main()
