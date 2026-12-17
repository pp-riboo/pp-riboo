import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3.render_v32_common import *
from v3.canonical_v32 import camera
from build_render_v32 import expected_paths
PROFILE={'resolution':512,'samples':32}
CORNERS=np.array([[x,y,z] for x in (-.1,.1) for y in (-.025,.025) for z in (0,.03)])

def fixture(az=270,el=75):
    uid='31066/rover/step_005';v=[dict(view_id=f'{uid}/view_{i:04d}',camera_id=f'{uid}/view_{i:04d}/camera',camera_seed=10+i,reference_environment_seed=100+i,query_environment_seed=200+i) for i in range(4)]
    return dict(stage_id=uid,view_plans=v,canonical={'camera':camera(CORNERS,az,el)})

class TestRender32(unittest.TestCase):
    def test_angle_and_framing(self):
        for az in (0,135,225,270,345):
            for el in (15,35,55,75):
                s=fixture(az,el);vs=expand_views(s,4);fs=build_frames_v32(CORNERS,s,PROFILE,vs);verify_frames_v32(fs,vs,s)
                for f in fs:
                    for cam in (f['camera'],f['reference_camera']):
                        uv,z=project(CORNERS,cam);self.assertTrue((z>0).all() and (uv>=512*.055-1e-6).all() and (uv<=511-512*.055+1e-6).all())
                    self.assertAlmostEqual(f['pair_angle_deg'],f['condition_deg']*FRACTIONS[f['matched_view_index']],places=6)
    def test_same_nuisance_variables(self):
        s=fixture();vs=expand_views(s,4);fs=build_frames_v32(CORNERS,s,PROFILE,vs)
        for i in range(4):
            g=fs[i*4:i*4+4];self.assertNotEqual(g[0]['query_environment'],g[0]['reference_environment'])
            for f in g:
                self.assertEqual(f['query_environment'],g[0]['query_environment']);self.assertEqual(f['reference_environment'],g[0]['reference_environment']);self.assertEqual(f['camera']['distance'],g[0]['camera']['distance']);self.assertEqual(f['reference_camera']['camera_to_world_blender'],g[0]['reference_camera']['camera_to_world_blender'])
    def test_smoke_is_boundary_and_prefix(self):
        s=fixture();vs=expand_views(s,4);fs=build_frames_v32(CORNERS,s,PROFILE,vs);small=build_frames_v32(CORNERS,s,PROFILE,expand_views(s,1));self.assertEqual(small,fs[:4]);self.assertAlmostEqual(small[-1]['relative_rotation_deg'],30.);self.assertEqual(fs,build_frames_v32(CORNERS,s,PROFILE,vs))
    def test_tampered_nuisance(self):
        s=fixture();vs=expand_views(s,1);fs=build_frames_v32(CORNERS,s,PROFILE,vs);fs[2]['query_environment']=copy.deepcopy(fs[2]['query_environment']);fs[2]['query_environment']['seed']+=1
        with self.assertRaises(RuntimeError):verify_frames_v32(fs,vs,s)
    def test_tampered_angle(self):
        s=fixture();vs=expand_views(s,1);fs=build_frames_v32(CORNERS,s,PROFILE,vs);fs[1]['camera']=fs[0]['camera']
        with self.assertRaises(RuntimeError):verify_frames_v32(fs,vs,s)
    def test_matched_selection(self):
        s=fixture();rows=[]
        for v in expand_views(s,2):
            for state in ('missing_001','wrong_position_001'):
                rows.append(dict(stage_id=s['stage_id'],view_id=v['view_id'],pair_id=v['view_id']+'/'+state,four_class_eligible=not(state=='wrong_position_001' and v['condition_deg']==30)))
        full,g=matched_pairs(rows);self.assertEqual(len(g),4);self.assertEqual(len(full),2);self.assertTrue(all(k.endswith('missing_001') for k in full))
        with self.assertRaises(RuntimeError):matched_pairs(rows[:-1])
        with self.assertRaises(RuntimeError):matched_pairs(rows+[rows[0]])
    def test_output_paths(self):
        v=expand_views(fixture(),1);self.assertEqual(len(expected_paths(v,True)),49);self.assertEqual(len(expected_paths(v,False)),28)
    def test_incomplete_group(self):
        s=fixture();v=expand_views(s,1)
        with self.assertRaises(RuntimeError):build_frames_v32(CORNERS,s,PROFILE,v[:-1])
    def test_canonical_digest(self):
        # Synthetic eight-stage contract; the actual uploaded manifest is separately integration-tested.
        views=[];stages=[]
        for i in range(9):
            uid=f'31066/rover/step_{i+1:03d}';s=dict(stage_id=uid,product_id='31066',assembly_id='rover',step=i+1,source_sha256='a'*64);stages.append(s)
            ids=[f'root/{j}' for j in range(5 if i<3 else 6)]
            views.append(dict(s,camera=camera(CORNERS,270,75),target_instance_ids=ids,covered_instance_ids=ids,uncovered_instance_ids=[]))
        p=dict(plan_sha256='b'*64,profile={'profile_id':'pilot_v3'},stages=stages)
        c=dict(status='PASS',schema_version=1,plan_sha256=p['plan_sha256'],profile_id='pilot_v3',approved_views=views[:8],deferred_views=views[8:],approved_stage_count=8,approved_view_count=8,approved_target_count=45,deferred_stage_count=1,experiment_contract=dict(relative_full_rotation_max_deg=list(CAPS),relative_optical_axis_max_deg=list(CAPS),same_stage_and_error_states_across_conditions=True,independent_reference_query_environment=True,same_normal_error_query_camera_environment=True,no_query_ground_truth_as_model_input=True));c['canonical_sha256']=digest(c)
        self.assertEqual(len(validate_canonical(c,p)),8);c['approved_views'][0]['camera']['distance']+=1
        with self.assertRaises(RuntimeError):validate_canonical(c,p)
if __name__=='__main__':unittest.main()
