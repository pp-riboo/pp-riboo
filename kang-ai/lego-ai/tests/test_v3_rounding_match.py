import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS/'v3/geometry'))
from compound_parts import resolve_groups, rounding_compatible
spec=importlib.util.spec_from_file_location('rounding_runner',SCRIPTS/'build_geometry_v3.py')
runner=importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
# Actual rounded source matrices for the two failed instances, not Blender measurements.
SHUTTLE=np.array([[.8,-.462,-.383],[-.5,-.866,0],[-.331,.191,-.924]])
SPACE_BASE=np.array([[-.966,0,-.259],[-.129,-.866,.483],[-.224,.5,.837]])

def orthogonal(a):
    u,_,v=np.linalg.svd(a); return u@v

class RoundingTests(unittest.TestCase):
    def test_rounded_source_matrices(self):
        for a in (SHUTTLE,SPACE_BASE):
            b=orthogonal(a)
            self.assertGreater(np.max(np.abs(a-b)),1e-4)
            self.assertTrue(rounding_compatible(a,b))
    def test_large_rotation_rejected(self):
        self.assertFalse(rounding_compatible(SHUTTLE,np.eye(3)))
    def test_mirror_rejected(self):
        b=orthogonal(SHUTTLE); b[:,0]*=-1
        self.assertFalse(rounding_compatible(SHUTTLE,b))
    def test_exact_source_not_relaxed(self):
        a=np.eye(3); t=.0005; b=np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1]])
        self.assertFalse(rounding_compatible(a,b))
    def test_scale_nonfinite_rejected(self):
        self.assertFalse(rounding_compatible(SHUTTLE,1.02*orthogonal(SHUTTLE)))
        b=SHUTTLE.copy(); b[0,0]=np.nan
        self.assertFalse(rounding_compatible(SHUTTLE,b))
    def test_strict_reserved_before_fallback(self):
        a={'instance_id':'a','part_id':'p.dat'}; b={'instance_id':'b','part_id':'p.dat'}
        def expand(p): raise AssertionError('Should not expand a simple DAT')
        g=resolve_groups([a,b],['exact','rounded'],lambda p:[0] if p is b else [],expand,
                         fallback=lambda p:[0,1] if p is a else [])
        self.assertEqual(g['a'][0][1],'rounded'); self.assertEqual(g['b'][0][1],'exact')
    def test_shared_rounded_match_rejected(self):
        parts=[{'instance_id':k,'part_id':'p.dat'} for k in ('a','b')]
        with self.assertRaisesRegex(ValueError,'Shared rounded match'):
            resolve_groups(parts,['x','y'],lambda p:[],lambda p:[],fallback=lambda p:[0])
    def test_ambiguous_rounded_match_rejected(self):
        with self.assertRaisesRegex(ValueError,'Ambiguous rounded match'):
            resolve_groups([{'instance_id':'a','part_id':'p.dat'}],['x','y'],lambda p:[],lambda p:[],fallback=lambda p:[0,1])
    def test_unmatched_mesh_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unmatched Blender objects'):
            resolve_groups([{'instance_id':'a','part_id':'p.dat'}],['x','y'],lambda p:[],lambda p:[],fallback=lambda p:[0])
    def test_migration(self):
        with tempfile.TemporaryDirectory() as t:
            w=Path(t).resolve(); source=w/'input.mpd'; source.write_text('mpd'); cfg={'test':True}
            config=w/'geometry_config.json'; runner.write(config,cfg)
            a=runner.Assembly.__new__(runner.Assembly); a.work=w; a.state_path=w/'geometry_state.json'; a.config=config; a.cfg=cfg; a.uid='test'
            a.signature={'source_sha256':runner.sha(source),'code':{'match_instances.py':'new','compound_parts.py':'new','generate_errors_v4.py':'same'},'runner_sha256':'new','preflight_sha256':'same'}
            old={**a.signature,'code':{'match_instances.py':runner.PRE_ROUNDING_MATCH_SHA,'compound_parts.py':runner.PRE_ROUNDING_COMPOUND_SHA,'generate_errors_v4.py':'same'},'runner_sha256':runner.PRE_ROUNDING_RUNNER_SHA}
            done={}
            for k in ('split','parts_001','errors_001','convert_001_normal','convert_001_missing_001'):
                p=w/k; p.write_text(k); done[k]={k:runner.sha(p)}
            state={'signature':old,'done':done,'library_fingerprint':'same'}; runner.write(a.state_path,state)
            a.prepare(); self.assertEqual(a.state['done'],done); self.assertEqual(a.state['library_fingerprint'],'same')
            self.assertEqual(runner.read(w/'geometry_state.before_rounding_fix.json'),state)
            a.prepare(); self.assertEqual(a.state['done'],done)
    def test_migration_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            w=Path(t).resolve(); source=w/'input.mpd'; source.write_text('mpd'); cfg={'test':True}
            config=w/'geometry_config.json'; runner.write(config,cfg)
            a=runner.Assembly.__new__(runner.Assembly); a.work=w; a.state_path=w/'geometry_state.json'; a.config=config; a.cfg=cfg; a.uid='test'
            a.signature={'source_sha256':runner.sha(source),'code':{'match_instances.py':'new','compound_parts.py':'new'},'runner_sha256':'new','preflight_sha256':'same'}
            old={**a.signature,'code':{'match_instances.py':runner.PRE_ROUNDING_MATCH_SHA,'compound_parts.py':runner.PRE_ROUNDING_COMPOUND_SHA},'runner_sha256':runner.PRE_ROUNDING_RUNNER_SHA}
            p=w/'done.blend'; p.write_text('original'); state={'signature':old,'done':{'convert_001_normal':{'done.blend':runner.sha(p)}}}; runner.write(a.state_path,state)
            p.write_text('changed')
            with self.assertRaisesRegex(RuntimeError,'Completed output changed'): a.prepare()
            self.assertEqual(runner.read(a.state_path),state)

if __name__=='__main__': unittest.main()
