import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS/'v3/geometry'))
from compound_parts import children, resolve_groups, embedded_dat
spec=importlib.util.spec_from_file_location('runner',SCRIPTS/'build_geometry_v3.py')
runner=importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
I=np.eye(3).tolist()
def part(name, ident, color='4', pos=(0,0,0)):
    return dict(part_id=name,instance_id=ident,color=color,position=list(pos),matrix=I)

def group(parts,objects,expand):
    def candidate(p):
        return [i for i,o in enumerate(objects) if all(p[k]==o[k] for k in ('part_id','color','position','matrix'))]
    return resolve_groups(parts,objects,candidate,expand)

class Tests(unittest.TestCase):
    def test_compound_and_direct(self):
        p=part('windowc01.dat','a',pos=(100,0,0)); direct=part('frame.dat','b',pos=(80,0,0))
        refs={'windowc01.dat':['0 Window','1 16 0 0 0 1 0 0 0 1 0 0 0 1 frame.dat','1 47 2 0 0 1 0 0 0 1 0 0 0 1 pane.dat']}
        objects=[direct,*children(p,Path('/nonexistent'),refs)]
        matches=group([p,direct],objects,lambda p:children(p,Path('/nonexistent'),refs))
        self.assertEqual(len(matches['a']),2); self.assertEqual(len(matches['b']),1)
        self.assertEqual(matches['a'][1][0]['position'],[102,0,0]); self.assertEqual(matches['a'][1][0]['color'],'47')
    def test_extra_rejected(self):
        a=part('frame.dat','a'); b=part('pane.dat','b')
        with self.assertRaisesRegex(ValueError,'Unmatched Blender'):
            group([a],[a,b],lambda p:[])
    def test_ambiguous_rejected(self):
        a=part('frame.dat','a')
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            group([a],[a,a],lambda p:[])
    def test_direct_geometry_rejected(self):
        p=part('bad.dat','a')
        with self.assertRaisesRegex(ValueError,'direct geometry'):
            children(p,Path('/nonexistent'),{'bad.dat':['3 16 0 0 0 1 0 0 0 1 0']})
    def test_cycle_rejected(self):
        a=part('a.dat','a')
        with self.assertRaisesRegex(ValueError,'Cyclic'):
            group([a],[],lambda p:[a])
    def test_migration_preserves_normal(self):
        with tempfile.TemporaryDirectory() as t:
            w=Path(t).resolve(); source=w/'input.mpd'; source.write_text('mpd')
            cfg={'test':True}; config=w/'geometry_config.json'; runner.write(config,cfg)
            state=w/'geometry_state.json'
            a=runner.Assembly.__new__(runner.Assembly); a.work=w; a.state_path=state; a.config=config; a.cfg=cfg; a.uid='test'
            a.signature={'source_sha256':runner.sha(source),'code':{'match_instances.py':'new','generate_errors_v4.py':'new','compound_parts.py':'new'},'runner_sha256':'new','preflight_sha256':'unchanged'}
            old={**a.signature,'code':{'match_instances.py':runner.PRE_FIX_MATCH_SHA,'generate_errors_v4.py':runner.PRE_FIX_GENERATOR_SHA},'runner_sha256':runner.PRE_FIX_RUNNER_SHA}
            done={}
            for k in ('split','parts_001','snaps_001','connectivity_001','errors_001','convert_001_normal','convert_001_missing_001'):
                p=w/k; p.write_text(k); done[k]={k:runner.sha(p)}
            runner.write(state,{'signature':old,'done':done,'library_fingerprint':'x'})
            a.prepare()
            self.assertEqual(set(a.state['done']),set(done)-{'errors_001','convert_001_missing_001'})
            self.assertTrue((w/'geometry_state.before_geometry_fix.json').is_file()); self.assertEqual(a.state['library_fingerprint'],'x')
            a.prepare(); self.assertEqual(len(a.state['done']),5)
    def test_missing_review_logic(self):
        tree=ast.parse((SCRIPTS/'v3/geometry/generate_errors_v4.py').read_text())
        func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='removal_uncertainty')
        ctx={'graph':{'a':[],'b':['c','d'],'c':['b'],'d':['b'],'e':['f'],'f':['e']},'safe_to_remove':lambda p:p=='e'}
        exec(compile(ast.Module(body=[func],type_ignores=[]),'<test>','exec'),ctx)
        f=ctx['removal_uncertainty']
        self.assertEqual(f({'instance_id':'a','snap_status':'UNSUPPORTED'}),['uncertain_snaps','unverified_support'])
        self.assertIsNone(f({'instance_id':'b','snap_status':'PARSED'}))
        self.assertEqual(f({'instance_id':'e','snap_status':'PARSED'}),[])
if __name__=='__main__': unittest.main()
