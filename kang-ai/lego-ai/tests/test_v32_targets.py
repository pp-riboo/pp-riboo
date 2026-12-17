import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('targets',Path(__file__).resolve().parents[1]/'scripts/build_v32_targets.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def part(i, x=0):
    return {'instance_id':f'root/{i:03d}','part_id':'3001.dat','color':'15','position':[x,0,0],'matrix':[[1,0,0],[0,1,0],[0,0,1]],'source_model':'x.ldr','source_ref_index':i}

class Targets(unittest.TestCase):
    def test_first(self):self.assertEqual(m.extract_new([], [part(1)]),[part(1)])
    def test_duplicate_type_distinct_instances(self):self.assertEqual(m.extract_new([part(1)],[part(1),part(2)]),[part(2)])
    def test_removed(self):
        with self.assertRaises(ValueError):m.extract_new([part(1)],[part(2)])
    def test_changed(self):
        with self.assertRaises(ValueError):m.extract_new([part(1)],[part(1,1),part(2)])
    def test_duplicate_id(self):
        with self.assertRaises(ValueError):m.extract_new([],[part(1),part(1)])
    def test_empty_new(self):
        with self.assertRaises(ValueError):m.extract_new([part(1)],[part(1)])
    def test_nonfinite(self):
        with self.assertRaises(ValueError):m.extract_new([],[part(1,float('nan'))])
    def test_verified_file(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve();p=root/'part.json';p.write_text('[]');state={'done':{'parts_001':{'part.json':m.sha(p)}}}
            self.assertEqual(m.verified_file(root,state,'parts_001',p)['sha256'],m.sha(p))
            p.write_text('[1]')
            with self.assertRaises(ValueError):m.verified_file(root,state,'parts_001',p)
    def test_stage_immediate_predecessor(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve();d=root/'assets/parsed_parts';d.mkdir(parents=True)
            done={}
            for n in (4,5):
                p=d/f'rover_step_{n:03d}.json';p.write_text(json.dumps([part(i) for i in range(1,n+1)]));done[f'parts_{n:03d}']={p.relative_to(root).as_posix():m.sha(p)}
            s={'step':5,'stage_id':'31066/rover/step_005','assembly_id':'rover','product_id':'31066','expected_part_references':5,'source_sha256':'x'}
            r=m.stage_record(root,{'done':done},{},s)
            self.assertEqual(r['new_instance_ids'],['root/005']);self.assertEqual(r['previous_step'],4);self.assertFalse(r['ready_for_view_selection'])
    def test_plan_hash(self):
        with self.assertRaises(ValueError):m.build({'status':'PLAN_ONLY','plan_sha256':'bad'},Path('/tmp'))

if __name__=='__main__':unittest.main()
