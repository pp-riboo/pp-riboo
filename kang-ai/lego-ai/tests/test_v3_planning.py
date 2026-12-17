"""Standard-library unit tests; no Blender required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from v3.inspect_mpd import inspect
from v3.config import load_profile, stable_seed
from v3.plan_dataset import build_plan

REF='1 16 0 0 0 1 0 0 0 1 0 0 0 1 '

class MPDTests(unittest.TestCase):
    def parse(self, text):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.mpd';p.write_text(text,encoding='utf-8')
            return inspect(p)

    def test_wrapper_nested_and_embedded_part(self):
        data=self.parse('0 FILE Main.ldr\n'+REF+'sub.ldr\n0 FILE Sub.ldr\n'+REF+'PART.dat\n0 STEP\n'+REF+'3001.dat\n0 ROTSTEP END\n0 FILE part.dat\n'+REF+'primitive.dat\n0 NOFILE\n')
        self.assertEqual(data['suggested_targets'],['Sub.ldr'])
        m=data['models'][1]
        self.assertEqual(m['top_level_stages'],2)
        self.assertEqual(m['expanded_part_references'],2)
        self.assertEqual(m['parts_added_by_stage'],[1,1])

    def test_cycle_rejected(self):
        with self.assertRaisesRegex(ValueError,'circular'):
            self.parse('0 FILE a.ldr\n'+REF+'b.ldr\n0 FILE b.ldr\n'+REF+'a.ldr\n')

    def test_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):
            self.parse('0 FILE A.ldr\n0 FILE a.ldr\n')

    def test_bad_transform_rejected(self):
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            self.parse('0 FILE a.ldr\n'+REF.replace('0 0 0','nan 0 0',1)+'3001.dat\n')

    def test_missing_external_model_reported(self):
        d=self.parse('0 FILE a.ldr\n'+REF+'missing.ldr\n')
        self.assertEqual(d['unresolved_external_models'],['missing.ldr'])

    def test_plan_repeatable_and_shared_views(self):
        c=load_profile(ROOT/'configs'/'pilot_v3.json');c['pilot_targets']=[]
        target={'uid':'1/main','status':'enabled','product_id':'1','assembly_id':'main','source_file':'x.mpd','source_sha256':'a','target':'main.ldr','top_level_stages':20,'parts_added_by_stage':[1]*20}
        p=build_plan([target],c)
        self.assertEqual(p,build_plan([target],c))
        self.assertEqual(p['summary']['max_unique_rgb_images'],60)
        self.assertEqual([s['step'] for s in p['stages']],[5,10,20])
        for j in p['stages']:
            for v in j['view_plans']:
                self.assertNotEqual(v['reference_environment_seed'],v['query_environment_seed'])
        self.assertEqual(stable_seed('x',1),stable_seed('x',1))

if __name__=='__main__':unittest.main()
