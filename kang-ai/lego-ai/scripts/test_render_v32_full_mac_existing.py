"""Tests for the render-only entry point; no Blender/Mac GPU execution."""
import json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import render_v32_full_mac_existing as m

class TestExisting(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        stages=[]
        for assembly,count in m.g.EXPECTED.items():
            p,a=assembly.split('/')
            for i in range(1,count+1):stages.append(dict(stage_id=f'{p}/{a}/step_{i:03d}',product_id=p,assembly_id=a,step=i))
        self.plan={'profile':{'profile_id':m.g.PROFILE,'resolution':512},'summary':{'max_unique_rgb_images':9984},'stages':stages}
        self.plan['plan_sha256']=m.digest(self.plan)
        self.plan_path=self.root/'plan.json';self.plan_path.write_text(json.dumps(self.plan))
        self.runs=self.root/'runs'; self.reports=self.runs/m.g.PROFILE;self.reports.mkdir(parents=True)
        self.results=self.root/'results';self.results.mkdir()
        p=patch.multiple(m.g,PLAN=self.plan_path,RUNS=self.runs,RESULTS=self.results);p.start();self.addCleanup(p.stop)
        self.report={'status':'PASS','stop_after':'convert','plan_sha256':self.plan['plan_sha256'],'assemblies':[dict(assembly=a,status='PASS') for a in m.g.EXPECTED]}
    def save(self, name, report):
        p=self.reports/name;p.write_text(json.dumps(report));return p
    def test_plan(self): self.assertEqual(m.load_verified_plan(),self.plan)
    def test_plan_modified(self):
        self.plan['stages'].pop();self.plan_path.write_text(json.dumps(self.plan))
        with self.assertRaises(RuntimeError):m.load_verified_plan()
    def test_report_pass(self):
        path=self.save('geometry_report_convert_100.json',self.report);self.assertEqual(m.completed_geometry_report(self.plan),path)
    def test_latest_fail(self):
        self.save('geometry_report_convert_100.json',self.report);self.save('geometry_report_convert_200.json',{**self.report,'status':'FAIL'})
        with self.assertRaises(RuntimeError):m.completed_geometry_report(self.plan)
    def test_missing_report(self):
        with self.assertRaises(RuntimeError):m.completed_geometry_report(self.plan)
    def test_render_entry_no_geometry_builder(self):
        self.save('geometry_report_convert_100.json',self.report)
        with patch.object(m.sys,'platform','darwin'), patch.object(m.sys,'argv',['script']),patch.object(m.shutil,'which',return_value='/fake/blenderproc'),patch.object(m.g,'mac_env'),patch.object(m.g.render,'blenderproc_command',return_value=['bp','run','--blender-install-path','/fake']),patch.object(m.g,'render_all',return_value=0) as render,patch.object(m.subprocess,'run',side_effect=AssertionError('Geometry subprocess invoked')):
            self.assertEqual(m.main(),0);render.assert_called_once();self.assertEqual(render.call_args.args[2],0)
    def test_preflight_only(self):
        self.save('geometry_report_convert_100.json',self.report)
        with patch.object(m.sys,'platform','darwin'),patch.object(m.sys,'argv',['script','--preflight-only']),patch.object(m.shutil,'which',return_value='/fake/blenderproc'),patch.object(m.g,'mac_env'),patch.object(m.g.render,'blenderproc_command',return_value=['bp','run','--blender-install-path','/fake']),patch.object(m.g,'render_all') as render:
            self.assertEqual(m.main(),0);render.assert_not_called()
if __name__=='__main__':unittest.main()
