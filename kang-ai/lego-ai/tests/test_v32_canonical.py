import json, sys, tempfile, unittest
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_v32_canonical import exact_file, verify_bundle, prepare
from build_v32_targets import sha, digest
from v3.canonical_v32 import camera

class CanonicalTest(unittest.TestCase):
    def fixture(self):
        part={'instance_id':'root/001','part_id':'3004.dat','color':'0','position':[0,0,0],'matrix':[[1,0,0],[0,1,0],[0,0,1]]}
        cam=camera([[0,0,0],[.02,.02,.02]],0,35); stages=[]; results=[]; rows=[]; decisions=[]; files={'review_sheet.png':'x'}
        for i in range(1,10):
            sid=f'31048/lodge/step_{i:03d}'; good=i<9; ids=['root/001']; covered=ids if good else []; unseen=[] if good else ids
            s={'stage_id':sid,'product_id':'31048','assembly_id':'lodge','step':i,'workspace_relative_to_runs':'pilot_v3/31048/lodge','new_parts':[part],'new_instance_ids':ids,'new_count':1,'ready_for_view_selection':True,'normal_blend':{'path':'normal.blend','sha256':'x'},'current_parts':{'path':'parts.json','sha256':'x'},'source_sha256':'x'}; stages.append(s)
            status='PASS' if good else 'REVIEW_VISIBILITY'; v={'candidate_id':'az000_el35','camera':cam,'covered':covered,'estimated_visible_pixels_512':{'root/001':120 if good else 36}}
            results.append({'stage_id':sid,'status':status,'target_count':1,'covered_target_count':len(covered),'uncovered_instance_ids':unseen,'selected_views':[v]})
            rgb=sid+'/rgb.png';mask=sid+'/mask.png';files[rgb]=files[mask]='x';rows.append({'stage_id':sid,'candidate_id':v['candidate_id'],'camera':cam,'status':status,'covered':len(covered),'target_count':1,'uncovered_instance_ids':unseen,'rgb':rgb,'mask':mask,'approval':'PENDING'});decisions.append({'stage_id':sid,'candidate_id':v['candidate_id'],'decision':'APPROVE' if good else 'DEFER','reason':'test'})
        t={'status':'PASS','schema_version':1,'profile_id':'pilot_v3','plan_sha256':'plan','stages':stages,'selected_stages':9,'ready_for_view_selection':9,'total_new_instances':9};t['targets_sha256']=digest(t); h=t['targets_sha256'];r={'complete':True,'selected_stages':9,'contract':{'targets_sha256':h},'stages':results,'target_count':9,'covered_target_count':8};v={'status':'PENDING_VISUAL_REVIEW','contract':{'targets_sha256':h,'report_sha256':'r'},'stages':9,'views':9,'rows':rows};p={'targets_sha256':h,'report_sha256':'r','review_sha256':'v','decisions':decisions};return t,r,v,p,'v','r',files
    def test_approval(self):
        x=prepare(*self.fixture());self.assertEqual(x['approved_stage_count'],8); self.assertEqual(x['deferred_stage_count'],1);self.assertEqual(x['canonical_sha256'],digest({k:v for k,v in x.items() if k!='canonical_sha256'}))
    def test_incomplete(self):
        a=self.fixture();a[3]['decisions'][-1]['decision']='APPROVE'
        with self.assertRaises(ValueError):prepare(*a)
    def test_missing_decision(self):
        a=self.fixture();a[3]['decisions'].pop()
        with self.assertRaises(ValueError):prepare(*a)
    def test_wrong_snapshot(self):
        a=self.fixture();a[3]['review_sha256']='wrong'
        with self.assertRaises(ValueError):prepare(*a)
    def test_exact_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'review.json';p.write_text('test');self.assertEqual(exact_file(None,p.parent,'*.json',sha(p)),p.resolve())
            with self.assertRaises(ValueError):exact_file(p,p.parent,'*.json','wrong')
    def test_verify_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);p=d/'review.json';r={'contract':{'test':1},'rows':[{'rgb':'rgb.png','mask':'mask.png'}]};p.write_text(json.dumps(r))
            for n in ['rgb.png','mask.png','review_sheet.png']:Image.new('RGB',(512,512)).save(d/n)
            files={x.name:sha(x) for x in d.iterdir()};(d/'complete.json').write_text(json.dumps({'contract':r['contract'],'files':files}));self.assertEqual(verify_bundle(p,r),files)
            (d/'rgb.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_bundle(p,r)
if __name__=='__main__':unittest.main()
