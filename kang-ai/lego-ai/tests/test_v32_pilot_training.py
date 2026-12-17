import sys, tempfile, unittest, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training/v32_pilot'))
import train

class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name).resolve();self.c=self.root/'canonical.json';self.p=self.root/'manifests/matched_samples_test.json';self.r=self.root/'reports/render_test.json';self.p.parent.mkdir();self.r.parent.mkdir()
        stages=[f'{p}/model/step_{i:03d}' for p,n in [('1',3),('2',3),('3',2)] for i in range(n)]
        c={'status':'PASS','plan_sha256':'plan','approved_views':[{'stage_id':s,'target_instance_ids':[f'root/{i}' for i in range(5+(j<5))]} for j,s in enumerate(stages)]};c['canonical_sha256']=train.digest(c);self.c.write_text(json.dumps(c));self.rows=[]
        for s in stages:
            for cap in train.CAPS:
                for i in range(4):
                    view=f'{s}/a{cap:02d}_v{i:04d}'
                    for label in train.CLASSES:
                        state='normal_query' if label=='normal' else label+'_001';self.rows.append(dict(stage_id=s,product_id=s.split('/')[0],view_id=view,condition_deg=cap,sample_id=view+'/'+state,matched_id=f'{s}/v{i:04d}/{state}',pair_angle_deg=cap*train.FRACTIONS[i],label=label,reference_dir=view+'/ref',query_dir=view+'/'+state,correction_mask_path=view+'/mask.png'))
        self.p.write_text(json.dumps(self.rows));self.r.write_text(json.dumps(dict(status='PASS',manifest_complete=True,full_approved_scope=True,dataset_version='v3.2',resolution=512,quartets_per_stage=4,canonical_sha256=c['canonical_sha256'],plan_sha256='plan',angle_caps=list(train.CAPS),matched_full_error_groups=96,matched_class_samples_by_condition={str(cap):{k:32 for k in train.CLASSES} for cap in train.CAPS})))
    def tearDown(self):self.tmp.cleanup()
    def test_alignment(self):
        _,_,_,o=train.load(self.root,self.c,check_files=False);self.assertEqual(len(o[0]),128);self.assertEqual([x['matched_id'] for x in o[0]],[x['matched_id'] for x in o[30]])
    def test_incomplete(self):
        self.p.write_text(json.dumps(self.rows[:-1]));self.assertRaises(ValueError,train.load,self.root,self.c,check_files=False)
    def test_wrong_angle(self):
        self.rows[-1]['pair_angle_deg']=31;self.p.write_text(json.dumps(self.rows));self.assertRaises(ValueError,train.load,self.root,self.c,check_files=False)
    def test_wrong_hash(self):
        c=train.read(self.c);c['plan_sha256']='bad';self.c.write_text(json.dumps(c));self.assertRaises(ValueError,train.load,self.root,self.c,check_files=False)
    def test_roi(self):
        row=self.rows[0];d=self.root/row['reference_dir'];d.mkdir(parents=True);(d/'annotation.json').write_text(json.dumps(dict(stage_id=row['stage_id'],variant='reference',parts=[dict(instance_id='a',mask_id=1)])));m=np.zeros((512,512),np.uint16);m[100:110,100:110]=1;Image.fromarray(m).save(d/'instance_mask.png');roi=train.ref_roi(self.root,row,{'a'});self.assertEqual(int(roi.sum()),25)
    def test_ridge(self):
        y=np.tile(np.arange(4),4);x=np.eye(4)[y];p,q=train.ridge_blocks([x],y,np.arange(12),np.arange(12,16));self.assertTrue(np.array_equal(q,y[12:]))
    def test_evaluation(self):
        import torch
        from train_v31_epochs import inner_split
        torch.set_num_threads(2)
        _,_,_,o=train.load(self.root,self.c,check_files=False);rows=o[0];y=np.array([train.CLASSES.index(r['label']) for r in rows]);x=np.eye(4)[y];mask=np.zeros((512,512),np.uint8);mask[16:32,16:32]=255
        for r in rows:
            if r['label']!='normal':p=self.root/r['correction_mask_path'];p.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(mask).save(p)
        splits=[]
        for product,outer,te in train.folds(rows):tr,va=inner_split(rows,outer);splits.append((product,outer,te,tr,va))
        maps=np.zeros((len(rows),1024,2));maps[y!=0,33]=1;scores=np.stack([y!=0,y!=0],1).astype(float)
        out=train.evaluate(rows,(x,x,x,maps,scores),self.root,SimpleNamespace(ridge_only=False,epochs=1,seed=42),splits);self.assertEqual(out['roi_ranking']['direct']['pair_win'],1);self.assertEqual(out['pooled_out_of_fold']['ridge_roi']['accuracy'],1);self.assertEqual(out['pooled_out_of_fold']['mlp_query']['samples'],128)
if __name__=='__main__':unittest.main()
