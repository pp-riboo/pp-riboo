import tempfile
import unittest
from pathlib import Path
from PIL import Image
from validate_dataset import validate, split_records, export_dataset, PROJECT_ROOT

class DatasetTests(unittest.TestCase):
    def row(self,i):
        return {'sample_id':f's{i}','work_id':'work','category':'origami','step_id':'01',
                'capture_session_id':f'session-{i//2}','image_path':f'{i}.jpg','source_type':'real_capture',
                'correctness':'normal','view':'top','label_status':'reviewed','license':'team-owned',
                'attribution':'team','errors':[]}

    def temp(self):
        return tempfile.TemporaryDirectory(prefix='test-only-legacy-', dir=PROJECT_ROOT/'capture')

    def test_sessions_never_cross_splits(self):
        rows=[self.row(i) for i in range(40)]
        splits,_=split_records(rows)
        seen={}
        for split,items in splits.items():
            for r in items:
                self.assertEqual(seen.setdefault(r['capture_session_id'],split),split)
        self.assertEqual({k:len(v) for k,v in splits.items()},{'train':28,'val':6,'test':6})

    def test_duplicate_image_rejected(self):
        with self.temp() as folder:
            root=Path(folder);Image.new('RGB',(256,256),'red').save(root/'0.jpg');(root/'1.jpg').write_bytes((root/'0.jpg').read_bytes())
            with self.assertRaisesRegex(ValueError,'duplicate image'):validate([self.row(0),self.row(1)],root)

    def test_localization_outside_image_rejected(self):
        with self.temp() as folder:
            root=Path(folder);Image.new('RGB',(256,256),'red').save(root/'0.jpg')
            r=self.row(0);r['correctness']='error';r['errors']=[{'code':'alignment','bbox':{'x':.9,'y':0,'width':.2,'height':.5}}]
            with self.assertRaisesRegex(ValueError,'normalized'):validate([r],root)

    def test_parent_path_rejected(self):
        r=self.row(0);r['image_path']='../outside.jpg'
        with self.temp() as folder:
            with self.assertRaisesRegex(ValueError,'relative'):validate([r],Path(folder))

    def test_missing_label_rejected(self):
        r=self.row(0);del r['step_id']
        with self.temp() as folder:
            with self.assertRaisesRegex(ValueError,'missing'):validate([r],Path(folder))

    def test_preassigned_splits_are_preserved_and_linked_build_leakage_rejected(self):
        rows=[{**self.row(i),'assigned_split':split} for i,split in [(0,'train'),(2,'val'),(4,'test')]]
        splits,_=split_records(rows,seed=7)
        self.assertEqual({s:[r['sample_id'] for r in a] for s,a in splits.items()}, {'train':['s0'],'val':['s2'],'test':['s4']})
        rows[0]['physical_build_id']=rows[1]['physical_build_id']='same-build'
        with self.assertRaisesRegex(ValueError,'leakage'):split_records(rows)

    def test_transitive_build_and_attempt_links_cannot_be_split(self):
        rows=[self.row(i*2) for i in range(8)]
        rows[0]['physical_build_id']=rows[1]['physical_build_id']='build-a'
        rows[1]['attempt_id']=rows[2]['attempt_id']='attempt-a'
        splits,_=split_records(rows)
        locations={r['sample_id']:s for s,a in splits.items() for r in a}
        self.assertEqual(len({locations[r['sample_id']] for r in rows[:3]}),1)

    def test_pending_and_unknown_are_not_exported_as_supervision(self):
        rows=[self.row(i*2) for i in range(3)]
        rows[0]['label_status']='pending'
        with self.assertRaisesRegex(ValueError,'reviewed'):split_records(rows)
        rows[0].update(label_status='reviewed',correctness='unknown')
        with self.assertRaisesRegex(ValueError,'reviewed'):split_records(rows)

    def test_exports_contain_their_images_and_refuse_overwriting(self):
        with self.temp() as folder:
            root=Path(folder);rows=[self.row(i*2) for i in range(3)]
            for i,row in enumerate(rows):Image.new('RGB',(256,256),(i*60,20,30)).save(root/row['image_path'])
            out=root/'export';splits,_=export_dataset(rows,root,out)
            for items in splits.values():
                for row in items:self.assertEqual((root/row['image_path']).read_bytes(),(out/row['image_path']).read_bytes())
            with self.assertRaisesRegex(ValueError,'overwrite'):export_dataset(rows,root,out)

if __name__=='__main__': unittest.main()
