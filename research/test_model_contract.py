import hashlib
from pathlib import Path
import tempfile
import unittest
from model_contract import validate_contract, feature_cache_key


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/'region.bin').write_bytes(b'old-region')
        (self.root/'pose.bin').write_bytes(b'pose')
        self.region={'id':'region','checkpoint':'region.bin','sha256':hashlib.sha256(b'old-region').hexdigest(),'output_schema':'coverage-purity-iou-v1','training_state':'trained_head','inputs':{}}
        self.pose={'id':'pose','checkpoint':'pose.bin','sha256':hashlib.sha256(b'pose').hexdigest(),'output_schema':'pose-quality-v1','training_state':'trained_head','inputs':{'region':{'sha256':self.region['sha256'],'output_schema':self.region['output_schema']}}}
        self.contract={'schema_version':1,'components':[self.region,self.pose]}

    def test_consistent_bundle(self):
        result=validate_contract(self.contract,self.root)
        self.assertTrue(result['passed']); self.assertFalse(result['app_approval'])

    def test_new_region_with_old_pose_head_fails(self):
        (self.root/'region.bin').write_bytes(b'new-region')
        self.region['sha256']=hashlib.sha256(b'new-region').hexdigest()
        with self.assertRaisesRegex(ValueError,'stale input producer'): validate_contract(self.contract,self.root)

    def test_changed_feature_semantics_fails(self):
        self.region['output_schema']='different-score-scale'
        with self.assertRaisesRegex(ValueError,'stale input producer'): validate_contract(self.contract,self.root)

    def test_corrupt_checkpoint_fails(self):
        (self.root/'pose.bin').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'hash mismatch'): validate_contract(self.contract,self.root)

    def test_cycle_fails(self):
        self.region['inputs']['pose']={'sha256':self.pose['sha256'],'output_schema':self.pose['output_schema']}
        with self.assertRaisesRegex(ValueError,'Cyclic'): validate_contract(self.contract,self.root)

    def test_external_path_and_unknown_producer_fail(self):
        self.region['checkpoint']=str((self.root/'region.bin').resolve())
        with self.assertRaises(ValueError): validate_contract(self.contract,self.root)
        self.region['checkpoint']='region.bin';self.pose['inputs']['missing']={}
        with self.assertRaises(ValueError): validate_contract(self.contract,self.root)

    def test_cache_key_includes_producers_preprocessing_and_geometry(self):
        base=feature_cache_key({'region':'a'},'resize256','photo','mesh')
        self.assertNotEqual(base, feature_cache_key({'region':'b'},'resize256','photo','mesh'))
        self.assertNotEqual(base, feature_cache_key({'region':'a'},'resize224','photo','mesh'))
        self.assertNotEqual(base, feature_cache_key({'region':'a'},'resize256','photo','other'))
        self.assertEqual(base, feature_cache_key({'region':'a'},'resize256','photo','mesh'))

if __name__=='__main__':unittest.main()
