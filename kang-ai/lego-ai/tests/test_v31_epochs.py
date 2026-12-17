import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from train_v31_epochs import inner_split,run,features
from train_v31_pilot import CLASSES,folds

class TestEpochs(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for p in range(3):
            for s in range(3):
                for c,label in enumerate(CLASSES):
                    g=f'{p}/{s}';self.rows.append(dict(product_id=str(p),stage_id=g,label=label,query_dir=f'{g}/{c}',reference_dir=f'{g}/ref'))
        rng=np.random.default_rng(2);self.base=rng.normal(size=(36,12));self.ref=rng.normal(size=(36,7))
    def test_split(self):
        for _,outer,te in folds(self.rows):
            tr,va=inner_split(self.rows,outer)
            self.assertEqual(len(tr),16);self.assertEqual(len(va),8)
            self.assertFalse(set(tr)&set(va));self.assertFalse(set(outer)&set(te))
    def test_scaling(self):
        x,z=features(self.base,self.ref,np.arange(16),np.arange(16,24),'reference_aware')
        self.assertEqual(x.shape,(16,19));self.assertTrue(torch.allclose(x.mean(0),torch.zeros(19),atol=1e-6))
    def test_run(self):
        a=SimpleNamespace(hidden=8,dropout=.1,lr=.001,weight_decay=.01,seed=42,epochs=3)
        r=run(self.rows,self.base,self.ref,a,verbose=False)
        self.assertEqual(len(r['folds']),3)
        for f in r['folds']:
            for m in f['methods'].values():
                self.assertEqual(len(m['history']),3);self.assertIn(m['selected_epoch'],range(1,4));self.assertEqual(m['refit']['test']['samples'],12)
        self.assertEqual(r['pooled_out_of_fold']['reference_aware']['samples'],36)
if __name__=='__main__':unittest.main()
