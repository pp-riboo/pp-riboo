import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from train_v31_pilot import *

class PilotTest(unittest.TestCase):
    def test_ridge(self):
        x=np.arange(12).reshape(6,2);y=x[:,:1]*2+1
        c,b=ridge_fit(x,y,np.ones(6),alpha=1e-6)
        np.testing.assert_allclose(x@c+b,y,atol=1e-5)
    def test_dual(self):
        x=np.eye(4,12);y=np.eye(4);c,b=ridge_fit(x,y,np.ones(4),alpha=.01)
        np.testing.assert_array_equal((x@c+b).argmax(1),np.arange(4))
    def test_metrics(self):
        y=np.arange(4);m=metrics(y,np.array([0,0,2,3]));self.assertEqual(m['accuracy'],.75);self.assertAlmostEqual(m['false_normal_rate'],1/3)
    def test_auc(self):
        self.assertEqual(auc(np.array([0,1,2]),np.array([False,False,True])),1.)
        self.assertEqual(auc(np.ones(3),np.array([False,False,True])),.5)
    def test_weights(self):
        y=np.array([0,0,0,1]);w=balanced_weights(y);self.assertAlmostEqual(w[y==0].sum(),w[y==1].sum())
    def test_full_probes(self):
        rng=np.random.default_rng(1);rows=[];features=[];maps=[];masks=[]
        for p in range(3):
            for i,label in enumerate(CLASSES):
                rows.append({'product_id':str(p),'sample_id':f'{p}/{i}','query_dir':f'{p}/q{i}','reference_dir':f'{p}/r','label':label})
                features.append(np.eye(4)[i]);t=np.zeros(N,bool);t[:10]=i!=0;masks.append(t);maps.append(t[:,None]*np.ones((1,3))+rng.random((N,3))*.01)
        f=np.array(features);report=run_probes(rows,f,f,np.array(maps),np.array(masks));self.assertEqual(report['pooled_out_of_fold']['reference_aware']['accuracy'],1);self.assertEqual(len(report['details']),12);self.assertEqual(len(report['folds']),3)
    def test_leakage(self):
        rows=[{'product_id':str(p),'label':k,'query_dir':f'{p}/{k}','reference_dir':'shared'} for p in range(3) for k in CLASSES]
        with self.assertRaises(ValueError):list(folds(rows))

if __name__=='__main__':unittest.main()
