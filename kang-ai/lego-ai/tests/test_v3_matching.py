import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from diagnose_v3_matching import *

class Tests(unittest.TestCase):
    def test_identity(self):
        s=np.ones((SIZE,SIZE),np.uint16);z=np.ones_like(s,dtype=float);k=np.eye(3);w=np.eye(4)
        q,r,weights,counts,support=correspondence((s,z,k,w,{}),(s,z,k,w,{}))
        self.assertTrue(np.array_equal(q,r));self.assertTrue(support.all());self.assertEqual(weights.sum(),510**2)
    def test_occlusion(self):
        s=np.ones((SIZE,SIZE),np.uint16);z=np.ones_like(s,dtype=float);k=np.eye(3);w=np.eye(4)
        self.assertFalse(correspondence((s,z,k,w,{}),(s,z*.5,k,w,{}))[-1].any())
    def test_shift(self):
        s=np.ones((SIZE,SIZE),np.uint16);z=np.ones_like(s,dtype=float);k=np.eye(3);w=np.eye(4);r=w.copy();r[0,3]=16
        q,rr,weights,counts,support=correspondence((s,z,k,w,{}),(s,z,k,r,{}))
        self.assertTrue(np.all(rr==q+1));self.assertFalse(support.reshape(GRID,GRID)[:,-1].any())
    def test_auc(self):
        self.assertEqual(auc(np.array([1.,2.,3.,4.]),np.array([False,False,True,True]),np.ones(4,bool)),1.)
        self.assertEqual(auc(np.ones(4),np.array([False,False,True,True]),np.ones(4,bool)),.5)
        self.assertIsNone(auc(np.ones(4),np.zeros(4,bool),np.ones(4,bool)))
    def test_score_maps(self):
        import torch
        torch.set_num_threads(2)
        x=torch.eye(N);axis=torch.arange(N);local=torch.eye(N,dtype=torch.bool);weights=np.ones(N);mapping=(axis.numpy(),axis.numpy(),weights,weights,np.ones(N,bool))
        self.assertTrue(all(np.allclose(v,0) for v in score_maps(x,x,mapping,local).values()))

if __name__=='__main__': unittest.main()
