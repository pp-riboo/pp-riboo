import unittest
from runtime46 import *
class NativeAspect(unittest.TestCase):
 def test_original_aspect_restored(self):
  im=np.full((144,192,3),200,np.uint8);mask=np.zeros((256,256),np.uint8);mask[64:192,64:192]=1;native=cv2.resize(mask,(192,144),interpolation=cv2.INTER_NEAREST);_,m=crop(im,native);yy,xx=np.where(m);ratio=(xx.max()+1-xx.min())/(yy.max()+1-yy.min());self.assertAlmostEqual(ratio,4/3,delta=.03)
 def test_empty_and_invalid_similarity_rejected(self):
  self.assertIsNone(choose(torch.zeros(0,288),dict(aggregation='max',gate=.3))[0]);self.assertIsNone(choose(torch.full((1,288),float('nan')),dict(aggregation='top3',gate=.3))[0])
 def test_aggregation_preserves_best_candidate(self):
  x=torch.tensor([[.9,.1,.1],[.8,.8,.8]]);self.assertEqual(choose(x,dict(aggregation='max',gate=.2))[0],0);self.assertEqual(choose(x,dict(aggregation='top3',gate=.2))[0],1)
if __name__=='__main__':unittest.main()
