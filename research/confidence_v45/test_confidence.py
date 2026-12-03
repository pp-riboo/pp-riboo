import unittest
from confidence import *

class ConfidenceContracts(unittest.TestCase):
 def test_initial_calibration_preserves_existing_score(self):
  m=Confidence(228).eval();x=torch.randn(5,228);x[:,0]=torch.linspace(-3,3,5)
  self.assertTrue(torch.allclose(m(x),x[:,0]))
 def test_empty_or_nonfinite_features_do_not_create_a_candidate(self):
  s=Scorer().eval();dirs=F.normalize(torch.randn(72,3),dim=1)
  self.assertIsNone(confidence_features(torch.zeros(0,72,96),s,dirs))
  self.assertIsNone(confidence_features(torch.full((1,72,96),float('nan')),s,dirs))
 def test_scene_order_does_not_change_winner_or_confidence_evidence(self):
  torch.manual_seed(450);s=Scorer().eval();dirs=F.normalize(torch.randn(72,3),dim=1);x=torch.randn(3,72,96);i,a,_=confidence_features(x,s,dirs);permutation=torch.tensor([2,0,1]);j,b,_=confidence_features(x[permutation],s,dirs)
  self.assertEqual(i,int(permutation[j]));self.assertTrue(torch.allclose(a,b,atol=1e-5))
if __name__=='__main__':unittest.main()
