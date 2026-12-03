import unittest
from regions import *
class RegionContract(unittest.TestCase):
 def test_empty_abstains(self):
  self.assertIsNone(box_from_mask(np.zeros((256,256),np.uint8)))
  self.assertIsNone(Regions.__new__(Regions).choose([],torch.eye(2),.5))
 def test_camera_image_mapping(self):
  m=np.zeros((256,256),np.uint8);m[64:128,32:96]=1
  self.assertEqual(box_from_mask(m,640,480,pad=0),[80.,120.,240.,240.])
  self.assertAlmostEqual(overlap([0,0,10,10],[5,0,15,10]),1/3)
 def test_wrong_target_low_support_and_nan_rejected(self):
  r=Regions.__new__(Regions);p=[dict(embedding=torch.tensor([1.,0.]),box=[1,1,2,2])]
  self.assertIsNone(r.choose(p,torch.tensor([[0.,1.]]),.5))
  self.assertIsNotNone(r.choose(p,torch.tensor([[1.,0.]]),.5))
  self.assertIsNone(r.choose(p,torch.tensor([[float('nan'),0.]]),.5))
if __name__=='__main__':unittest.main()
