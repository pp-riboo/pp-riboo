import unittest
from common47 import *

class PartContracts(unittest.TestCase):
 def test_letterbox_keeps_aspect_without_segmenting_gray_background(self):
  im=Image.fromarray(np.full((40,80,3),120,np.uint8));a=letterbox(im).permute(1,2,0).numpy();yy,xx=np.where(a[:,:,0]!=238);self.assertAlmostEqual((xx.max()-xx.min()+1)/(yy.max()-yy.min()+1),2,delta=.03)
 def test_multiple_same_id_positives_are_not_negatives(self):
  labels=torch.tensor([0,0,1,1]);positive=labels[:,None]==labels[None,:];good=torch.where(positive,torch.tensor(5.),torch.tensor(-5.));wrong=-good;self.assertLess(float(contrastive(good,positive)),float(contrastive(wrong,positive)))
 def test_manifest_has_no_cross_split_family_or_exact_pixel_overlap(self):
  by_family={};by_pixel={}
  for r in rows():
   for dictionary,key in [(by_family,identity(r)),(by_pixel,r.get('pixel_sha256',r['sha256']))]:
    self.assertTrue(key not in dictionary or dictionary[key]==r['split']);dictionary[key]=r['split']
if __name__=='__main__':unittest.main()
