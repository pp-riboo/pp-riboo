import unittest
from spatial import *

class SpatialContract(unittest.TestCase):
 def test_crop_preserves_shape_and_padding(self):
  a=np.full((256,256,3),120,np.uint8);mask=np.zeros((256,256),np.uint8);mask[:40,:20]=1
  im,m=crop(a,mask);self.assertEqual(im.shape,(224,224,3));self.assertGreater(m.sum(),0);self.assertTrue(np.all(im[0,0]==238));self.assertTrue(np.all(im>=120));self.assertTrue(np.all(im<=238))
 def test_position_relation_detects_shuffled_parts(self):
  # Same token identities, different arrangement: global vectors cannot separate them.
  tok=torch.eye(16);g=F.normalize(torch.ones(256),dim=0);mask=torch.ones(64);weights=torch.ones(16);q=dict(tokens=tok,global_=g)
  q={'tokens':tok,'global':g,'raw':g,'mask':mask,'weight':weights};r={k:v[None] for k,v in q.items()};ident=pair_features(q,r)
  shuffled={k:v.clone() for k,v in r.items()};shuffled['tokens']=shuffled['tokens'][:,torch.arange(15,-1,-1)];wrong=pair_features(q,shuffled)
  self.assertEqual(float(ident[0,0]),float(wrong[0,0]));self.assertLess(float(ident[0,10]),float(wrong[0,10]));self.assertGreater(float(ident[0,8]),float(wrong[0,8]))
 def test_empty_and_nonfinite_reject(self):
  m=SpatialRegions.__new__(SpatialRegions);self.assertIsNone(m.choose([],{},.5))
  model=Scorer();out=model(torch.zeros(2,72,96));self.assertEqual(tuple(out.shape),(2,));self.assertTrue(torch.isfinite(out).all())
if __name__=='__main__':unittest.main()
