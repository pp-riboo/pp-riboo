"""CPU/GPU contract checks; no evaluation photos or labels are read."""
import unittest
from geometry25 import *

class SurfaceParity(unittest.TestCase):
 def check(self,v,f,rot=None,pos=None,K=None,colors=None):
  rot=np.eye(3) if rot is None else rot;pos=np.zeros(3) if pos is None else pos
  K=np.array([[31.,2.,24.],[0.,29.,24.],[0.,0.,1.]]) if K is None else K
  m={'vertices':np.asarray(v,dtype=float),'faces':np.asarray(f,dtype=np.int64),'colors':colors}
  gpu=render(m,rot,pos,K,48);cpu=cpu_render(m['vertices'],m['faces'],rot,pos,K,size=(48,48),colors=colors)
  np.testing.assert_array_equal(gpu[1],cpu.mask)
  np.testing.assert_allclose(gpu[2][cpu.mask],cpu.world[cpu.mask],atol=2e-6)
  # Independent ray reprojection must return exactly the selected pixel.
  y,x=np.where(cpu.mask);cam=(gpu[2][cpu.mask]-pos)@rot;uv=cam@K.T
  np.testing.assert_allclose(uv[:,:2]/uv[:,2:],np.stack([x,y],1),atol=2e-4)
  if colors is not None:np.testing.assert_allclose(gpu[0][cpu.mask],cpu.rgb[cpu.mask],atol=1)

 def test_occlusion_and_color(self):
  v=[[-1,-1,2],[1,-1,2],[0,1,3],[-1,-1,3],[1,-1,3],[0,1,4]]
  self.check(v,[[0,1,2],[3,4,5]],colors=np.array([[255,0,0],[0,255,0],[0,0,255]]*2))

 def test_translated_rotated_camera(self):
  rot=cv2.Rodrigues(np.array([.2,-.1,.15]))[0];pos=np.array([.4,-.7,.3]);camera=np.array([[-1,-1,2],[1,-1,2],[0,1,3.]])
  self.check(camera@rot.T+pos,[[0,1,2]],rot,pos)

 def test_near_clipping(self):
  self.check([[-.02,-.02,-.01],[.3,-.2,1],[0,.4,1]],[[0,1,2]])

 def test_outside_and_behind(self):
  self.check([[10,10,2],[11,10,2],[10,11,2],[-1,-1,-1],[1,-1,-1],[0,1,-1]],[[0,1,2],[3,4,5]])

 def test_small_disconnected_target_is_preserved(self):
  im=np.zeros((100,100,3),dtype=np.uint8);mask=np.zeros((100,100),dtype=np.uint8);mask[20:40,20:40]=1;mask[70:73,70:73]=1
  _,cm,A=crop(im,mask)
  for point in [[25,25,1],[71,71,1]]:
   x,y,_=A@point;self.assertEqual(cm[round(y),round(x)],1)

if __name__=='__main__':unittest.main()
