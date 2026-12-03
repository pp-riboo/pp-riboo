import unittest
from common49 import *


class ContextCropContracts(unittest.TestCase):
    def test_keeps_surrounding_rgb_not_only_foreground(self):
        image=np.full((120,160,3),(30,70,110),np.uint8);image[50:70,60:100]=(210,50,20)
        result=context_crop(image,[60,50,100,70])
        self.assertTrue(((result==np.array([30,70,110])).all(2)).any())
        y,x=np.where((result[:,:,0]>200)&(result[:,:,1]<60))
        self.assertAlmostEqual((x.max()-x.min()+1)/(y.max()-y.min()+1),2,delta=.08)

    def test_off_image_crop_pads_without_wrapping(self):
        image=np.full((40,40,3),30,np.uint8);result=context_crop(image,[-10,-10,10,10])
        self.assertEqual(int(result[0,0,0]),238)
        self.assertEqual(int(result[-1,-1,0]),30)


if __name__=='__main__':unittest.main()
