import unittest
from common49 import *


class ContextCropContracts(unittest.TestCase):
    def test_runtime_resolution_matches_development_and_keeps_mask_geometry(self):
        image=np.zeros((1440,1920,3),np.uint8);image[300:900,600:1200]=[80,120,200]
        mask=np.zeros((1440,1920),bool);mask[300:900,600:1200]=True
        rgb,resized=runtime_resolution(image,mask)
        self.assertEqual(rgb.shape,(480,640,3));self.assertEqual(resized.shape,(480,640))
        expected_rgb=cv2.resize(image,(640,480))
        expected_mask=cv2.resize(mask.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST)>0
        self.assertTrue(np.array_equal(rgb,expected_rgb));self.assertTrue(np.array_equal(resized,expected_mask))
        yy,xx=np.where(resized);self.assertEqual([xx.min(),yy.min(),xx.max()+1,yy.max()+1],[200,100,400,300])

    def test_proposal_shim_reuses_original_source_and_cache_root(self):
        import proposals49 as shared
        self.assertEqual(shared.verify_shared_source(),shared.SHARED_SOURCE_SHA256)
        self.assertEqual(shared._MODULE.HERE,RESEARCH/'proposals_v49')
        self.assertEqual(shared.ProposalGenerator.__module__,'proposals49_shared_for_native640')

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
