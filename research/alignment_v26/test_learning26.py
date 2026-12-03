from utils26 import *
from train26 import dense_direction
from geometry21 import project
from geometry26 import normalized_mesh,render,crop,ref_camera,template
import unittest

class LearningChecks(unittest.TestCase):
 def test_dense_loss_prefers_correct_location_and_has_gradient(self):
  torch.manual_seed(7);a=torch.eye(16).reshape(16,4,4)[None].requires_grad_();xy=torch.tensor([[[0.,0.],[223.,223.]]]);mask=torch.ones(1,224,224)
  good=dense_direction(a,a,xy,xy,mask);wrong=dense_direction(a,a,xy,xy.flip(1),mask)
  self.assertLess(float(good.detach()),float(wrong.detach()));wrong.backward();self.assertTrue(torch.isfinite(a.grad).all());self.assertGreater(float(a.grad.abs().sum()),0)
 def test_empty_target_mask_is_finite(self):
  a=F.normalize(torch.randn(1,8,4,4),dim=1).requires_grad_();xy=torch.tensor([[[100.,100.]]]);loss=dense_direction(a,a,xy,xy,torch.zeros(1,224,224));self.assertEqual(float(loss.detach()),0);loss.backward();self.assertTrue(torch.isfinite(a.grad).all())
 def test_no_cross_object_overlap(self):
  from prepare26 import selection
  rows,ids=selection();groups={s:{rows[i]['sequence'] for i in ids if rows[i]['split']==s} for s in ['train','dev']};self.assertFalse(groups['train']&groups['dev']);self.assertEqual(len(groups['train']),100);self.assertEqual(len(groups['dev']),20)

if __name__=='__main__':unittest.main()
