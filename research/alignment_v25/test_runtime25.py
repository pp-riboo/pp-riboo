"""Memory-lifetime regression checks without evaluation images or CUDA allocation."""
import gc
import unittest
import warnings
import ast
from pathlib import Path
from unittest.mock import patch
import runtime25 as runtime
from utils25 import np,torch

class RendererRuntime(unittest.TestCase):
 def test_only_lifetime_statement_changes(self):
  root=Path(__file__).resolve().parent
  old=next(n for n in ast.parse((root/'geometry25.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='render')
  new=next(n for n in ast.parse((root/'render_runtime25.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='render_without_cycles')
  removed=[n for n in new.body if isinstance(n,ast.Delete)]
  self.assertEqual(len(removed),1);self.assertEqual(ast.dump(removed[0]),ast.dump(ast.parse('del process').body[0]))
  new.name='render';new.body=[n for n in new.body if not isinstance(n,ast.Delete)]
  self.assertEqual(ast.dump(old),ast.dump(new))

 def setUp(self):
  self.patches=[]
  for name in ['tensor','full','zeros','arange']:
   original=getattr(torch,name)
   def on_cpu(*args,_original=original,**kwargs):
    if kwargs.get('device')=='cuda':kwargs['device']='cpu'
    return _original(*args,**kwargs)
   p=patch.object(torch,name,on_cpu);p.start();self.patches.append(p)
  self.mesh={'vertices':np.array([[-.3,-.3,1.],[.3,-.3,1.4],[0,.3,1.]]),'faces':np.array([[0,1,2]]),'colors':np.array([[255,0,0],[0,255,0],[0,0,255]])}
  self.args=(self.mesh,np.eye(3),np.zeros(3),np.array([[20,1,12],[0,20,12],[0,0,1]]),24)

 def tearDown(self):
  for p in reversed(self.patches):p.stop()
  gc.enable();gc.collect()

 def tensor_count(self):
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   return sum(isinstance(o,torch.Tensor) for o in gc.get_objects())

 def test_rgb_mask_surface_unchanged(self):
  expected=runtime.ORIGINAL_RENDER(*self.args)
  actual=runtime.bounded_render(*self.args)
  for a,b in zip(expected,actual):np.testing.assert_array_equal(a,b)

 def test_temporaries_do_not_accumulate(self):
  runtime.bounded_render(*self.args);gc.collect();before=self.tensor_count();gc.disable()
  for _ in range(10):runtime.bounded_render(*self.args)
  self.assertEqual(self.tensor_count(),before)

if __name__=='__main__':unittest.main()
