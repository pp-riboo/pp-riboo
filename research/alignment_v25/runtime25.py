"""Memory-only runtime overlay. Original renderer math and frozen files stay intact."""
from utils25 import *
import gc
import geometry25
from render_runtime25 import render_without_cycles

ORIGINAL_RENDER=geometry25.render

def bounded_render(*args,**kwargs):
 # The extra `del process` clears its self-referential cell after rasterization.
 # All arithmetic is identical to the frozen renderer; no global GC per view.
 return render_without_cycles(*args,**kwargs)

def install_cleanup():
 gc.collect()
 geometry25.render=bounded_render
 geometry25.install()

def check_runtime():
 lock=read(ROOT/'results/runtime-frozen.json')
 assert sha(ROOT/'results/frozen.json')==lock['parent_frozen_sha256']
 for name,digest in lock['sources'].items():assert sha(ROOT/name)==digest
 assert sha(ROOT/'results/runtime-equivalence.json')==lock['equivalence_sha256']
 return lock

def main():
 check_runtime();mode=sys.argv.pop(1);install_cleanup()
 if mode=='evaluate':
  import evaluate25
  evaluate25.main()
 elif mode=='predict':
  import predict25
  predict25.main()
 else:raise ValueError('Use evaluate or predict')

if __name__=='__main__':main()
