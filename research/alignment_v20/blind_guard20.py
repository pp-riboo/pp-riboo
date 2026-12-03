"""Prevent Python file reads of query GT during blind evaluation."""
import builtins,io,os

def install():
 original_builtin=builtins.open;original_io=io.open;state={'blocked_attempts':0,'scope':'Python open/io.open, supplied meshes allowed; not an OS sandbox'}
 def forbidden(path):
  if isinstance(path,int):return False
  try:name=os.fspath(path).replace('\\','/').lower()
  except TypeError:return False
  return '/public/mobilebrick/' in name and any(part in name for part in ['/mask/','/pose/','/intrinsic/'])
 def wrap(original):
  def guarded(path,*args,**kwargs):
   if forbidden(path):state['blocked_attempts']+=1;raise RuntimeError('Query ground-truth file access blocked during blind inference')
   return original(path,*args,**kwargs)
  return guarded
 builtins.open=wrap(original_builtin);io.open=wrap(original_io);return state
