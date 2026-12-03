import builtins,io,os
def install():
 state={'blocked_attempts':0,'scope':'Python open/io.open for MobileBrick GT, not OS sandbox'}
 def wrap(original):
  def guarded(path,*args,**kwargs):
   if not isinstance(path,int):
    try:name=os.fspath(path).replace('\\','/').lower()
    except TypeError:name=''
    if '/public/mobilebrick/' in name and any(p in name for p in ['/mask/','/pose/','/intrinsic/','/gt_depth/']):state['blocked_attempts']+=1;raise RuntimeError('Query GT blocked')
   return original(path,*args,**kwargs)
  return guarded
 builtins.open=wrap(builtins.open);io.open=wrap(io.open);return state
