import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[2]).resolve()))
import audit95 as m
import numpy as np
from scipy.spatial.transform import Slerp,Rotation
D=m.D
def scan(res,live):
 m.A=res
 out=[]
 for obj in m.books():
  last=None
  for i,s in enumerate(obj['steps']):
   ps,*camera=m.get(s)
   if last:
    src,*prev=last
    cut=bool(s.get('cut') or obj['steps'][i-1].get('cut') or s.get('join'))and live
    a=m.mask(src,-1,prev)
    b=m.mask(ps,0,camera)
    def gap(a,b):return np.count_nonzero(a!=b)/max(1,np.count_nonzero((a>0)|(b>0)))
    jump=gap(a,b)
    peak=jump
    if live:
     if cut:
      # For a dissolve, use the maximum alpha step at 30 FPS.
      peak=jump*1.5/(.58*30)
     else:
      mix=Slerp([0,1],Rotation.concatenate([prev[2],camera[2]]))
      before=a;peak=0
      for t in np.linspace(0,1,15):
       u=t*t*(3-2*t)
       c,d,q=prev[0]*(1-u)+camera[0]*u,prev[1]*(1-u)+camera[1]*u,mix(u)
       x,y,z=q.inv().apply(np.vstack([f[0]for f in ps])-c).T
       assert (np.maximum(abs(x),abs(y)) < (d+z)/math.sqrt(3)).all(),(obj['id'],i)
       after=m.mask(ps,0,(c,d,q))
       peak=max(peak,gap(before,after));before=after
    out.append(dict(key=obj['id'],name=obj['title'],after=i,cut=cut,jump=jump,peak=peak))
   last=(ps,*camera)
 return out
a=scan(Path('tmp/u104/Assets/Yaneodo/Resources'),False)
b=scan(Path(sys.argv[1]),True)
assert len(a)==len(b)==267
print('joins',len(b),'detail',sum(t['cut']for t in b))
for group in [a,b]:
 print(np.mean([x['peak']for x in group]),np.mean([x['jump']for x in group]))
 print(sorted([(round(x['peak'],3),x['key'],x['after'])for x in group],reverse=True)[:7])
(D/'compare95.json').write_text(json.dumps([a,b],ensure_ascii=False,indent=1),'utf8')
