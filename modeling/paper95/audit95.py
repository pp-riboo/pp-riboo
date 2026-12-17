from pathlib import Path
import sys,numpy as np,cv2,io,gzip,json,struct
from scipy.spatial.transform import Rotation as Rot
A,D=map(Path,sys.argv[1:3])
def read(f):return json.loads(f.read_bytes())
def asset(k):
 p=A/'Fold93'/(k+'.json')
 return read(p if p.exists() else A/'Origami39'/(k+'.json'))
def get(s):
 polys=[]
 if 'body' in s:
  raw=io.BytesIO(gzip.decompress((A/'Fold87'/(s['body']+'.bytes')).read_bytes()))
  magic,n,t=struct.unpack('<iii',raw.read(12))
  for i in range(n):
   m,=struct.unpack('<i',raw.read(4))
   polys.append(np.frombuffer(raw.read(12*m*t),'<f4').reshape(t,m,3))
  yaw,pitch=s['yaw'],s['pitch']
  v=np.concatenate(polys,axis=1).reshape(-1,3);c=(v.min(0)+v.max(0))/2
 else:
  name=s['model_key'];a=asset(name);p=np.array(a['axis_from']);axis=a['axis_to']-p;axis/=np.linalg.norm(axis)
  mv=np.vstack([np.array(f['vertices']).reshape(-1,3)for f in a['faces'] if f['moving']])
  angle=a['angle']
  if abs(angle)==180:
   side=np.cross(axis,mv-p)[:,2]
   if abs(side).max()>0:angle=-180*np.sign(side[np.argmax(abs(side))])
  rot=Rot.from_rotvec(np.linspace(0,np.radians(angle),49)[:,None]*axis).as_matrix()
  for f in a['faces']:
   poly=np.array(f['vertices']).reshape(-1,3)
   polys.append((poly-p)@rot.transpose(0,2,1)+p if f['moving'] else np.tile(poly,(49,1,1)))
  yaw=70 if name in ['paper-plane-06','paper-plane-07'] else 60 if name=='paper-stand-03' else 0
  pitch=32 if yaw==60 else 10
  v=np.concatenate(polys,axis=1).reshape(-1,3);r=Rot.from_euler('YX',[yaw,pitch],degrees=True)
  w=r.inv().apply(v);c=r.apply((w.min(0)+w.max(0))/2)
 d=max(.06,np.linalg.norm(v-c,axis=1).max()*2.11)
 return polys,c,d,Rot.from_euler('YX',[yaw,pitch],degrees=True)
def mask(seq,idx,cam=None,aff=None):
 img=np.zeros((360,360),np.uint8)
 for f in seq:
  p=f[idx]
  if aff is not None:p=p@aff[0].T+aff[1]
  if cam is None:q=p[:,:2]*850
  else:
   c,d,r=cam;x,y,z=r.inv().apply(p-c).T;q=np.c_[x,y]*180*np.sqrt(3)/(d+z[:,None])
  cv2.fillPoly(img,[np.int32(np.round(180+q*[1,-1]))],1)
 return img
def iou(a,b):return round((a&b).sum()/(a|b).sum(),3)
def books():
 yield from read(A/'Fold91.json')['items']+read(A/'Fold87/Book.bytes')['items']
 for e in read(A/'catalog39.json')['items']+read(A/'Workshop/folds.json')['items']:
  if e['destination']=='paper':yield asset(e['id'])
def audit():
 out={}
 for b in books():
  pairs=[];q=None
  for i,s in enumerate(b['steps']):
   p,*cam=get(s)
   if i:
    pairs.append([iou(mask(q,-1),mask(p,0)),iou(mask(q,-1,prev),mask(p,0,cam)),iou(mask(q,-1,prev),mask(p,0,prev))])
   q,prev=p,cam
  out[b['id']]=pairs
  print(b['id'],len(pairs)+1,' '.join(str(i+1)+'='+str(round(a*100))for i,(a,b1,c)in enumerate(pairs) if min(a,c)<.91))
 (D/'audit.json').write_text(json.dumps(out))
if __name__=='__main__':audit()
