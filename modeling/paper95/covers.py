import sys,json,struct,gzip,io
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from pathlib import Path
from PIL import Image, ImageDraw
A=Path(sys.argv[1]); C=A/'PaperCovers91';C.mkdir(exist_ok=True)
read=lambda f:json.loads((A/f).read_bytes())
def poses():
 for b in read('Fold91.json')['items']+read('Fold87/Book.bytes')['items']:
  s=b['steps'][-1]
  data=io.BytesIO(gzip.decompress((A/('Fold87/'+s['body']+'.bytes')).read_bytes()))
  _,n,t=struct.unpack('<iii',data.read(12));faces=[]
  for j in range(n):
   m=struct.unpack('<i',data.read(4))[0]
   q=np.frombuffer(data.read(m*t*12),'<f4').reshape(t,m,3)[-1]
   faces.append((q,s.get('tones',[0]*n)[j],j))
  yield b['id'],np.array(list(bytes.fromhex(b['color']))),faces,s['pitch'],s['yaw']
 for e in read('catalog39.json')['items']+read('Workshop/folds.json')['items']:
  if e['category']!='origami':continue
  key=e['id'];u=read('Origami39/'+key+'.json')['steps'][-1]['model_key']
  b=read(('Fold93/' if (A/'Fold93'/(u+'.json')).exists() else 'Origami39/')+u+'.json');p=np.array(b['axis_from']);a=b['axis_to']-p
  rot=Rotation.from_rotvec(a/np.linalg.norm(a)*np.radians(b['angle']))
  faces=[]
  for j,f in enumerate(b['faces']):
   q=np.array(f['vertices']).reshape(-1,3)
   if f['moving']:q=p+rot.apply(q-p)
   faces.append((q,-2 if f.get("ink") else 0,-j+(len(b['faces'])+1 if f['moving']and abs(b['angle'])>150 else 0)))
  yield key,np.array(b['color'])*255,faces,32 if key=='paper-stand' else 10,70 if key=='paper-plane' else 60 if key=='paper-stand' else 0
def render(key,color,faces,pitch,yaw):
 rot=Rotation.from_euler('YX',[yaw,pitch],degrees=True).inv()
 allq=rot.apply(np.vstack([p for p,_,_ in faces]));mid=(allq.max(0)+allq.min(0))/2
 W,H=1152,896
 scale=min(np.array([W-130,H-122])/np.maximum(np.ptp(allq,axis=0)[:2],1e-9))
 out=np.zeros((H,W,4),np.uint8);depth=np.full((H,W),np.inf)
 for points,tone,j in faces:
  q=(rot.apply(points)-mid)*scale
  q[:,0]+=W/2;q[:,1]=H/2-q[:,1];q[:,2]-=j*.001
  for i in range(1,len(q)-1):
   a,b,c=q[[0,i,i+1]];n=np.cross(b-a,c-a)
   if abs(n[2])<.01:continue
   n/=np.linalg.norm(n)
   x,y,w,h=cv2.boundingRect(np.float32([a[:2],b[:2],c[:2]]))
   Y,X=np.ogrid[y:y+h,x:x+w];Z=a[2]-((X-a[0])*n[0]+(Y-a[1])*n[1])/n[2]
   z=depth[y:y+h,x:x+w];mat=out[y:y+h,x:x+w]
   mask=np.zeros((h,w),np.uint8)
   cv2.fillConvexPoly(mask,np.int32(np.round(np.array([a,b,c])[:,:2]-[x,y])),1)
   use=(mask>0)&(Z<z+.00001)
   z[use]=Z[use]
   lit=.71+.29*abs(n@np.array([.33,.52,.79]))
   base=color*max(1 if tone==0 else tone,0)
   if tone==-1:base=.32*color+170
   if tone==-2:base=np.array([26,33,56])
   if tone==0 and ((n[2]<0)==key.startswith('paper-')):base=.42*color+143
   edge=np.zeros_like(mask)
   for u,v,keep in [(a,b,i==1),(b,c,True),(a,c,i==len(q)-2)]:
    if keep:cv2.line(edge,tuple(np.rint(u[:2]-[x,y]).astype(int)),tuple(np.rint(v[:2]-[x,y]).astype(int)),255,6,cv2.LINE_AA)
   yy,xx=np.nonzero(use)
   shade=lit+.13*(.5-(yy+y)/H)+.045*(.5-(xx+x)/W)
   rgb=base*shade[:,None];stroke=edge[use,None]/255*.61
   mat[use,:3]=np.clip(rgb*(1-stroke)+stroke*[29,42,65],0,255)
   mat[use,3]=255
 img=Image.fromarray(out)
 return img.resize((432,336),Image.Resampling.LANCZOS)
sheet=Image.new('RGB',(960,9*155),'#f4f7fb');d=ImageDraw.Draw(sheet)
for j,args in enumerate(poses()):
 img=render(*args);img.save(C/(args[0]+'.png'))
 img.thumbnail((168,126));x=(j%5)*192;y=j//5*155
 sheet.paste(img,(x+12,y+6),img);d.text((x+96,y+142),args[0],fill='#1a3044',anchor='mm',font_size=14)
sheet.save(Path(sys.argv[2])/'preview.png')
