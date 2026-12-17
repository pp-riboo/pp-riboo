from pathlib import Path
import numpy as np,json,struct,io,sys,gzip,math
from scipy.spatial.transform import Rotation
A=Path(sys.argv[1]);D=Path(sys.argv[2]);F=A/'Fold87'
read=lambda f:json.loads(f.read_bytes())
book=read(D/'oldbook.json')
def p(x,y,z=0):return np.array([x,y,z],float)
O=p(0,0);Y=p(0,1);X=p(1,0);B=-Y;Z=p(0,0,1)
L=p(-.5,-.5);H=p(.5,-.5)
def rot(poly,a,b,angle):
 if abs(angle)<1e-9:return np.array(poly)
 return a+Rotation.from_rotvec((b-a)/np.linalg.norm(b-a)*math.radians(angle)).apply(np.array(poly)-a)
def apply(g,a,b,ang):return [(c,rot(v,a,b,ang))for c,v in g]
def flat(g):return [(c,np.array(x))for c,x in g]
def window(t,start,end):return min(1,max(0,(t-start)/(end-start)))
def crease(t):return 1-abs(1-2*t)
def emit(key,title,tip,ref,fn,scale=98,pitch=8,yaw=-6):
 seq=[fn(i/64)for i in range(65)]
 raw=bytearray(struct.pack('<iii',0x41373846,len(seq[0]),65))
 assert 0<len(seq[0])<=128
 for panel in zip(*seq,strict=True):
  q=np.stack([a for _,a in panel])*scale*.001
  assert np.isfinite(q).all()
  d=np.linalg.norm(q[:,:,None]-q[:,None,:],axis=-1)
  assert np.max(abs(d-d[0]))<.000001,(key,np.max(abs(d-d[0])))
  raw.extend(struct.pack('<i',q.shape[1]));raw.extend(q.astype('<f4').tobytes())
 k='p94-'+key;(F/(k+'.bytes')).write_bytes(gzip.compress(raw,mtime=0))
 return dict(title=title,tip=tip,description='도안 '+ref+'번' if ref else '정사각형 색종이',body=k,tones=[c for c,v in seq[0]],pitch=pitch,yaw=yaw)
# Two triangular sheets stay hinged at the spine while the far corner travels
# on the intersection of two constant-radius constraints, never stretching.
def squash(t):
 a=np.pi*t;u=np.cos(a/2);s=np.sin(a/2)
 x=2*u*u/(2*u*u+s*s)
 tip=p(x,x-1,-2*u*s/(2*u*u+s*s))
 m=p(.5*np.cos(a),-.5,-.5*np.sin(a))
 return flat([(.89,[O,H,tip]),(.95,[O,H,B]),(1.11,[O,m,tip]),(1.04,[O,m,B])])
def common():
 a=[]
 def add(k,title,tip,ref,fn):a.append(emit('base'+str(k),title,tip,ref,fn))
 right=flat([(.88,[O,X,B]),(.96,[O,X,B])]);left=flat([(1.04,[O,-X,B]),(1.09,[O,-X,B])])
 add(1,'위 꼭짓점 내리기','마름모로 놓고 위 꼭짓점을 아래에 맞춰요. 긴 변이 위로 오도록 눌러요.','1',lambda t:flat([(.93,[-X,X,B]),(1.02,rot([-X,X,Y],O,X,-180*t))]))
 add(2,'왼쪽을 오른쪽으로','왼쪽 끝을 오른쪽 끝에 포개요. 가운데 세로선이 주머니의 축이 돼요.','2',lambda t:right+apply(left,O,Y,-180*t))
 add(3,'앞 주머니 열기','아랫점을 잡고 맨 앞의 오른쪽 귀를 왼쪽으로 벌려요. 안쪽 공간에 손가락을 넣어요.','3',lambda t:right+squash(.5*t))
 add(4,'가운데 맞춰 누르기','벌린 주머니의 접힌 선을 아래 꼭짓점에 맞춰요. 양옆을 동시에 눌러 네모를 만들어요.','4',lambda t:right+squash(.5+.5*t))
 turned=apply(squash(1),O,Y,180)
 add(5,'종이 전체 뒤집기','아래 꼭짓점이 그대로 아래에 오게 좌우로 뒤집어요. 왼쪽에 접지 않은 삼각형이 보여요.','5',lambda t:apply(right+squash(1),O,Y,180*t))
 add(6,'뒤 주머니도 펴기','왼쪽 삼각형을 벌리고 세로선이 중앙에 오도록 눌러요. 열린 네 귀는 아래를 향해요.','6',lambda t:turned+[(c,v*[-1,1,1])for c,v in squash(t)])
 return a
Q=p(-1+2**-.5,-1+2**-.5);S=Q*[-1,1,1]
def petal(side=0,top=0,up=0):
 # Side tucks nest behind the raised centre flap.
 l=rot([L],B,Q,180*(up-side))[0];r=rot([H],B,S,-180*(up-side))[0]
 return [(1.13,rot([O,Q,S],Q,S,-180*top))]+apply([(.84,[Q,l,B]),(.87,[B,r,S]),(1.04,[Q,B,S])],Q,S,180*up)
def bird(base,scorpion=False):
 out=list(base)
 back=flat([(.7,[O,L,B,H])])
 def add(k,title,tip,ref,fn):out.append(emit(('s' if scorpion else 'b')+str(k),title,tip,ref,fn))
 add(7,'양쪽 빗금 만들기','맨 앞장만 잡아요. 아래 두 변을 세로선에 맞춰 꾹 눌렀다가 양쪽을 다시 펴요.','7',lambda t:back+petal(side=crease(t)))
 add(8,'위쪽에 가로선 잡기','두 빗금의 윗끝을 잇는 선으로 위 삼각형을 내렸다 펴요. 다음 동작의 기준선이에요.','7',lambda t:back+petal(top=crease(t)))
 add(9,'아래 한 겹 들어 올리기','가로선 위를 누른 채 아래 꼭짓점 한 장을 들어요. 양옆은 안쪽으로 오므려요.','8',lambda t:back+petal(up=.5*t))
 add(10,'양옆을 접어 넣기','양쪽 빗금을 안으로 밀고 아래 꼭짓점을 위로 끝까지 올려 납작하게 펴요.','9',lambda t:back+petal(up=.5+.5*t))
 add(11,'반대 면으로 뒤집기','길게 올라온 끝은 위를 향해요. 종이를 좌우로 뒤집어 아직 네모인 쪽을 보세요.','10',lambda t:apply(back+petal(up=1),O,Y,180*t))
 rear=apply(petal(up=1),O,Y,180)
 inner=flat([(.88,[B,Q,(Q+S)/2]),(.95,[B,(Q+S)/2,S])])
 add(12,'뒷장에 접는 선 만들기','뒷장의 양쪽 아래 변을 중앙선에 댔다 펴요. 위 삼각형도 접었다 펴요.','11',lambda t:rear+inner+petal(side=crease(window(t,0,.55)),top=crease(window(t,.55,1))))
 add(13,'뒷장도 꽃잎처럼 올리기','한 겹을 위로 들면서 왼쪽과 오른쪽 모서리를 안으로 넣어요. 길쭉한 마름모가 돼요.','12' if scorpion else '11',lambda t:rear+inner+petal(up=t))
 if scorpion:
  add(14,'윗장을 뒤로 넘기기','가운데 긴 장을 뒤로 보내고 양쪽으로 꺼낼 두 모서리를 남겨요.','13',lambda t:rear+inner+apply(petal(up=1),Q,S,180*t))
 else:
  def narrow(t):
   mid=(Q+S)/2;v=[]
   for j,side in enumerate([-1,1]):
    corner=Q if side<0 else S
    # Bisect the angle between the lower edge and vertical.
    r=np.linalg.norm(corner-B)/np.linalg.norm(mid-B)
    m=(corner+mid*r)/(1+r)
    v.append((.94,[B,mid,m]))
    v.append((1.1,rot([B,corner,m],B,m,side*180*t)))
   return v
  wing=rear+petal(up=1)
  add(14,'앞면의 아래 두 변 좁히기','두 갈래가 아래로 오게 잡아요. 앞장의 두 바깥 변을 가운데 세로선에 맞춰요.','12',lambda t:wing+inner+narrow(t))
  add(15,'뒤집어서 같은 폭으로 접기','좌우로 뒤집은 뒤 뒤쪽의 양옆도 가운데 선에 맞춰요. 두 긴 끝은 붙이지 않아요.','12',lambda t:apply(wing+narrow(1),O,Y,180*window(t,0,.35))+narrow(window(t,.35,1)) if t>=.35 else apply(wing+narrow(1)+apply(narrow(0),O,Y,180),O,Y,180*t/.35))
 return out

sys.path.insert(0,str(D.resolve()))
import base94 as lib
def fishbase():
 out=[]
 def add(k,title,tip,ref,f):out.append(emit('fish'+str(k),title,tip,ref,f,70))
 root=lib.R
 add(1,'가로 중심선 만들기','마름모의 위아래 꼭짓점을 포개서 접었다 펴요. 긴 가로선이 기준이에요.','1',lambda t:flat([(.91,[-X*root,X*root,B*root]),(1.1,rot([-X*root,X*root,Y*root],O,X,-180*crease(t)))]))
 def sides(t,sign):
  g=[]
  for side in [-1,1]:
   corner=p(0,side*root);end=X*root*sign

   # Split the half-sheet along the line bisecting the long edge.
   mid=p(-sign*(2-root),side*2*(root-1))
   g=[*g,(.91,[-end,end,mid]),(1.09,rot([mid,end,corner],mid,end,-sign*side*180*crease(t)))]
  return flat(g)
 # The long crease through the tip and Q hits the opposite edge at (±.5858,±.8284).
 add(2,'오른쪽 두 변에 빗금 잡기','오른쪽의 두 빗변을 가로선에 모아 눌렀다가 펴요. 다음 선을 잡기 위해 먼저 펼쳐 보여요.','2',lambda t:sides(t,1))
 add(3,'왼쪽도 중심에 맞추기','왼쪽 위와 아래의 빗변도 같은 선까지 접었다 펴요. 양쪽 접는 선이 만나는 곳을 찾아요.','3',lambda t:sides(t,-1))
 def pocket(top,bottom,close=0):
  g=[]
  for s,amount in [(1,top),(-1,bottom)]:
   for j,poly in enumerate(lib.ear(math.pi*amount,s)):
    u=poly[:,[1,0,2]]*[-1,1,1]
    if s==1:u=rot(u,O,X,-180*close)
    g.append(([.92,1.01,1.14,.84][j],u))
  return g
 add(4,'위 주머니 열기','위 꼭짓점을 가운데로 보내면서 두 빗금을 집어 올려요. 작은 삼각형이 들리도록 안쪽을 벌려요.','4',lambda t:pocket(.65*t,0))
 add(5,'위 삼각형 눌러 펴기','주머니 안쪽 모서리를 중심선에 맞추고 위에서 아래로 눌러요.','5',lambda t:pocket(.65+.35*t,0))
 add(6,'아래 주머니도 만들기','아래쪽도 두 빗금을 모아 작은 삼각형을 펴요. 위쪽과 아래쪽 끝이 중심선 위에서 만나게 해요.','4–5',lambda t:pocket(1,t))
 add(7,'중심선을 따라 반 접기','두 삼각형이 겹치도록 위쪽 절반을 아래로 내려요. 가로로 놓은 채 다음 모양을 살펴보세요.','6',lambda t:pocket(1,1,t))
 return out
def folded(base,n,h,fraction,layer=.97):
 unit=np.array(n,dtype=float);h=h/np.linalg.norm(unit);unit=unit/np.linalg.norm(unit)
 normal=p(*unit);mid=normal*h;end=mid+p(-unit[1],unit[0])
 aa=[];bb=[]
 for c,poly in base:
  a,b=lib.split(np.array(poly),normal,h)
  if a is not None:aa.append((c,a))
  if b is not None:bb.append((layer,b))
 assert aa and bb
 return aa+apply(bb[::-1],mid,end,180*fraction)
def extras(name):
 out=[]
 def add(k,title,tip,fn,scale=72):out.append(emit(name+str(k),title,tip,'',fn,scale))
 if name=='rabbit':
  tri=flat([(.94,[-X*lib.R,X*lib.R,Y*lib.R])])
  add(1,'귀를 맞출 중심선 잡기','삼각형의 좌우 끝을 포갔다 펴요. 양쪽 귀를 세울 때 이 선을 기준으로 삼아요.',lambda t:folded(tri,(1,0),0,crease(t)))
  add(2,'밑변 한 단 올리기','삼각형 밑변을 위로 한 마디만큼 올려요. 긴 띠의 양쪽 끝이 나중에 귀가 돼요.',lambda t:folded(tri,(0,-1),-.18,t,1.13))
 if name in ['box','lotus']:
  g=flat([(.92,[O,-X,Y]),(.99,[O,Y,X]),(1.06,[O,X,-Y]),(.95,[O,-Y,-X])])
  if name=='lotus':
   for turn in range(3):
    if turn==2:
     add('rev','꽃판 뒤집기','지금까지 접은 네 귀가 바닥으로 가도록 좌우로 뒤집어요.',lambda t:apply(g,O,Y,180*t),142)
     g=apply(g,O,Y,180)
    normals=[(1,0),(-1,0),(0,1),(0,-1)] if turn%2==0 else [(1,1),(-1,-1),(1,-1),(-1,1)]
    for i,n in enumerate(normals):
     height=.25 if turn==2 else .5
     fn=lambda t:folded(g,n,height,t,.91+.05*i)
     add(str(turn)+'-'+str(i),['두 번째','세 번째','뒷면'][turn]+' 방석접기 '+str(i+1)+'/4','이번 모서리의 끝을 정확히 가운데로 보내요. 이웃한 모서리와 겹치지 않게 맞춰요.',fn,[80,105,145][turn])
     g=fn(1)
  else:
   for i,n in enumerate([(1,1),(-1,-1),(-1,1),(1,-1)]):
    add(i,'벽이 될 주름 '+str(i+1)+'/4','각 변을 중심선까지 접어 꾹 눌렀다가 펴요. 네 주름으로 정사각형 바닥의 위치를 정해요.',lambda t:folded(g,n,.5,crease(t),1.13))
   add('ends','마주 보는 귀 열기','가운데로 모인 네 귀 중 마주 보는 두 장만 다시 열어요. 나머지 두 귀는 접힌 채로 두세요.',lambda t:g+apply(g[0:1],-X,Y,180*t)+apply(g[2:3],X,-Y,180*t)+[g[1],g[3]])
 if name=='spinner':
  g=flat([(.98,[p(-1,-1),p(1,-1),p(1,1),p(-1,1)])])
  for i,n in enumerate([(1,0),(-1,0),(0,1),(0,-1)]):
   add(i,'격자 주름 '+str(i+1)+'/4','펴 놓은 정사각형의 변을 가운데까지 접었다 펴요. 네 방향에서 반복해 가로세로 네 칸으로 나눠요.',lambda t:folded(g,n,.5,crease(t),1.12))

 if name in ['turtle','bill']:
  g=flat([(.99,[-X,-Y,X,Y])])
  def do(i,n,h,title,tip,mode=False,layer=1.1):
   nonlocal g
   fn=lambda t:folded(g,n,h,crease(t) if mode else t,layer)
   add(i,title,tip,fn,88);g=fn(1)
  do(1,(1,0),0,'세로 중심선 표시','왼쪽과 오른쪽 끝을 맞대고 세로선을 눌렀다가 펴요.',True)
  do(2,(0,1),0,'가로 중심선 표시','위아래 끝을 포개고 다시 펴요. 두 선의 교차점이 중심이에요.',True)
  if name=='turtle':
   do(3,(-1,0),.5,'왼쪽 귀 모으기','왼쪽 꼭짓점을 두 접는 선이 만나는 곳까지 올려요.',layer=-1)
   do(4,(1,0),.5,'오른쪽 귀 모으기','오른쪽 꼭짓점도 중심까지 접어 양 끝이 맞닿도록 눌러요.',layer=-1)
   do(5,(0,1),.5,'머리 쪽 삼각형 내리기','위 꼭짓점을 가운데로 내려 접어요. 위쪽의 평평한 선은 목이 될 자리예요.',layer=.83)
   do(6,(0,-1),.5,'꼬리 쪽 올리기','아래 삼각형도 중심까지 올려 네모가 되도록 접어요.',layer=.79)
  else:
   do(3,(1,0),.5,'부리 쪽 모서리 모으기','오른쪽 귀를 중심점에 맞춰요. 연한 색이 보이는 쪽이 부리예요.',layer=-1)
   add('turn','종이 뒤집기','접은 삼각형이 뒤로 가게 위아래로 뒤집어요. 접힌 변은 오른쪽에 두세요.',lambda t:apply(g,O,X,180*t),88)
   g=apply(g,O,X,180)
   do(4,(1,0),.28,'부리 밑단 한 번 더 접기','오른쪽의 짧은 변을 왼쪽으로 한 번 더 넘겨 넓은 부리의 폭을 잡아요.',layer=.82)
   do(5,(0,1),.5,'위쪽 좁히기','위 꼭짓점을 가운데 선까지 내려 접어요.',layer=.9)
   do(6,(0,-1),.5,'아래쪽 좁히기','아랫점도 같은 폭으로 접어 길쭉한 몸통을 만들어요.',layer=1.04)
   do(7,(0,-1),0,'길게 반으로 포개기','긴 가로선을 축으로 아래 절반을 위로 올려 포개요. 두꺼운 끝을 목 쪽으로 향하게 하세요.',layer=.92)
 if name=='lily':
  # Zoom on a folded petal. Repeating the same crease on all four layers avoids pulling them together.
  g=flat([(.95,[B,p(.41,0),Y,p(-.41,0)])])
  add(1,'긴 꽃잎 내리기','앞에 길게 튀어나온 삼각형을 아래쪽으로 내려요. 한 면씩 네 번 반복해요.',lambda t:folded(g,(0,1),0,t,1.12),78)
  g=folded(g,(0,1),0,1)
  add(2,'겹 사이로 면 넘기기','방금 접은 층을 옆으로 넘겨요. 다음 두 동작은 새로 보이는 한 장을 확대했어요.',lambda t:apply(g,O,Y,180*t),78)
  g=flat([(1.,[B,p(.41,0),Y,p(-.41,0)])])
  slope=.41/(math.sqrt(1+.41*.41)+1)
  for i,d in enumerate([-1,1]):
   add(3+i,['왼쪽 줄기 좁히기','오른쪽 줄기 좁히기'][i],'아래쪽 긴 빗변을 중심선까지 좁혀 접어요. 나머지 면도 같은 선으로 맞춰요.',lambda t:folded(g,(d,-slope),slope,t,1.15),78)
   g=folded(g,(d,-slope),slope,1,1.15)
  add(5,'꽃잎 아래에 선 잡기','위쪽 꽃잎을 한 겹씩 벌리기 전에 밑동에 접는 선을 잡았다가 펴요.',lambda t:folded(g,(0,1),.05,crease(t)),78)
 if name=='spinner':
  def wheel(t):
   g=[]
   for i in range(4):
    a=p(-1,1);b=p(1,1)
    side=[(.92+.045*i,[a,b,O])]
    # Hinged corner pockets alternate around a central square.
    blade=[(1.08,[a,b,p(1,2)]),(.88,[b,p(1,2),p(2,1)])]
    flap=apply(blade,a,b,-155*(1-window(t,i*.5,i*.5+1)))
    g+=apply(side+flap,O,Z,90*i)
   return g
  for i in range(3):
   add('wheel'+str(i),['주머니 두 개 열기','바람개비 펼치기','마지막 귀 정리'][i],'격자의 안쪽 선을 잡고 바깥 귀를 차례로 벌려요. 가운데 사각형을 누르면서 같은 방향으로 놓아요.',lambda t:wheel(i+t),42)
  add('flip','바람개비 뒤집기','가운데의 네모가 위에 오도록 종이 전체를 뒤집어요.',lambda t:apply(wheel(3),O,Y,180*t),42)
  g=apply(wheel(3),O,Y,180)
  add('three','한쪽 귀 접어 넣기','한 모서리를 안으로 넘겨요. 남은 세 끝을 잡고 중심을 살짝 오므리세요.',lambda t:folded(g,(1,1),1.5,t,.86),42)

 return out

from sculpt94 import shapes
def cutting(key,ref,title,tip,faces,paths):
 def fn(t):
  g=flat([(1.-.075*i,[p(*v,-i*.5) for v in panel])for i,panel in enumerate(faces)])
  for i,(a,b) in enumerate(paths):
   a=p(*a,-5);b=p(*b,-5);delta=b-a
   u=np.cross(delta,Z);u/=np.linalg.norm(u)
   for j in range(6):
    c=a+delta*j/6;d=c+delta*.1
    g.append((-3,[c-u,c+u,d+u,d-u]))
   x=a+delta*window(t,(i/len(paths)),(i+1)/len(paths))-Z
   g.append((-3,[x+3*p(math.cos(i*math.pi/4),math.sin(i*math.pi/4)) for i in range(8)]))
  return g
 frame=emit(key+'cut',title,tip,ref,fn,1,0,0)
 frame['cut']=True
 return frame
def box94():
 result=[]
 # A continuous net: floor, upright walls, inward turn over the rim and end flaps.
 def net(t):
  g=[(.78,[p(-32,-32,.3),p(32,-32,.3),p(32,32,.3),p(-32,32,.3)])]
  for i in range(4):
   outer=i%2
   def v(x,y):return p(x,y)
   raiseWall=window(t,1 if outer else 0,2 if outer else 1)
   wrap=window(t,2 if i==1 else 3,3 if i==1 else 4)
   wall=[(.88+.065*i,[v(-32,32),v(32,32),v(32,64),v(-32,64)])]
   if outer:
    inner=[(1.1,[v(-32,64),v(32,64),v(32,96),v(-32,96)])]
    flap=apply([(.9+i*.05,[v(-32,96),v(32,96),v(0,128)])],v(-32,96),v(32,96),90*window(wrap,0,.45))
    wall+=apply(inner+flap,v(-32,64),v(32,64),-180*wrap)
   else:g+=apply([(1.07,[v(-32,32),v(32,32),O])],O,Z,i*90)
   wall=apply(wall,v(-32,32),v(32,32),-90*raiseWall)
   g+=apply(wall,O,Z,i*90)
  return g
 for i,(title,tip)in enumerate([
  ('마주 보는 벽 세우기','긴 귀를 좌우로 놓아요. 접힌 두 변을 바닥 주름을 따라 직각으로 일으켜요.'),
  ('양 끝을 위로 올리기','네 모서리의 대각선 주름을 안으로 모아 나머지 두 벽을 세워요. 긴 끝은 위로 남겨요.'),
  ('첫 번째 긴 끝 감싸기','왼쪽 끝의 삼각형을 먼저 구부려요. 벽의 윗선을 넘어 안으로 접고 끝을 바닥 중심에 맞춰요.'),
  ('두 번째 끝을 바닥에 고정','반대편도 위에서 안으로 넘겨요. 바닥의 네 귀가 모이도록 눌러 상자를 마무리해요.')]):
  result.append(emit('masu'+str(i),title,tip,'',lambda t:net(i+t),1,32,-28))
 return result

def steps94(key,old):
 panels,h,pitch,yaw=shapes[key];result=[];done=set()
 if key=='spinner':
  panels=list(panels)+[(.83,np.array([[-17,10,0],[17,10,0],[0,-20,0]],float),())]
 if key=='spinner':
  for j in [0,3,6]:h[j]=(*h[j][:3],-26)
  for j in [1,4,7]:h[j]=(*h[j][:3],50)
 if key=='crane':
  for j,ang in [(1,146),(4,-146)]:h[j]=(*h[j][:3],ang)
 def act(ids,title,tip,ref='',slow=False):
  assert not set(ids)&done
  def fn(t):
   g=[]
   for tone,poly,chain in panels:
    if tone==-2 and len(done)+len(ids)<len(h):continue
    if tone==-1 and key=='frill' and 10 not in ids:continue
    v=poly.copy()
    for j in chain:
     stage,base,axis,deg=h[j]
     if j in done:continue
     r=0
     if j in ids:
      r=window(t,ids.index(j)*.52/max(len(ids)-1,1),ids.index(j)*.52/max(len(ids)-1,1)+.48) if slow and len(ids)>1 else t
     v=rot(v,base,base+axis,deg*(1-r))
    g.append((tone,v))
   return g
  result.append(emit(key+'-'+str(len(result)+1),title,tip,ref,fn,1,pitch,yaw));done.update(ids)
 def cut(*args):result.append(cutting(*args))
 if key=='crane':
  act([1],'왼쪽 끝으로 목 세우기','가늘게 접은 왼쪽 끝을 벌려요. 안쪽을 뒤집으며 위로 당겨 목의 기울기를 맞춰요.','13')
  act([4],'오른쪽 끝으로 꼬리 세우기','반대쪽 긴 끝도 접힌 사이로 뒤집어 올려요. 가운데 넓은 두 장은 남겨 두세요.','13')
  act([2],'부리 안으로 꺾기','목 끝을 살짝 벌려 안쪽으로 눌러요. 부리가 아래쪽으로 향하게 각을 잡아요.','14')
  act([0],'앞 날개 펼치기','몸통 아래를 잡고 가까운 쪽의 넓은 한 장을 앞으로 천천히 내려요.','14')
  act([3],'뒷날개 펼치고 등 다듬기','뒤쪽 날개도 같은 높이로 벌려요. 양쪽 날개 밑동을 잡고 등을 볼록하게 펴요.','14–15')
 elif key=='dragonfly':
  act([0],'왼쪽의 짧은 끝 꺼내기','왼쪽 갈래를 벌려 접힌 사이로 뒤집어 옆으로 빼요. 나중에 머리로 말 부분이에요.','13')
  act([6],'오른쪽 꼬리 펴기','오른쪽 긴 갈래를 가로로 펼쳐요. 넓은 날개 두 겹은 한쪽에 나란히 잡아 주세요.','13')
  cut('dragonfly','14','날개 끝 가위선 확인','어른과 함께 두 겹의 윗끝을 둥글게 다듬고 중앙을 갈라요. 점선은 확대 표시예요. 몸통 앞에서 멈춰요.',[[(-26,-26),(26,-26),(21,40),(0,58),(-21,40)],[(-26,-26),(0,-49),(26,-26)]],[((0,58),(0,-14)),((-21,40),(-4,47)),((21,40),(4,47))])
  act([8,10,12,14],'갈라진 날개 정리','자른 가장자리를 살짝 벌려요. 몸통은 연결하고 날개 끝 네 장만 나뉘었는지 확인해요.','14')
  act([7,9],'앞 날개 두 장 내리기','몸통과 날개가 만나는 가로선을 누르면서 앞의 두 장을 내려요.','15')
  act([11,13],'뒤 날개 맞추기','나머지 두 장도 반대쪽으로 벌려요. 머리와 꼬리가 두 쌍의 날개 사이에 있어요.','15')
  act([5,4,3,2,1],'머리 끝부터 말기','왼쪽 끝을 조금씩 몸통 쪽으로 말아요. 머리 한 바퀴가 둥글게 유지되게 잡아요.','16',True)
  act([15,16],'등 누르고 눈 그리기','가운데 솟은 부분을 눌러 날개 높이를 맞춰요. 둥글게 만 부분에 눈을 그려요.','17–18')
 elif key=='scorpion':
  act([0,6],'양옆 주머니 뒤집기','양쪽 뾰족한 끝을 열고 눌러 집게 팔을 좌우로 꺼내요.','14',True)
  act([1,7],'집게 끝 되접기','두 팔의 중간을 한 번씩 꺾어 집게 끝이 위를 향하도록 맞춰요.','15',True)
  act([12,13],'꼬리 밑동 접기','양옆을 안으로 좁히고 넓은 쪽부터 첫 두 주름을 계단처럼 잡아요.','16–17',True)
  act([14,15,16],'꼬리 끝까지 말아 올리기','남은 가느다란 부분도 차례로 꺾어요. 뒤집어 긴 앞장을 따로 잡아요.','17–18',True)
  cut('scorpion','19','다리 가위선 확인','어른과 함께 앞장 한 겹만 잘라요. 아래 끝에서 중앙으로 올라가고 양옆에서 들어가요. 위는 붙여 둬요.',[[(-34,20),(0,48),(34,20),(20,-4),(-20,-4)],[(-23,11),(23,11),(0,-62)]],[((0,-62),(0,7)),((-19,-2),(0,7)),((19,-2),(0,7))])
  act([2,8],'윗다리 벌리기','꼬리를 뒤로 보내고 잘라 낸 첫 두 갈래를 양옆으로 펼쳐요.','19–20')
  act([4,10],'아랫다리 벌리기','다음 두 갈래를 아래쪽에서 나란히 펼쳐요. 위의 다리와 간격을 남겨요.','20–21')
  act([3,9,5,11],'다리 꺾고 눈 그리기','끝을 위쪽으로 접어 올리고 앞면을 보세요. 집게 사이에 눈 두 개를 그려요.','21–23',True)
 elif key=='deer':
  act([0],'목을 위로 빼기','왼쪽 주머니를 열고 빗금 안으로 접어 위로 세워요. 뾰족한 끝이 머리가 돼요.','7')
  act([1],'머리 꺾고 주둥이 덮기','목 위쪽을 열어 왼쪽으로 꺾어요. 겉장을 덮어 코를 만들고 뿔 자리를 남겨요.','8–9')
  act([2],'앞다리 내리기','가슴의 두 겹을 아래로 접고 위쪽 모서리를 안으로 정리해요.','10–12')
  cut('deer','13','뒷다리 가위선 확인','어른과 함께 몸 뒤쪽의 아래 변에서 사선으로 짧게 잘라요. 위의 등까지 자르지 마세요.',[[(-48,31),(55,-16),(-48,-16)]],[((7,-16),(25,-3))])
  act([3],'엉덩이 덮어 접기','뒤쪽 끝을 아래로 감싸 접어요. 잘라 둔 갈래가 밑으로 나오게 정리해요.','13')
  act([4],'뒷발 끝 꺼내기','숨은 삼각형을 대각선 뒤로 꺾어 뒷다리가 바깥으로 뻗게 해요.','14')
  cut('antler','15–16','뿔을 위한 가위집','어른과 함께 머리 뒤쪽의 작은 끝을 두 번 잘라 세 갈래를 만들어요. 확대 그림에서 밑동은 남겨요.',[[(-28,8),(-50,15),(-34,-4),(24,-12),(25,11)],[(5,-23),(25,-23),(25,42),(5,42)]],[((11,42),(11,11)),((18,42),(18,11))])
  act([5,6,7],'뿔을 세우고 눈 그리기','가른 세 끝을 차례로 세운 뒤 살짝 벌려요. 주둥이 위쪽에 눈을 표시해요.','17–18',True)
 elif key=='frill':
  act([0],'꼬리 뒤로 되접기','오른쪽 긴 귀를 뒤로 접었다가 더 짧게 되접어 꼬리를 빼요. 가로 중심선을 다시 눌러요.','7–9')
  act([2],'뒷다리 접기','꼬리 시작점의 빗금을 앞뒤로 잡고 접힌 부분을 벌려 다리를 내려요.','10–11')
  act([1],'앞다리 꺼내기','반대쪽 주머니도 열어 안쪽으로 뒤집은 다음 작은 끝을 아래로 빼요.','12')
  act([3],'넓은 앞장을 세우기','넓은 쪽을 위로 펼친 뒤 비스듬히 꺾어 목을 세워요.','13–14')
  act([4,6,7],'목도리 왼쪽 펴기','대각선을 눌렀다가 펴고 안쪽으로 손가락을 넣어 왼쪽 겹을 펼쳐요.','15–17')
  act([5,8,9],'반대쪽 겹 덮기','작은 귀를 덮어 접고 남은 면도 뒤로 넘겨요. 목도리를 세로로 벌려 모양을 잡아요.','18–22')
  act([10],'얼굴 빼고 눈 그리기','목도리를 잡고 짧은 주둥이만 앞으로 당겨요. 입을 벌리고 눈을 그려요.','23–25')
 else:
  for stage,s in enumerate(old,1):
   ids=[j for j,m in enumerate(h)if m[0]==stage]
   title=s['title'];tip=s['tip']
   if key=='spinner' and stage==1:tip='윗날개는 그대로 두고 양옆 날개를 아래로 벌려요. 가운데를 살짝 오므려 세 갈래가 같은 간격이 되게 눌러요.'
   if key=='lily' and stage==1:tip='꽃잎접기를 마친 네 면 중 앞뒤 한 쌍을 먼저 펼쳐요.'
   if key=='turtle' and stage==1:tip='위아래로 모아 둔 삼각형의 끝만 바깥으로 되접어요. 머리가 꼬리보다 더 길게 나오게 해요.'
   if key=='bill' and stage==1:tip='가로로 포갠 몸통을 세워서 가느다란 쪽을 아래에 놓아요. 겹이 벌어지지 않도록 꾹 눌러요.'
   if key=='box' and stage==1:tip='이미 잡아 둔 바닥 주름을 따라서 마주 보는 두 벽을 한쪽씩 세워요.'
   if key=='lotus' and stage==1:tip='엄지로 밑을 받치고 뒤쪽 첫 겹을 한 장씩 위로 뒤집어요.'
   if key=='rabbit' and stage==1:tip='올려 둔 띠의 왼쪽 끝을 중앙선에 맞춰 위로 접어요.'

   act(ids,title,tip,'',len(ids)>1)
 assert len(done)==len(h)
 return result
exec((D/'extra95.py').read_text('utf8'))
base=common();standard=bird(base);special=bird(base,True);fish=fishbase()
for obj in book['items']:
 name=obj['id'][5:];old=obj['steps'];pre=[s for s in old if not s.get('tones')]
 tail=[s for s in old if s.get('tones')]
 if name in ['crane','dragonfly']:pre=standard
 elif name=='scorpion':pre=special
 elif name in ['deer','frill']:pre=fish
 elif name=='spinner':pre=pre[:2]+[dict(s)for s in extras(name)[:4]]+spinner95()
 elif name in ['bill','turtle']:pre=extras(name)
 else:pre=pre+extras(name)
 after=rabbit95() if name=='rabbit' else box94() if name=='box' else steps94(name,tail)
 obj['steps']=[dict(s)for s in pre+after]
 adapt95(name,obj['steps'])
 ix=[s for s in old if not s.get('tones')]
 mapping={
  'crane':[0,1,2,3,5,6,7,8,15,17,18],
  'dragonfly':[0,1,2,3,5,6,7,8,15,17,19,21,22],
  'scorpion':[0,1,2,3,5,6,7,8,13,15,16,18,20],
  'deer':[0,1,2,2,3,5,6,8,9,10,13],
  'frill':[0,1,2,2,3,5,6,8,10,11,13],
  'lotus':[0,1,2,3,4,5,6,20,21],
  'box':[0,1,2,3,4,5,6,12,14],
  'spinner':[0,1,2,3,4,6,12,13],
  'bill':[0,2,4,7,9,10],
  'rabbit':[0,1,4,5],
  'lily':[0,1,2,3,4,5,6,7,8,9,15],
  'turtle':[0,1,2,7,8]}
 obj['legacy']=mapping[name]
 print(name,len(old),len(obj['steps']))
(A/'Fold91.json').write_text(json.dumps(book,ensure_ascii=False,indent=1),'utf8')
