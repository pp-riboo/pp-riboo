import numpy as np
book=[];steps={};shapes={}
def begin(key,title,color,keywords,pre):
 global obj,panels,hinges
 obj=dict(id='fold-'+key,title=title,color=color,keywords=keywords,steps=[])
 book.append(obj)
 panels=[];hinges=[]
def pt(v):return np.array((*v,0) if len(v)==2 else v,float)
def face(tone,*p,h=()):
 panels.append((tone,np.stack([pt(v) for v in p]),h))
def hinge(stage,a,b,angle):
 hinges.append((stage,pt(a),pt(b)-pt(a),angle))
 return (len(hinges)-1,)
def turn(p,a,axis,deg):
 return a+Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.radians(deg)).apply(p-a)
def animate(lines,pitch=0,yaw=0):
 shapes[obj["id"][5:]]=(list(panels),list(hinges),pitch,yaw)
def eye(x,y,z,r,h=()):
 face(-2,*[(x+r*np.cos(i*np.pi/4),y+r*np.sin(i*np.pi/4),z)for i in range(8)],h=h)
bl='blintz01 blintz02 blintz03 blintz04 blintz05 blintz06'
begin('crane','종이학','D84254','기본 학 종이학 crane 새 두루미','preliminary01 preliminary02 preliminary03 preliminary04 preliminary05 bird01 bird02 bird03')
for d in [-1,1]:
 a=(-25,-9,0);b=(25,-9,0);c=(0,-14,d*15);peak=(0,10,0)
 face(.92,a,b,c)
 face(1.04,a,c,peak);face(.86,b,c,peak)
 w=hinge(3,a,b,-d*75)
 tip=(-4,12,d*76)
 face(1.08,a,c,tip,h=w);face(.94,c,b,tip,h=w)
 base=(14*d,-10,0);joint=(27*d,-4,0)
 end=(49*d,47 if d<0 else 42,0)
 n=hinge(1,base,(14*d,-10,1),d*34)
 face(.96,base,joint,end,h=n);face(.78,base,end,(41*d,34,-3),h=n)
 if d<0:
  u=(-46,37,0);v=(-49,47,0)
  beak=hinge(2,u,v,155)+n
  face(.86,u,v,(-63,28,-2),h=beak)
animate("""목과 꼬리 올리기|뒷면도 같은 방법으로 꽃잎접기 해요. 아래 두 갈래의 양옆을 가운데로 좁힌 뒤 양 끝을 안쪽으로 뒤집어 올려요.
부리 만들기|한쪽 끝을 살짝 벌리고 끝부분만 아래로 꺾어 안에 넣어요. 반대쪽 꼬리는 뾰족하게 남겨요.
날개 펼치기|양쪽 넓은 날개를 잡고 천천히 벌려요. 몸통을 받치고 날개 뿌리를 살짝 눌러 등을 볼록하게 만들어요.""",42,-5)
begin('bill','넓은 부리 새','6753C6','Hushibiruko 슈빌 넓적부리황새 새 bird','kite01 kite02 kite03')
a=(-43,-53);b=(-34,5);c=(0,27);e=(9,-5)
face(.82,a,b,c);face(1.05,a,c,e)
w=hinge(1,a,c,125)
face(.95,a,c,(-19,0,-7),h=w)
n=hinge(2,b,e,-137)
face(.85,b,(-12,44),(30,44),e,h=n);face(.72,e,(30,44),(37,17),(22,-3),h=n)
u=(-12,44,-2);v=(8,1,-3)
bill=hinge(3,u,v,157)+n
face(-1,u,(13,44,-4),(30,20,-7),v,(-15,13,-5),(-23,23,-4),(-22,36,-3),h=bill)
face(1.15,(13,44,-4),(30,44),(37,17),(30,20,-7),h=n)
animate("""몸통 좁히기|긴 끝이 아래로 오게 놓아요. 위쪽 끝을 안으로 접고 양옆을 좁혀 중심선을 따라 반으로 포개요.
목 꺾기|넓은 끝을 벌려 몸통과 각을 이루도록 뒤집어 접어요. 좁은 끝은 꼬리로 남겨요.
부리 펼치기|머리 앞쪽의 밝은 면을 펴서 넓게 눌러요. 양 끝을 안으로 조금씩 접어 부리 모서리를 정리해요.""")
begin('turtle','자라','839CE6','거북이 turtle 자라','blintz01 blintz02')
for d in [-1,1]:
 y=37*d
 h=hinge(1,(-20,y),(20,y),d*165)
 if d>0:
  face(1.03,(-21,y),(21,y),(14,51),(0,65),(-14,51),h=h)
  for x in [-9,9]:eye(x,50,-1,1.8,h)
 else:face(.92,(-14,y),(14,y),(0,-53),h=h)
 for s in [-1,1]:
  l=(s*15,d*35);r=(s*37,d*14)
  leg=hinge(2,l,r,s*d*156)
  face(.84,l,r,(s*36,d*33),h=leg)
p=[(15,40),(40,15),(40,-15),(15,-40),(-15,-40),(-40,-15),(-40,15),(-15,40)]
for j,a in enumerate(p):
 b=p[(j+1)%8];c=(0,0,-10)
 face(1.05-j*.018,a,b,c)
 if j%2:face(.87,a,b,tuple((np.array(a)+np.array(b))*.34)+(1,),h=hinge(3,a,b,169))
animate("""머리와 꼬리 빼기|마주 보는 두 끝을 가운데 쪽으로 접고 끝을 다시 바깥으로 되접어요. 머리 쪽을 더 길게 남겨요.
네 발 펼치기|양옆을 안으로 접고 네 귀를 비스듬히 되접어요. 뒤집어서 발끝이 등 밖으로 보이는지 확인해요.
등껍질 둥글리기|등의 네 모서리를 뒤로 접어 팔각형을 만들어요. 등을 살짝 세우고 머리 양옆에 눈을 그려요.""",8,-7)
begin('spinner','피젯스피너','6485D5','바람개비 팽이 spinner 피젯','blintz01 blintz02 door01 door02 door03')
def radial(i,n):
 t=i*2*np.pi/n
 return lambda x,y,z=0:(x*np.cos(t)-y*np.sin(t),x*np.sin(t)+y*np.cos(t),z)
for i in range(3):
 f=radial(i,3)
 a=f(-17,10);b=f(17,10);c=f(0,0,-15);d=f(10,63,-5);e=f(-11,41,3)
 h=hinge(1,a,b,-123)
 g=hinge(2,b,e,137)+h
 face(.78,a,b,e,h=h);face(1.08,b,e,d,h=g)
 
 face(1.14-.12*i,a,b,c,h=hinge(3,a,b,55))
animate("""세 방향으로 모으기|문접기를 펴고 반대 방향도 똑같이 접었다 펴요. 가로세로 선을 따라 바람개비를 만들고 한 귀를 안에 넣어요.
날개 끝 좁히기|남은 세 날개의 긴 변을 비스듬히 접어요. 세 끝을 모두 같은 방향으로 눕혀요.
가운데 세우기|세 날개가 만나는 부분을 모아 삼각뿔을 세워요. 손끝으로 잡을 수 있게 모서리를 단단하게 눌러요.""",19,12)
begin('rabbit','토끼 얼굴','F3CB38','토끼 bunny rabbit 동물','triangle01')
for d in (-1,1):
 a=(d*2,13);b=(d*22,13)
 h=hinge(1 if d<0 else 2,a,b,d*132)
 face(1.05,a,b,(d*22,43),(d*12,53),(d*2,43),h=h)
 face(1.02 if d<0 else .97,(0,-36,-3),(d*30,-36),(d*36,-30),(d*36,1),(d*22,15),(0,15,-3))
 eye(d*17,-19,-4,1.95)
 face(-2,(0,-28,-5),(d*4,-26,-5),(d*5,-26,-5),(d*4,-28,-5),(0,-29,-5))
face(-2,(-2,-23,-4),(2,-23,-4),(0,-26,-4))
face(-2,(-.7,-25,-4),(.7,-25,-4),(.7,-28,-4),(-.7,-28,-4))
face(.89,(-30,-36),(30,-36),(0,-13,2),h=hinge(3,(-30,-36),(30,-36),173))
animate("""왼쪽 귀 세우기|삼각형 밑변을 손가락 한 마디 폭으로 접어 올려요. 왼쪽 끝을 가운데 선을 따라 위로 올려요.
오른쪽 귀 세우기|오른쪽도 같은 높이로 올려요. 두 귀 사이에 작은 틈을 두고 귀 끝과 양쪽 볼의 모서리를 뒤로 접어요.
턱 접고 얼굴 그리기|아래쪽 뾰족한 끝을 뒤로 넘겨 턱을 만들어요. 평평한 쪽에 눈과 코, 입을 그려 주세요.""")
begin('lotus','연꽃','D53552','lotus 꽃 연꽃',bl)
for i in range(4):
 f=radial(i,4)
 face(.67,f(-27,27),f(27,27),(0,0,1))
for j in range(2):
 for i in range(4):
  f=radial(2*i+j,8)
  a,b=f(-19,13),f(19,13)
  t=f(0,54-j*10,-23-14*j);c=f(0,29,-9-4*j)
  h=hinge(2-j,a,b,-125+25*j)
  for d,v in [(-1,a),(1,b)]:
   e=f(d*19,36-j*6,-18-j*10)
   face(.91+d*.09,v,e,t,h=h);face(1.11+d*.06,v,t,c,h=h)
  face(.85,a,b,c,h=h)
for i in range(4):
 f=radial(i,4);a=f(-13,13);b=f(13,13)
 face(1.26,a,b,f(0,1,-16),h=hinge(3,a,b,106))
animate("""안쪽 꽃잎 꺼내기|방석접기를 두 번 더 반복해요. 뒤집어 네 귀를 중심에 모은 뒤 뒤쪽의 첫 겹을 엄지로 받쳐 위로 당겨요.
바깥 꽃잎 열기|다음 겹을 한 장씩 바깥으로 뒤집어 펴요. 꽃잎 사이에 다른 꽃잎 끝이 오게 다듬어요.
꽃술 다듬기|가운데 네 귀를 조금 세우고 모서리를 부드럽게 눌러요. 꽃잎이 찢어지지 않게 밑을 받쳐 주세요.""",32,-15)
begin('box','정사각형 상자','6987AE','상자 네모 선물 box masu',bl)
for i in range(4):
 f=radial(i,4)
 a=f(-32,32);b=f(32,32);c=f(32,32,-34);d=f(-32,32,-34)
 h=hinge(1+i%2,a,b,90)
 face(.88+.06*i,a,b,c,d,h=h)
 face(1.16,a,b,f(0,0,-.2),h=hinge(3,a,b,-89) if i%2 else ())
 if i%2:
  face(1.09,f(-32,31.6),f(32,31.6),f(32,31.6,-34),f(-32,31.6,-34),h=h)
animate("""마주 보는 벽 세우기|네 변을 중심선에 맞춰 접었다 펴요. 위아래 삼각형을 펼치고 마주 보는 두 벽을 직각으로 세워요.
양 끝 감싸기|끝의 대각선 주름을 안쪽으로 모아 나머지 두 벽을 세워요. 긴 끝을 벽 너머로 넘겨요.
바닥에 고정하기|남은 뾰족한 끝을 바닥 중심에 맞추고 안쪽 네 모서리를 꾹 눌러 고정해요.""",32,-28)
begin('lily','릴리꽃','B63C92','백합 릴리 lily 꽃','waterbomb01 waterbomb02 waterbomb03 waterbomb04 frog01 frog02 frog03 frog04 frog05')
for i in range(4):
 f=radial(2*i+1,8);a=f(-14,14);b=f(14,14);m=f(0,27,-18);e=f(0,62,-31)
 face(.75,a,b,(0,0,64))
 h=hinge(1+i%2,a,b,-60)
 for d,u in [(-1,a),(1,b)]:
  v=f(d*16,28,-11)
  face(.91+.13*d,u,v,m,h=h);face(1.06+.11*d,m,v,e,h=h)
  face(.79,u,m,(0,0,-7),h=h)
animate("""앞뒤 꽃잎 열기|나머지 세 장도 같은 방법으로 주머니를 펴서 꽃잎접기 해요. 긴 쪽을 좁힌 다음 앞뒤 꽃잎을 바깥으로 벌려요.
옆 꽃잎 펼치기|옆의 두 장도 천천히 벌려요. 아래쪽은 잡고 네 꽃잎의 끝을 살짝 바깥쪽으로 말아 주세요.""",22,4)

# Group the diagrams into actions. Local coordinates in mm, origin at the body.
bird='preliminary01 preliminary02 preliminary03 preliminary04 preliminary05 bird01 bird02 bird03'
fish='fish01 fish02 fish03 fish04 fish05 fish06'
def pivot(stage,p,angle):
 x,y,z=pt(p)
 return hinge(stage,p,(x,y,z+1),angle)
def refs(numbers):pass
begin('dragonfly','잠자리','EAB532','dragonfly 고추잠자리 곤충 가위',bird)
for d in (-1,1):
 # narrow tail and neck
 h=pivot(1,(0,0),-d*83)
 face(.93,(-1,0,2),(d*16,0,2),(0,17,3),h=h)
 if d==1:
  face(.97,(0,-9,1),(0,9,1),(88,3,1),h=h)
  face(.81,(0,-9,1),(88,3,1),(0,-1,-2),h=h)
 else:
  face(1.06,(0,-8,1),(0,8,1),(-50,8,0),(-50,-6,1),h=h)
  face(.87,(0,-8,1),(-50,-6,1),(-35,0,-3),h=h)
  # series of bends around the head
  chain=h;last=(-50,0,0)
  for j,(x,z) in enumerate([(-57,-6),(-56,-14),(-49,-19),(-42,-16),(-40,-10)]):
   a=(last[0],-6,last[2]);b=(last[0],8,last[2])
   chain=hinge(4,a,b,-(37 if j==0 else 62))+chain
   face(.9+.06*(j%3),a,b,(x,8,z),(x,-6,z),h=chain)
   if j==2:
    for y in [-3,5]:eye(-52,y,-18.5,2.1,chain)
   last=(x,0,z)
for side in [-1,1]:
 for i in [-1,1]:
  a=(0,side*4,-2);b=(i*14,side*4,-2)
  pair=hinge(3,a,b,-side*i*76)
  u=(i*6,side*4,-2)
  h=pivot(2,u,side*i*20)+pair
  t=(i*20,side*56,-14)
  face(1.07 if i>0 else 1,a,b,(i*27,side*47,-11),t,(i*9,side*56,-13),h=h)
  face(.91,a,(i*9,side*56,-13),(i*4,side*42,-12),h=h)
for side in [-1,1]:
 a=(-16,side*6,-5);b=(16,side*6,-5)
 face(.97,(-16,0,-11),(16,0,-11),b,a,h=hinge(5,a,b,side*55))
animate("""머리와 꼬리 벌리기|아래 두 갈래의 바깥 변을 중심으로 좁혀요. 양옆으로 뒤집어 접고 머리 쪽은 조금 더 짧게 남겨요.
가위로 날개 나누기|어른과 함께 해요. 위쪽 넓은 두 겹의 끝을 도안처럼 둥글게 자르고 중앙을 갈라요. 몸통까지 자르지 마세요.
날개 네 장 펼치기|위쪽 날개 한 겹을 앞으로 내려요. 뒤쪽도 반대편으로 내려서 양쪽에 두 장씩 펼쳐요.
머리 끝 말기|짧은 쪽 끝을 몸통 방향으로 조금씩 말아요. 꼬리는 길고 곧게 두세요.
등 누르고 눈 그리기|날개 사이의 솟은 부분을 살짝 눌러요. 둥글게 만 머리에 눈 두 개를 그려요.""",23,-16)
refs(['1–2']*2+['3–6']*3+['7','7','8–11','12–13','14','15','16','17–18'])
begin('scorpion','전갈','F39342','scorpion 집게 꼬리 가위',bird)
face(1.04,(-23,16,0),(0,38,-1),(23,16,0),(14,-9,0),(-14,-9,0))
face(.9,(-14,-9),(14,-9),(9,-21),(-9,-21))
for d in [-1,1]:
 eye(d*10,24,-2,2.2)
 p=(d*18,18,0)
 arm=pivot(1,p,d*47)
 u=(d*36,26,0);v=(d*28,33,-1)
 face(.84,p,(d*13,24),v,u,h=arm)
 claw=pivot(2,u,d*70)+arm
 face(1.1,u,v,(d*39,57,-4),(d*44,34,-3),h=claw)
 face(.86,(d*39,57,-4),u,(d*44,34,-3),h=claw)
 for j in range(2):
  a=(d*(14-j*4),9-j*15,1);b=(d*(10-j*3),-2-j*14,1)
  leg=pivot(4+j,a,-d*(98-j*10))
  t=(d*(42-j*6),10-18*j,1)
  face(.99,a,b,(d*(36-j*6),2-18*j,1),t,h=leg)
  foot=pivot(5,t,d*82)+leg
  face(.88,t,(d*(36-j*6),2-18*j,1),(d*(49-j*8),34-22*j,-3),h=foot)
prev=9;h=()
for j,(w,y,z) in enumerate([(7,-32,-3),(5,-42,-8),(4,-50,-16),(2,-55,-26),(0,-54,-38)]):
 if j==0:yp,zp=-21,0
 a=(-prev,yp,zp);b=(prev,yp,zp)
 h=hinge(3,a,b,-[14,11,19,18,31][j])+h
 if w:face(1.05-.07*j,a,b,(w,y,z),(-w,y,z),h=h)
 else:face(.71,a,b,(0,y,z),h=h)
 prev,yp,zp=w,y,z
animate("""집게 팔 꺼내기|긴 끝을 뒤로 넘겨요. 양쪽 뾰족한 끝을 벌려 안쪽을 뒤집고 바깥으로 빼내요.
집게 끝 세우기|팔 중간을 한 번 꺾고 다시 위로 되접어요. 양쪽 집게 끝이 같은 높이에 오게 맞춰요.
꼬리 층 만들기|몸통 양옆을 안으로 좁혀요. 아래쪽 긴 부분을 끝으로 갈수록 짧게 계단처럼 접어 꼬리를 만들어요.
가위로 다리 나누기|뒤집고 꼬리를 뒤로 넘겨요. 어른과 함께 앞쪽의 긴 겹만 도안의 빨간 선을 따라 가운데부터 양옆으로 갈라요.
다리 세우고 눈 그리기|갈라진 두 쌍을 옆으로 벌려 끝을 위로 되접어요. 다시 뒤집어 얼굴에 눈을 두 개 그려요.""",10,-7)
refs(['1–2']*2+['3–6']*3+['7','7','8–12','13–14','15','16–18','19–20','21–23'])
begin('deer','사슴','D8874F','순록 reindeer deer 루돌프 뿔 가위',fish)
face(1.02,(-26,14,0),(32,3,0),(18,-20,0),(-26,-26,0))
face(.87,(-26,14),(-26,-26),(-37,-11))
neck=pivot(1,(-26,14),-78)
face(.94,(-37,-11),(-49,9),(-30,38),(-26,14),h=neck)
face(1.12,(-26,14),(-49,9),(-30,38),h=neck)
face(.87,(-37,25,1),(-30,38,1),(-29,28,1),(-30,18,1),h=neck)
head=pivot(2,(-33,32),-86)+neck
face(1.06,(-30,38),(-62,39),(-57,31),(-41,27),(-30,30),h=head)
eye(-47,34,-2,1.8,head)
fore=pivot(3,(-26,14),55)
face(.94,(-26,14,-1),(-43,-25,-2),(-31,-42,-2),(-24,-16,-2),h=fore)
face(.78,(-26,14,-1),(-31,-42,-2),(-24,-16,-2),h=fore)
hind=pivot(4,(32,3),-59)
face(1.09,(32,3),(18,-20),(34,-27),(42,-19),h=hind)
face(.86,(18,-20),(34,-27),(53,-45),h=hinge(4,(18,-20),(34,-27),161)+hind)
for j in range(3):
 x=-36+3*j
 ant=pivot(5,(x,38),76)+head
 face(.9+j*.08,(x,38,-1),(x+4,38,-1),(x-6+j*4,58+(j%2)*5,-2),h=ant)
animate("""목 올리기|두 주머니를 펴 누르고 가로로 반 접어요. 긴 끝을 오른쪽에 두고 왼쪽 끝을 벌려 안으로 뒤집어 세워요.
얼굴 접기|목 끝을 왼쪽으로 꺾어요. 겉장을 뒤집어 덮어 주둥이를 만들고 뿔이 될 부분은 목 위에 남겨요.
앞다리 내리기|가슴 쪽 삼각형을 아래로 접고 반대편도 같은 선으로 접어요. 끝이 아래를 향하도록 정리해요.
가위로 뒷다리 만들기|어른과 함께 몸통 뒤쪽 아래를 도안대로 잘라요. 남은 끝을 뒤로 감싸 접고 아래로 내려 뒷다리를 만들어요.
뿔 가르고 눈 그리기|어른과 함께 목 위 작은 끝에 두 줄만 짧게 가위집을 내요. 세 갈래를 세우고 얼굴에 눈을 그려요.""",5,6)
refs(['1–3']*4+['4–5']*2+['6–7','8–9','10–12','13–14','15–18'])
begin('frill','목도리 도마뱀','78BC49','frilled lizard 도마뱀 파충류 공룡',fish)
face(.98,(-27,13),(14,7),(30,-14),(-27,-14))
face(1.08,(-27,13),(14,7),(21,-1),(-22,6))
tail=hinge(1,(14,7),(24,-14),144)
face(.92,(14,7),(24,-14),(86,-14),h=tail)
face(.77,(14,7),(86,-14),(24,-3,-2),h=tail)
for j,x in enumerate([-21,16]):
 l=pivot(2,(x,0),-74 if j else 74)
 face(.84,(x,3,-2),(x-6,-14,-3),(x+12,-14,-3),h=l)
 if not j:face(.92,(x,3,-3),(x-7,-22,-4),(x+6,-14,-3),h=l)
base=(-31,4,-3)
neck=pivot(3,base,-84)
face(.86,(-22,6),(-34,-4),(-53,8),(-37,30),h=neck)
p=[(-45,-3,-5),(-48,25,-5),(-31,51,-4),(-15,30,-3),(-12,7,-4),(-29,-13,-5)]
for j,a in enumerate(p):
 b=p[(j+1)%6];c=(-32,16,-12)
 fan=hinge(4,c,p[2],104 if j<2 else 0)+neck
 face([.76,.94,1.16,.99,.92,1.05][j],a,b,c,h=fan)
snout=pivot(5,(-42,13,-14),-144)+neck
face(.95,(-43,23,-14),(-59,11,-14),(-45,6,-14),(-39,10,-14),h=snout)
face(.79,(-60,7,-14),(-49,0,-14),(-42,7,-14),h=snout)
eye(-49,14,-15,4,snout)
eye(-50,15,-16,1.3,snout)
# white eye highlight
panels[-1]=(-1,*panels[-1][1:])
animate("""꼬리 빼기|두 주머니를 삼각형으로 눌러요. 오른쪽 긴 끝을 뒤로 접고 한 번 되접어 가늘고 긴 꼬리를 남겨요.
다리 접기|몸통을 반으로 포개요. 앞뒤 다리의 빗금을 양쪽에 잡고 접힌 사이를 벌려 끝을 아래로 빼요.
목 펼쳐 세우기|왼쪽의 넓은 겹을 열어 위로 세워요. 양옆을 펴 누른 뒤 긴 끝을 비스듬히 접었다 펴세요.
목도리 부채 펴기|앞장을 왼쪽으로 열어요. 모서리를 덮어 접고 뒤로 넘긴 다음 겹을 세로로 벌려 부채처럼 눌러요.
얼굴 앞으로 빼기|목도리를 잡고 안쪽의 작은 끝만 앞으로 당겨요. 입을 살짝 벌리고 눈을 그려요.""",8,-9)
refs(['1–3']*4+['4–5']*2+['6–8','9–12','13–16','17–22','23–25'])

