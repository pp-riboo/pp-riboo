def rabbit95():
 # Keep the same triangular sheet and split each face along the successive creases.
 g=folded(flat([(.94,[-X*lib.R,X*lib.R,Y*lib.R])]),(0,-1),-.18,1,1.13)
 stages=[]
 for sign,side in [(-1,'왼쪽'),(1,'오른쪽')]:
  fn=lambda t:folded(g,(sign,-1),-.135,t,1.03 if sign<0 else .97)
  stages.append(emit('ear'+str(sign),side+' 귀 세우기',side+' 끝을 비스듬히 올려요. 띠의 긴 변을 중심선 옆에 나란히 맞추고 귀 사이에 약간의 틈을 남겨요.','',fn,75))
  g=fn(1)
 # pocket on reverse. Clip only the central triangular crown, not the ears.
 low,top=lib.split(g[0][1],Y,.94)
 assert low is not None and top is not None
 def finish(t):
  v=[(.95,low)]+g[1:]
  v=folded(v,(0,-1),-.415,window(t,.26,.49))
  v=folded(v,(0,1),1.29,window(t,.49,.7))
  v=folded(v,(1,0),.48,window(t,.45,.69))
  v=folded(v,(-1,0),.48,window(t,.45,.69))
  v=apply(v+apply([(.9,top)],Y*.94,Y*.94+X,180*window(t,0,.26)),O,Y,180*window(t,.7,1))
  # ink travels with the head from the reverse side
  ink=[]
  for s in [-1,1]:
   ink.append((-2,np.array([p(.254*s+.036*math.cos(a),.681+.036*math.sin(a),-.009)for a in np.arange(8)*np.pi/4])))
   ink.append((-2,[p(0,.55,-.009),p(s*.08,.57,-.009),p(s*.08,.582,-.009),p(0,.562,-.009)]))
  ink.append((-2,[p(-.048,.612,-.009),p(.048,.612,-.009),p(0,.56,-.009)]))
  return v+apply(ink,O,Y,-180*(1-window(t,.7,1)))
 stages.append(emit('chin','이마와 턱 접고 뒤집기','귀 사이의 윗장을 뒤로 내려요. 턱과 볼, 귀 끝을 조금씩 접고 좌우로 뒤집어 눈과 입을 그려요.','',finish,75,4,0))
 return stages

def spinner95():
 out=[]
 def add(i,title,tip,fn):
  out.append(emit('wind'+str(i),title,tip,'',fn,37.5))
 base=flat([(.97,[p(-2,-2),p(2,-2),p(2,2),p(-2,2)])])
 def corners(t):
  v=[]
  for j in range(4):
   a,b=p(0,2),p(2,0)
   v+=apply([(.91+j*.04,[O,a,b])]+apply([(1.1,[a,p(2,2),b])],a,b,-180*window(t,j*.16,j*.16+.52)),O,Z,j*90)
  return v
 add(0,'네 귀를 중심으로','격자 선을 기준으로 모서리 네 개를 차례로 가운데에 맞춰요. 가운데를 누르고 네 주머니를 잡아요.',corners)
 def blades(t):
  v=[]
  for j in range(4):
   a,b,c,d=p(-1,1),p(0,1),p(1,1),p(0,2)
   face=[(.91+j*.04,[O,a,c]),(1.06,[b,c,d])]
   flap=apply([(.86,[a,b,d])],a,b,-180*window(t,.5*j,.5*j+.5))
   v+=apply(face+flap,O,Z,j*90)
  return v
 for j in range(2):
  add(j+1,['첫 두 주머니 눌러 펴기','나머지 두 날개 정리'][j],'가운데 네모를 누르고 각 주머니의 한쪽 절반을 안으로 넣어요. 네 날개가 같은 방향으로 돌도록 맞춰요.',lambda t:blades(j+t))
 add(3,'바람개비 뒤집기','가운데 사각형이 보이도록 종이 전체를 좌우로 뒤집어요.',lambda t:apply(blades(2),O,Y,180*t))
 g=apply(blades(2),O,Y,180)
 add(4,'위쪽 날개 넣기','위로 나온 날개 한 장을 중앙의 사각형 뒤로 접어요. 남은 세 날개를 잡고 한 장씩 세울 준비를 해요.',lambda t:folded(g,(0,1),1,-t,.86))
 return out
def adapt95(name,steps):
 index,msg={
 'dragonfly':(16,'날개를 세운 옆모습을 봐요'),'scorpion':(15,'집게가 될 두 겹을 확인해요'),
 'deer':(8,'왼쪽 주머니와 목의 각도를 봐요'),'frill':(8,'오른쪽 꼬리 밑을 확인해요'),
 'crane':(16,'아랫부분을 두 갈래로 나눠 봐요'),'bill':(9,'몸통을 세워 부리 쪽을 봐요'),
 'turtle':(7,'네모의 뒤쪽을 살펴봐요'),'spinner':(12,'세 갈래를 같은 간격으로 벌려요'),
 'lotus':(20,'꽃잎이 될 뒷장을 확대해요'),'box':(12,'벽이 될 겹을 위에서 봐요'),
 'lily':(15,'꽃봉오리를 옆에서 살펴봐요'),'rabbit':(0,'')}[name]
 if index:steps[index-1]['join']=msg
 for i,s in enumerate(steps[:-1]):
  if s.get('cut'):steps[i+1]['join']='가위집을 낸 뒤 전체 모양을 봐요'

 def raw(s):
  buf=io.BytesIO(gzip.decompress((F/(s['body']+'.bytes')).read_bytes()))
  _,n,k=struct.unpack('<iii',buf.read(12));polys=[]
  for i in range(n):
   m,=struct.unpack('<i',buf.read(4));polys.append(np.frombuffer(buf.read(k*m*12),'<f4').reshape(k,m,3)*1000.)
  return polys
 def change(i,fun):
  s=steps[i-1];ps=raw(s);tones=s.get('tones',[1.]*len(ps))
  def fn(t):return fun(t,[(c,v[round(t*64)])for c,v in zip(tones,ps)])
  a=emit(name+'adapt'+str(i),s['title'],s['tip'],'',fn,1,s['pitch'],s['yaw'])
  s=dict(s,body=a['body'],tones=a['tones']);steps[i-1]=s
 if name=='lily':
  # Turn a waterbomb on the table before isolating the next pocket.
  change(4,lambda t,g: [(c,v+Y*(75*t))for c,v in g])
  # Step 4 now ends point up. Turn the whole triangle into the same right-facing pocket as step 5.
  change(4,lambda t,g:apply([(c,v-Y*75*t+Y*(75*window(t,.72,1)))for c,v in g],O,Z,-90*window(t,.72,1)))
  steps[3]['tip']='양옆의 주름을 안으로 모아 삼각형으로 눌러요. 직각 꼭짓점이 오른쪽을 향하게 시계 방향으로 돌려요.'
  change(9,lambda t,g:g+[(.8,[p(0,-75),p(30.75,0),p(-30.75,0)])])
  change(11,lambda t,g:g+[(.86,[p(0,78),p(32,0),p(-32,0)])])
  # Bring out the next leaf from behind the bottom layer instead of popping it into view.
  change(11,lambda t,g:g[:-1]+apply([g[-1]],O,X,-180*(1-t)))
  steps[10]['tip']='들려 있는 겹을 옆으로 넘겨요. 밑에 있던 긴 끝이 위로 오도록 한 장씩 열어 다음 면을 드러내요.'
  for i in [15,16]:
   change(i,lambda t,g:apply(g,O,X,90*(1-window(t,0,1)) if i==15 else 0))
  steps[14]['tip']='줄기가 아래로 오게 잡고 앞뒤 한 쌍을 먼저 벌려요. 꽃 안쪽이 보이게 천천히 기울여요.'
 if name=='bill':
  change(8,lambda t,g:apply([(c,v+p(31.5,-22)*window(t,.64,1))for c,v in g],O,Z,70*window(t,.64,1)))
  steps[7]['tip']='아래 절반을 위로 포개고, 길고 뾰족한 왼쪽 끝이 아래를 향하게 종이를 돌려요.'
 if name=='box':
  change(11,lambda t,g:apply(g,O,Z,45*window(t,.6,1)))
  steps[10]['tip']='맞은편 두 귀만 펴고 전체를 살짝 돌려요. 긴 두 끝이 좌우를 향하면 멈춰요.'
 if name=='dragonfly':
  for i in [16,17,19,20,21]:
   steps[i-1]['pitch']={16:-32,17:-48,19:-50,20:-28,21:4}[i]
  steps[15]['tip']='긴 두 끝이 아래로 오게 잡아요. 세워진 날개 옆 왼쪽 갈래를 벌려 안쪽으로 뒤집고 왼쪽으로 당겨요.'
 if name=='frill':
  # Plate 6 is still open. The horizontal fold belongs after the tail pleat (9).
  g=raw(steps[6]);tones=steps[6]['tones']
  base=[(c,v[0])for c,v in zip(tones,g)]
  def tail(t):
   # Mountain/valley at two nearby vertical lines, followed by closing the spine.

   # Rotate outer panels from a common rest pose so their crease stays rigid.
   flaps=[];rest=[]
   for c,f in base:
    a,b=lib.split(f,X,29)
    if a is not None:rest.append((c,a))
    if b is not None:
     u,w=lib.split(b,X,45)
     if u is not None:flaps.append((1.09,u))
     if w is not None:flaps+=apply([(.94,w)],X*45,X*45+Y,180*window(t,.32,.61))
   v=rest+apply(flaps,X*29,X*29+Y,-180*window(t,0,.32))
   return [(c,rot(f,O,X,-180*window(t,.62,1)) if f[:,1].mean()>0 else f)for c,f in v]
  steps[6]=emit('tailpleat','꼬리 되접고 반으로','오른쪽 끝을 뒤로 넘긴 뒤 짧게 되접어 꼬리를 빼요. 위쪽 절반을 아래로 포개요.','6–9',tail,1)
  steps[7].update(title='꼬리 밑동 펴기',description='도안 9번',tip='접어 둔 꼬리를 오른쪽으로 당겨 각도를 맞춰요. 앞뒤 겹이 어긋나지 않게 밑동을 눌러요.')
 if name=='spinner':
  for i in range(3,7):change(i,lambda t,g:[(c,v*75/72)for c,v in g])
  change(11,lambda t,g:apply(g,O,Z,180*window(t,.55,1)))
  steps[10]['tip']='위로 나온 한 장을 사각형 뒤로 넣어요. 그 면이 아래로 오게 반 바퀴 돌려 세 끝을 잡아요.'
 if name=='lotus':
  for i in range(7,20):change(i,lambda t,g:[(c,v*75/(80 if i<=10 else 105 if i<=14 else 142 if i==15 else 145))for c,v in g])
