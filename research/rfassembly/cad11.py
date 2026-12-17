"""Independent visual reconstruction from the TRAIN/GOOD intact MAD render catalogue only.
Approximate LDraw part suggestions. Positions do not establish an official BOM or build sequence.
"""
from omrshape10 import *
from sources09 import normal_views,D9
Z11=A/'private'/'v11'
PLAN11=read09(A/'partplan11.json')
DEMO=PLAN11['reference']
def R11(axis,deg):
    angle=np.deg2rad(deg)
    a=np.eye(3)
    i,j=(axis+1)%3,(axis+2)%3
    a[i,i]=a[j,j]=np.cos(angle)
    a[i,j]=-np.sin(angle);a[j,i]=np.sin(angle)
    return a
def X(a):return R11(0,a)
def Y(a):return R11(1,a)
def Z(a):return R11(2,a)
W=15;K=0;G=71;H=72;F=13;B=70
def chain(add,hinge,rot,sign=1,length=4):
    # 4085c mates to a 3.2 mm bar. Neutral reference only. Per-view motion not assumed to be missing.
    add('4085c',W,'clip',*list(hinge+rot@[0,-2,18]),rot,uncertain=True)
    add(2431 if length==4 else '3069b',H,'ear'if length==4 else 'trunk',
        *list(hinge+rot@[0,-10,18+(length-1)*10]),rot@Y(-90),uncertain=True)
def elephant(a):
    for z in [-10,50]:
        for y in [-12,12]:a(3004,G,'leg',0,y,z)
    a(3001,W,'body',0,-36,20,Y(90))
    a(3022,K,'neck',0,-44,0,uncertain=True)
    a(3022,K,'neck',0,-52,0,uncertain=True)
    a(3022,G,'face',0,-40,-28,X(90),uncertain=True)
    # One ear coupler per side. The angles are estimated from the clean synthetic model.
    for s,theta in [(-1,42),(1,56)]:
        a(2540,W,'head',s*10,-60,0,Y(-90*s))
        a(98138,K,'eye',s*10,-50,-36,X(90))
        chain(a,np.float64([32*s,-58,0]),Z(theta*s)@Y(90*s))
    a(2540,W,'nose',0,-30,-36,X(90))
    chain(a,np.float64([0,-8,-34]),X(68)@Y(180),length=2)
def pig(a):
    for i in [-10,10]:
        for j in [-2,38]:
            a(6141,K,'foot',i,12,j)
            a(6141,W,'leg',i,4,j)
    a(3021,F,'body',0,-4,18,Y(90))
    a(3021,F,'body',0,-12,18,Y(90),uncertain=True)
    a('3023b',F,'back',0,-20,18,uncertain=True)
    a(11476,B,'tail',0,-20,38,Y(180),uncertain=True)
    a('3068b',W,'back',0,-28,28)
    a(99207,F,'face',0,-4,-22,uncertain=True)
    a(3004,F,'head',0,-36,-22,uncertain=True)
    a('3023b',F,'head',0,-12,-22,uncertain=True)
    for s in [-1,1]:
        a(87087,F,'cheek',10*s,-36,-2,Y(-90*s),uncertain=True)
        a(54200,F,'ear',20*s,-24,-2,Z(s*90)@Y(90*s),uncertain=True)
        a(98138,K,'eye',10*s,-26,-44,X(90))
    a(35480,W,'snout',0,-6,-44,X(90))
    a(15535,K,'hat',0,-44,-12)
def bird(a):
    a(87580,G,'base',0,24,10)
    a(2420,K,'foot',0,16,10,Y(180),uncertain=True)
    for j in [8,0]:a(6141,K,'leg',0,j,10)
    a(3623,K,'body',0,-8,10,Y(90))
    for s in [-1,1]:a('3023b',4,'wing',s*20,-16,0,Y(90),uncertain=True)
    a(3024,K,'spine',0,-16,10,uncertain=True)
    a(32607,2,'tail',0,-16,30,Y(-135),uncertain=True)
    a('3023b',H,'back',0,-24,20,Y(90))
    a(87087,K,'head',0,-32,-10)
    a(6141,K,'crown',0,-40,-10)
    a(4589,4,'beak',0,-22,-44,X(90))
def unicorn(a):
    for z in [-60,40]:
        a(3004,W,'leg',0,36,z)
        for x in [-10,10]:a(4589,W,'foot',x,60,z)
    a(3001,W,'body',0,12,-30,Y(90))
    a(3003,W,'body',0,12,30,uncertain=True)
    a(3022,W,'back',0,4,30)
    a('3023b',W,'tail',0,-4,50,Y(90))
    a(3004,W,'neck',0,-12,-60)
    a(3004,W,'neck',0,-36,-60)
    a(3004,G,'mane',0,-12,-40)
    a(3004,G,'mane',0,-36,-40)
    for j,c in enumerate([W,K,W]):
        a(85984,c,'mane',0,-32+20*j,-30,X(-90)@Y(180),uncertain=True)
    a(3004,W,'head',0,-60,-20)
    for s in [-1,1]:
        a(87087,W,'cheek',10*s,-60,-40,Y(-90*s),uncertain=True)
        a(98138,K,'eye',28*s,-50,-40,Z(90*s))
    a(3004,W,'head',0,-60,-60,uncertain=True)
    a(11211,W,'mouth',0,-60,-80)
    a('3023b',K,'snout',0,-50,-98,X(90))
    a(3022,W,'head',0,-68,-70,uncertain=True)
    a(15573,W,'crown',0,-68,-40)
    a(4589,W,'horn',0,-92,-40)
    a(85984,W,'ears',0,-60,-20,uncertain=True)
def animal(cat):
    rows=[]
    def add(code,color,role,x,y,z,rot=np.eye(3),uncertain=False):
        assert transform_ok(rot)
        rows.append(dict(number=len(rows)+1,design=str(code)+'.dat',role=role,color=color,
            center=np.float64([x,y,z]).round(5).tolist(),rot=rot.round(7).flatten().tolist(),uncertain=uncertain))
    dict(Elephant=elephant,Pig=pig,Bird=bird,Unicorn=unicorn)[cat](add)
    return rows
def ref_key(cat):return 'hypothesis11-'+cat.lower()
def geometry11(cat,rows=None):
    if rows is None:rows=animal(cat)
    return mesh_of(rows,signature(rows))
if __name__=='__main__':
    for key in DEMO:
        mesh=geometry11(key);print(key,len(mesh[0]),sum(len(p[4])for p in mesh[0]),connected_boxes(animal(key)))
